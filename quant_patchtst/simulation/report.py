"""Streaming audit journals and atomic, hash-bound publication."""

from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import json
from collections import Counter

from quant_patchtst.training.common import digest, stage
from .config import plain, ZERO


class Results:
    def __init__(self):
        self._tmp = TemporaryDirectory(prefix="quant-simulation-")
        self.root = Path(self._tmp.name)
        self._files = {
            n: (self.root / (n + ".jsonl")).open("w", encoding="utf8")
            for n in (
                "signals",
                "orders",
                "fills",
                "funding",
                "equity",
                "round_trips",
                "data_issues",
            )
        }
        self.summary = None
        self.previous = None
        self.peak = ZERO
        self.max_dd = ZERO
        self.asset_peaks = Counter()
        self.asset_drawdowns = Counter()
        self.breaches = 0
        self.exposed_gaps = Counter()
        self.order_states = Counter()
        self.order_reasons = Counter()
        self.counts = {name: 0 for name in self._files}

    def record(self, name, row):
        self._files[name].write(
            json.dumps(
                plain(row), sort_keys=True, allow_nan=False, separators=(",", ":")
            )
            + "\n"
        )
        self.counts[name] += 1
        if (
            name == "data_issues"
            and row.get("reason") == "source_gap"
            and row.get("position")
        ):
            self.exposed_gaps[row["asset"]] += 1
        if name == "orders":
            self.order_states[row["status"]] += 1
            if row.get("reason"):
                self.order_reasons[row["reason"]] += 1

    def equity(self, t, seq, p, force=False):
        s = p.state(t)
        positions = {
            a: dict(
                qty=v.qty,
                average_entry=v.average,
                reference=p.marks[a][1],
                unrealized=v.unrealized(p.marks[a][1], p.cfg.contracts[a].multiplier),
                signed_notional=v.qty * p.marks[a][1] * p.cfg.contracts[a].multiplier,
            )
            for a, v in p.positions.items()
            if v.qty
        }
        current = (s, positions)
        if force or self.previous != current:
            for a, v in p.positions.items():
                net = (
                    v.realized
                    - v.fees
                    + v.funding
                    + (positions[a]["unrealized"] if v.qty else ZERO)
                )
                self.asset_peaks[a] = max(self.asset_peaks[a], net)
                self.asset_drawdowns[a] = max(
                    self.asset_drawdowns[a], self.asset_peaks[a] - net
                )
            self.peak = max(self.peak, s["equity"])
            dd = (self.peak - s["equity"]) / self.peak
            self.max_dd = max(self.max_dd, dd)
            if s["maintenance_breach"] and not (
                self.previous and self.previous[0]["maintenance_breach"]
            ):
                self.breaches += 1
            self.record(
                "equity", dict(ts=t, seq=seq, **s, drawdown=dd, positions=positions)
            )
            self.previous = current

    def finish(self, report, provenance):
        for f in self._files.values():
            f.close()
        self.summary = plain(report)

        def write(name, obj):
            (self.root / name).write_text(
                json.dumps(plain(obj), sort_keys=True, indent=2, allow_nan=False) + "\n"
            )

        write("summary.json", self.summary)
        write(
            "manifest.json",
            dict(
                **provenance,
                outputs={f.name: digest(f) for f in sorted(self.root.iterdir())},
            ),
        )

        self.manifest_sha256 = digest(self.root / "manifest.json")

    def save(self, path):
        if self.summary is None:
            raise ValueError("simulation incomplete")
        with stage(path) as tmp:
            for f in self.root.iterdir():
                copyfile(f, tmp / f.name)
            if digest(tmp / "manifest.json") != self.manifest_sha256:
                raise ValueError("simulation manifest changed before publication")
            expected = json.loads((tmp / "manifest.json").read_bytes())["outputs"]
            actual = {
                f.name: digest(f) for f in tmp.iterdir() if f.name != "manifest.json"
            }
            if expected != actual:
                raise ValueError("simulation output checksum mismatch")
        return Path(path).resolve()

    def close(self):
        for f in self._files.values():
            f.close()
        self._tmp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def summarize(
    portfolio, journal, total_orders, order_counts, events, gaps, coverage, version
):
    cfg = portfolio.cfg
    state = portfolio.state(cfg.end_ms)
    assets = {}
    for a, p in portfolio.positions.items():
        u = (
            p.unrealized(
                portfolio.reference(a, cfg.end_ms), cfg.contracts[a].multiplier
            )
            if p.qty
            else ZERO
        )
        gross = p.realized + u
        assets[a] = dict(
            orders=order_counts[a],
            fills=p.fills,
            realized=p.realized,
            unrealized=u,
            gross_pnl=gross,
            net_pnl=gross - p.fees + p.funding,
            fees=p.fees,
            funding_cashflow=p.funding,
            turnover=p.turnover,
            spread_cost=p.spread,
            slippage_cost=p.slippage,
            impact_cost=p.impact,
            final_position=p.qty,
            average_entry=p.average,
            closed_trades=p.closed,
            wins=p.wins,
            win_rate=p.wins / p.closed if p.closed else None,
            average_trade_return=p.returns / p.closed if p.closed else None,
            maximum_drawdown_quote=journal.asset_drawdowns[a],
            source_gaps=gaps[a],
            gaps_while_exposed=journal.exposed_gaps[a],
        )

    def total(field):
        return sum((s[field] for s in assets.values()), ZERO)

    closed = int(total("closed_trades"))
    limits = [
        "historical tape is exogenous; no feedback to future prices",
        "IOC taker only; no passive queue, liquidation fills or ADL",
        "terminal positions valued at the final available reference",
    ]
    if cfg.execution_mode == "book":
        limits.append(
            "displayed liquidity is confirmed at sampled book events; intervening changes and queue priority are unknown"
        )
    if cfg.execution_mode == "trade_only":
        limits.append(
            "approximate fill capacity and adverse price model on subsequent prints"
        )
    if journal.exposed_gaps:
        limits.append(
            "source discontinuity while exposed; intervening activity is unknown"
        )
    if not portfolio.margin:
        limits.append("trade-valued unlevered scenario; exchange margin unavailable")
    if cfg.funding == "assume_zero":
        limits.append("funding explicitly assumed zero")
    return dict(
        version=version,
        data_origin=cfg.data_origin,
        order_status_counts=dict(journal.order_states),
        order_reason_counts=dict(journal.order_reasons),
        execution_mode=cfg.execution_mode,
        valuation=cfg.valuation,
        funding_policy=cfg.funding,
        limitations=limits,
        initial_equity=cfg.initial_balance,
        final_equity=state["equity"],
        net_pnl=state["equity"] - cfg.initial_balance,
        gross_pnl=total("gross_pnl"),
        fees=total("fees"),
        funding_cashflow=total("funding_cashflow"),
        spread_cost=total("spread_cost"),
        slippage_cost=total("slippage_cost"),
        impact_cost=total("impact_cost"),
        turnover=total("turnover"),
        fills=int(total("fills")),
        orders=total_orders,
        closed_trades=closed,
        win_rate=int(total("wins")) / closed if closed else None,
        average_trade_return=sum(p.returns for p in portfolio.positions.values())
        / closed
        if closed
        else None,
        maximum_drawdown=journal.max_dd,
        maintenance_breach_episodes=journal.breaches,
        final_account=state,
        per_instrument=assets,
        market_events=dict(events),
        observed_trade_period_ms=coverage,
        journals=journal.counts,
    )
