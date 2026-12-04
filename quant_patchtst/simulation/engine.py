"""Offline event loop. The strategy sees one completed window and current inventory."""

from collections import Counter
from datetime import datetime
from decimal import localcontext, Context
from importlib.metadata import version
from pathlib import Path
import platform
import os

import torch

from quant_patchtst.training.common import digest
from .config import BacktestConfig, BPS, number, rounded
from .market import MarketData, Windows
from .execution import Orders, Execution, positive
from .portfolio import Portfolio, Risk
from .report import Results, summarize

SIM_VERSION = "historical-linear-v1"


class Backtester:
    def __init__(self, model, config: BacktestConfig, market_data):
        self.model = model
        self.config = config
        self.market = (
            market_data
            if isinstance(market_data, MarketData)
            else MarketData(market_data)
        )

    def run(self):
        result = Results()
        try:
            with localcontext(Context(prec=40)):
                return self._run(result)
        except BaseException:
            result.close()
            raise

    def _run(self, r):
        cfg = self.config
        meta = self.model.metadata
        bounds = getattr(self.market, "bounds", None)
        if bounds and not bounds[0] <= cfg.start_ms < cfg.end_ms <= bounds[1]:
            raise ValueError("simulation period exceeds selected research month")
        hashes, events = self.market.open(cfg.contracts, meta["dib_config"])
        sim = _Replay(cfg, self.model, r)
        sim.record_equity(cfg.start_ms, None, True)
        coverage = {
            a: {"trade_at_or_before_start": False, "trade_at_or_after_last_ms": False}
            for a in cfg.contracts
        }
        for e in events:
            if e["kind"] == "trade" and e["asset"] in coverage:
                bounds_observed = coverage[e["asset"]]
                if e["ts"] <= cfg.start_ms:
                    bounds_observed["trade_at_or_before_start"] = True
                if e["ts"] >= cfg.end_ms - 1:
                    bounds_observed["trade_at_or_after_last_ms"] = True
            # Verify source order through EOF, including partition and tail accounting.
            # Only events inside the requested prefix reach financial state or strategy.
            if e["ts"] < cfg.end_ms:
                sim.step(e)
        sim.end()
        for path, h in hashes.values():
            if digest(path) != h:
                raise ValueError("market data changed during replay")
        device = str(self.model.device)
        runtime = dict(
            python=platform.python_version(),
            numpy=version("numpy"),
            torch=str(torch.__version__),
            device=device,
            threads=torch.get_num_threads(),
            interop_threads=torch.get_num_interop_threads(),
            system=platform.platform(),
            cudnn_version=torch.backends.cudnn.version(),
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cuda_matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
            cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            deterministic=torch.are_deterministic_algorithms_enabled(),
            matmul=torch.get_float32_matmul_precision(),
            cudnn_tf32=torch.backends.cudnn.allow_tf32,
            cuda=torch.version.cuda,
            device_name=torch.cuda.get_device_name(device)
            if device.startswith("cuda")
            else platform.machine(),
        )
        provenance = dict(
            simulator_version=SIM_VERSION,
            config=cfg,
            model=meta,
            runtime=runtime,
            source_files={n: h for n, (p, h) in hashes.items()},
            simulator_code={
                p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))
            },
        )
        summary = summarize(
            sim.p,
            r,
            sim.orders.counter,
            sim.order_counts,
            sim.events,
            sim.gaps,
            sim.coverage,
            SIM_VERSION,
        )
        training_end = meta.get("split", {}).get("validation_start_ms")
        if "development_end_exclusive" in meta:
            training_end = int(
                datetime.fromisoformat(
                    meta["development_end_exclusive"].replace("Z", "+00:00")
                ).timestamp()
                * 1000
            )
        summary["model_training_end_exclusive_ms"] = training_end
        summary["replay_starts_before_training_cutoff"] = (
            cfg.start_ms < training_end if training_end is not None else None
        )
        summary["trade_tape_boundary_evidence"] = coverage
        if not all(all(evidence.values()) for evidence in coverage.values()):
            summary["limitations"].append(
                "trade tape does not bracket both requested boundaries for every instrument"
            )
        r.finish(summary, provenance)
        return r


class _Replay:
    def __init__(self, cfg, model, r):
        self.cfg = cfg
        self.r = r
        self.p = Portfolio(cfg)
        self.risk = Risk(self.p)
        self.orders = Orders(cfg, r.record)
        self.execution = Execution(cfg)
        self.windows = {a: Windows(model) for a in cfg.contracts}
        self.clocks = {}
        self.order_counts = Counter()
        self.events = Counter()
        self.active_trades = Counter()
        self.coverage = {}
        self.entry_index = {}
        self.next_funding = {
            a: cfg.start_ms
            + (c.funding_anchor_ms - cfg.start_ms) % c.funding_interval_ms
            for a, c in cfg.contracts.items()
        }
        self.book_seen = set()
        self.gaps = Counter()
        self.last_ms = None

    def record_equity(self, t, seq, force=False):
        self.r.equity(t, seq, self.p, force)

    def timers(self, t):
        # Timers at a market timestamp follow its source-ordered records, except
        # expiry (exclusive). Positive latency and arrival ties cannot fill early.
        due = []
        for o in self.orders.pending.values():
            phase = self.clocks.get(o.id, 0)
            if phase == 0 and o.submission < t:
                due.append((o.submission, o.id, 1, o))
            if phase <= 1 and o.arrival < t:
                due.append((o.arrival, o.id, 2, o))
            if o.expires <= t:
                due.append((o.expires, o.id, 3, o))
        for at, _, phase, o in sorted(due):
            if self.orders.pending.get(o.asset) is not o:
                continue
            if phase == 3:
                self.done(o, at, "cancelled", "ttl")
            else:
                reason = None
                if phase == 2 and self.cfg.execution_mode == "book":
                    book = self.execution.books[o.asset]
                    if not book.valid or at - book.time > self.cfg.max_book_age_ms:
                        reason = "no_fresh_book_at_arrival"
                    elif not book.at_arrival(o):
                        reason = "ioc_unfilled"
                self.orders.status(o, at, ("submitted", "arrived")[phase - 1])
                self.clocks[o.id] = phase
                if reason:
                    self.done(
                        o,
                        at,
                        "cancelled" if reason == "ioc_unfilled" else "rejected",
                        reason,
                    )

    def done(self, o, t, status, reason=None, seq=None):
        self.orders.finish(o, t, status, reason, seq)
        self.clocks.pop(o.id, None)

    def step(self, e):
        a = e["asset"]
        t = e["ts"]
        kind = e["kind"]
        active = t >= self.cfg.start_ms
        if a not in self.p.positions:
            raise ValueError(f"unconfigured instrument: {a}")
        if kind not in (
            "trade",
            "snapshot",
            "depth",
            "quote",
            "funding",
            "mark",
            "gap",
        ):
            raise ValueError("unsupported event type")
        if "bar" in e and kind != "trade":
            raise ValueError("attach DIB completion to its execution")
        if "gap" in e and (kind != "trade" or type(e["gap"]) is not bool):
            raise ValueError("invalid trade gap marker")
        if kind == "trade":
            positive(e["price"])
            positive(e["quantity"])
        if active and t != self.last_ms:
            self.timers(t)
            if self.cfg.funding == "historical" and min(self.next_funding.values()) < t:
                raise ValueError("missing scheduled funding settlement")
            # Detect unobserved valuation intervals even when this event supplies a new mark.
            for name, p in self.p.positions.items():
                if p.qty:
                    self.p.reference(name, t)
        self.last_ms = t
        c = self.cfg.contracts[a]
        p = self.p
        if kind == "mark":
            mark = positive(e["price"])
            if p.margin:
                p.marks[a] = (t, mark)
        if kind == "trade" and not p.margin:
            p.marks[a] = (t, positive(e["price"]))
        if (
            kind == "snapshot"
            and self.cfg.execution_mode == "book"
            and a in self.orders.pending
        ):
            book = self.execution.books[a]
            if book.time is not None and t - book.time > self.cfg.max_book_age_ms:
                self.done(
                    self.orders.pending[a],
                    t,
                    "cancelled",
                    "book_coverage_gap",
                    e["seq"],
                )
        self.execution.observe(e, c)
        if kind == "snapshot" and self.execution.books[a].valid:
            self.book_seen.add(a)
        if kind in ("depth", "snapshot") and not self.execution.books[a].valid:
            self.r.record(
                "data_issues",
                dict(
                    ts=t, seq=e["seq"], asset=a, reason=self.execution.books[a].problem
                ),
            )
        if kind == "gap" or e.get("gap"):
            self.windows[a].gap()
            self.gaps[a] += 1
            self.r.record(
                "data_issues",
                dict(
                    ts=t,
                    seq=e["seq"],
                    asset=a,
                    reason="source_gap",
                    position=p.positions[a].qty,
                ),
            )
            if a in self.orders.pending:
                self.done(
                    self.orders.pending[a], t, "cancelled", "source_gap", e["seq"]
                )
        if active:
            self.events[kind] += 1
            if kind == "funding":
                self.settle(e, c)
            if kind == "trade":
                self.active_trades[a] += 1
                self.coverage.setdefault(a, [t, t])[1] = t
            matchable = (
                kind == "trade"
                if self.cfg.execution_mode == "trade_only"
                else kind in ("snapshot", "depth")
            )
            o = self.orders.pending.get(a)
            if o and matchable and o.arrival < t:
                self.match(o, e, c)
            # Differences are emitted only when valuation, inventory or cash changed.
            if (
                kind in ("mark", "funding")
                or (o and matchable)
                or (not p.margin and kind == "trade" and p.positions[a].qty)
            ):
                self.record_equity(t, e["seq"])
        if "bar" in e:
            scores = self.windows[a].close(e, active)
            if scores is not None:
                self.decision(e, scores, c)

    def settle(self, e, c):
        a = e["asset"]
        t = e["ts"]
        rate = number(e["rate"])
        if self.cfg.funding == "assume_zero":
            raise ValueError("funding events conflict with explicit zero policy")
        if t != self.next_funding[a]:
            raise ValueError(f"{a}: duplicate or off-schedule funding")
        self.next_funding[a] += c.funding_interval_ms
        if "mark_price" in e:
            self.p.marks[a] = (t, positive(e["mark_price"]))
        cash = self.p.funding(a, t, rate)
        self.r.record(
            "funding",
            dict(
                asset=a,
                ts=t,
                seq=e["seq"],
                rate=rate,
                mark=self.p.reference(a, t),
                qty=self.p.positions[a].qty,
                cashflow=cash,
            ),
        )

    def decision(self, e, scores, c):
        cfg = self.cfg
        a = e["asset"]
        current = self.p.positions[a].qty
        held = e["bar"]["index"] - self.entry_index.get(a, e["bar"]["index"])
        target = cfg.strategy.target(scores, current, held)
        self.r.record(
            "signals",
            dict(
                ts=e["ts"],
                seq=e["seq"],
                asset=a,
                bar=e["bar"],
                scores=scores,
                current=current,
                target=target,
                pending=a in self.orders.pending,
            ),
        )
        if target == current or a in self.orders.pending:
            return
        delta = target - current
        limit = None
        if cfg.strategy.order_type == "limit_ioc":
            side = 1 if delta > 0 else -1
            limit = rounded(
                number(e["price"]) * (1 + side * cfg.strategy.limit_offset_bps / BPS),
                c.tick,
                -side,
            )
        self.order_counts[a] += 1
        self.orders.submit(e, delta, limit, c)

    def match(self, o, e, c):
        t = e["ts"]
        seq = e["seq"]
        takes, reason = self.execution.match(o, e, c)
        for take in takes:
            qty, blocked = self.risk.permitted(o, t, take)
            if qty:
                if self.cfg.execution_mode == "book":
                    self.execution.books[o.asset].consume(o, take, qty)
                old = self.p.positions[o.asset].qty
                change, trip = self.p.apply(o, t, take, qty)
                new = self.p.positions[o.asset].qty
                if new and old * new <= 0:
                    self.entry_index[o.asset] = self.windows[o.asset].index
                elif not new:
                    self.entry_index.pop(o.asset, None)
                o.remaining -= qty
                base = qty * c.multiplier
                self.r.record(
                    "fills",
                    dict(
                        asset=o.asset,
                        ts=t,
                        seq=seq,
                        order_id=o.id,
                        side=o.side,
                        contracts=qty,
                        price=take.price,
                        reference=take.reference,
                        execution_basis=take.basis,
                        depth_update_id=self.execution.books[o.asset].last_seq
                        if self.cfg.execution_mode == "book"
                        else None,
                        liquidity="taker",
                        spread_cost=base * take.spread,
                        slippage_cost=base * take.slippage,
                        impact_cost=base * take.impact,
                        **change,
                    ),
                )
                if trip:
                    self.r.record("round_trips", trip)
                self.orders.status(
                    o, t, "partially_filled" if o.remaining else "filled", seq=seq
                )
            if blocked:
                reason = blocked
                break
            if not o.remaining:
                break
        if not o.remaining:
            del self.orders.pending[o.asset]
            self.clocks.pop(o.id, None)
        else:
            self.done(
                o,
                t,
                "cancelled"
                if reason in ("ioc_unfilled", "print_capacity_or_tick")
                or o.remaining < o.quantity
                else "rejected",
                reason,
                seq,
            )

    def end(self):
        end = self.cfg.end_ms
        if self.cfg.funding == "historical" and min(self.next_funding.values()) < end:
            raise ValueError("missing scheduled funding before end of replay")
        if set(self.active_trades) != set(self.cfg.contracts):
            raise ValueError(
                "missing in-period trade coverage for configured instrument"
            )
        if self.cfg.execution_mode == "book" and self.book_seen != set(
            self.cfg.contracts
        ):
            raise ValueError(
                "book execution requires valid L2 snapshots for every instrument"
            )
        self.timers(end)
        for o in list(self.orders.pending.values()):
            self.done(o, end, "cancelled", "end_of_replay")
        self.record_equity(end, None, True)
