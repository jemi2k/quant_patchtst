"""Manufacture a synthetic market capture around genuinely prepared Phase 6 DIBs."""

from pathlib import Path
from math import sin
import json

from quant_patchtst.training.common import stage
from .market import MarketData
from .config import plain

BASE = 1704067200000


def make_example(output, *, prepared=None, worker_python=None):
    """Generate a reproducible two-instrument software demonstration."""
    with stage(output) as tmp:
        if prepared is None:
            from quant_patchtst.training import example, prepare

            prepared = prepare(
                example(tmp / "source"),
                ["fixed5k"],
                tmp / "prepared",
                worker_python=worker_python,
            )
        assets = ("DEMO_A", "DEMO_B")
        spec = dict(
            quote_currency="USD",
            multiplier="1",
            tick="0.001",
            lot="0.001",
            quantity_precision=3,
            min_qty="0.001",
            min_notional="0.01",
            maker_fee="0.0001",
            taker_fee="0.0005",
            leverage="2",
            maintenance_rate="0.005",
            max_position="1",
            funding_interval_ms=10_000,
            funding_anchor_ms=BASE,
        )
        cfg = dict(
            data_origin="synthetic",
            start_ms=BASE + 1_110_000,
            end_ms=BASE + 1_130_000,
            contracts={s: spec for s in assets},
            strategy=dict(
                long_threshold="0",
                short_threshold="0",
                size="0.05",
                neutral="flat",
                conflict="long",
                reverse=True,
                max_holding_bars=7,
            ),
            initial_balance="10000",
            max_gross_notional="100",
            funding="historical",
            valuation="mark",
            decision_latency_ms=1,
            network_latency_ms=2,
            max_book_age_ms=1500,
            max_reference_age_ms=2200,
            order_ttl_ms=1600,
        )
        from .config import Contract

        sources, trades = MarketData(prepared, prepared_config="fixed5k").open(
            {a: Contract(**spec) for a in assets}, "fixed5k"
        )
        # Cross-feed chronology is declared by this generator. The synthetic reference
        # process is independent of future trades; its event order is recorded below.
        books = {a: 0 for a in assets}
        next_ms = BASE
        sequence = 0
        with (tmp / "events.jsonl").open("w") as f:

            def emit(t, a, k, **payload):
                nonlocal sequence
                sequence += 1
                f.write(
                    json.dumps(
                        dict(ts=t, seq=sequence, asset=a, kind=k, **payload),
                        sort_keys=True,
                    )
                    + "\n"
                )

            for e in trades:
                t = e["ts"]
                if t >= cfg["end_ms"]:
                    break
                while next_ms <= t:
                    step = (next_ms - BASE) // 1000
                    for j, a in enumerate(assets):
                        mid = 40 + 50 * j + round(sin(step / 12 + j) * 0.3, 2)
                        emit(next_ms, a, "mark", price=round(mid, 3))
                        if (next_ms - BASE) % 10_000 == 0:
                            emit(next_ms, a, "funding", rate="0.0001")
                        bid, ask = round(mid - 0.01, 3), round(mid + 0.01, 3)
                        emit(next_ms, a, "quote", bid=bid, ask=ask)
                        # Snapshots reset prices; contiguous deltas repeat current absolute size.
                        books[a] += 1
                        emit(
                            next_ms,
                            a,
                            "snapshot",
                            update_id=books[a],
                            bids=[[bid, "0.03"], [round(bid - 0.01, 3), "0.04"]],
                            asks=[[ask, "0.03"], [round(ask + 0.01, 3), "0.04"]],
                        )
                        books[a] += 1
                        emit(
                            next_ms,
                            a,
                            "depth",
                            previous_id=books[a] - 1,
                            update_id=books[a],
                            bids=[],
                            asks=[],
                        )
                    next_ms += 1000
                emit(
                    t,
                    e["asset"],
                    "trade",
                    **{k: e[k] for k in ("quantity", "price", "gap", "bar") if k in e},
                )
        for mode, costs in (("book", (0, 0, 0, 1)), ("trade_only", (1, 2, 1, "0.5"))):
            settings = dict(
                **cfg,
                execution_mode=mode,
                **dict(
                    zip(
                        (
                            "half_spread_bps",
                            "slippage_bps",
                            "impact_bps",
                            "trade_participation",
                        ),
                        costs,
                    )
                ),
            )
            (tmp / (mode + ".json")).write_text(
                json.dumps(plain(settings), indent=2) + "\n"
            )
        (tmp / "source.json").write_text(
            json.dumps(
                dict(
                    description="Synthetic demonstration; generated book, quotes, marks and funding",
                    prepared_sha256={name: h for name, (_, h) in sources.items()},
                ),
                indent=2,
            )
            + "\n"
        )
    return Path(output)
