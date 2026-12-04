"""Offline execution and ledger invariants. All prices and scores are synthetic."""

from dataclasses import replace
from decimal import Decimal as D
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

from quant_patchtst.simulation import (
    Backtester,
    BacktestConfig,
    Contract,
    MarketData,
    Threshold,
)
from quant_patchtst.simulation.execution import Book, Order, Take
from quant_patchtst.simulation.portfolio import Portfolio
from quant_patchtst.simulation.config import ZERO


def contract(**kw):
    fields = dict(
        quote_currency="USD",
        multiplier=1,
        tick="0.01",
        lot="0.1",
        quantity_precision=1,
        min_qty="0.1",
        min_notional=1,
        maker_fee="-0.0002",
        taker_fee="0.001",
        leverage=2,
        maintenance_rate="0.1",
        max_position=20,
        funding_interval_ms=1000,
        funding_anchor_ms=100,
    )
    return Contract(**{**fields, **kw})


def config(**kw):
    return BacktestConfig(
        **{
            **dict(
                start_ms=96,
                end_ms=130,
                contracts={"X": contract()},
                strategy=Threshold(".6", ".7", 2, "flat", "flat", True),
                initial_balance=10000,
                max_gross_notional=1000,
                execution_mode="trade_only",
                valuation="mark",
                funding="assume_zero",
                decision_latency_ms=1,
                network_latency_ms=1,
                order_ttl_ms=25,
                max_book_age_ms=50,
                max_reference_age_ms=300,
                half_spread_bps=0,
                slippage_bps=0,
                impact_bps=0,
                trade_participation=1,
            ),
            **kw,
        }
    )


class Probe:
    metadata = {"dib_config": "fixed5k", "model_id": "synthetic/test"}
    device = "cpu"

    def __init__(self):
        self.seen = []

    def predict_from_closes(self, *, closes, metadata):
        self.seen.append((tuple(closes), metadata))
        return SimpleNamespace(scores={"long": [0.9], "short": [0.1]})


def event(t, k, a="X", seq=0, **kw):
    return dict(ts=t, seq=seq, asset=a, kind=k, **kw)


def trade(t, price=100, q=10, **kw):
    return event(t, "trade", price=price, quantity=q, **kw)


def warm(asset="X"):
    return [event(0, "mark", asset, price=100)] + [
        trade(i + 1, a=asset, bar=dict(index=i, generation="g", dib_config="fixed5k"))
        for i in range(96)
    ]


def snap(t=97, seq=0, uid=1):
    return event(
        t,
        "snapshot",
        seq=seq,
        update_id=uid,
        bids=[[99, 2]],
        asks=[[101, 1], [102, "0.5"]],
    )


def delta(t, prev, uid, **kw):
    return event(
        t, "depth", **{**dict(previous_id=prev, update_id=uid, bids=[], asks=[]), **kw}
    )


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.i = 0

    def simulate(self, rows, cfg=None, model=None):
        self.i += 1
        path = self.dir / f"tape{self.i}"
        path.write_text("".join(json.dumps(e) + "\n" for e in rows))
        r = Backtester(model or Probe(), cfg or config(), MarketData(path)).run()
        self.addCleanup(r.close)
        return r

    @staticmethod
    def rows(r, name):
        return [
            json.loads(v) for v in (r.root / (name + ".jsonl")).read_text().splitlines()
        ]

    def test_completed_window_latency_and_no_lookahead(self):
        model = Probe()
        r = self.simulate(
            warm() + [trade(96, 77, seq=2), trade(98, 120), trade(99, 101)], model=model
        )
        self.assertEqual(len(model.seen), 1)
        window, meta = model.seen[0]
        self.assertEqual(window, (100.0,) * 96)
        self.assertEqual(meta["decision_bar_index"], 95)
        (f,) = self.rows(r, "fills")
        self.assertEqual((f["ts"], D(f["price"])), (99, D(101)))
        statuses = [(v["ts"], v["status"]) for v in self.rows(r, "orders")]
        self.assertEqual(
            statuses,
            [(96, "scheduled"), (97, "submitted"), (98, "arrived"), (99, "filled")],
        )
        other = self.simulate(
            warm() + [trade(96, 79, seq=2), trade(98, 1), trade(99, 102)]
        )
        self.assertEqual(self.rows(r, "signals"), self.rows(other, "signals"))
        self.assertNotEqual(self.rows(r, "fills"), self.rows(other, "fills"))

    def test_unknown_order_and_bad_generation_stop_replay(self):
        for rows in (
            warm() + [trade(96)],
            warm() + [trade(94)],
            warm()
            + [
                trade(97, bar={"index": 96, "generation": "x", "dib_config": "fixed5k"})
            ],
            warm()
            + [
                trade(97, bar={"index": 97, "generation": "g", "dib_config": "fixed5k"})
            ],
        ):
            with self.assertRaises(ValueError):
                self.simulate(rows)

    def test_trade_print_capacity_cost_decomposition_and_taker_fee(self):
        cfg = config(
            half_spread_bps=2, slippage_bps=3, impact_bps=5, trade_participation="0.5"
        )
        r = self.simulate(warm() + [trade(99, 100, 3), trade(101, 105)], cfg)
        (f,) = self.rows(r, "fills")
        self.assertEqual(
            [
                D(f[k])
                for k in (
                    "contracts",
                    "price",
                    "spread_cost",
                    "slippage_cost",
                    "impact_cost",
                    "fee",
                )
            ],
            list(map(D, ["1.5", "100.10", ".030", ".045", ".075", ".15015"])),
        )
        self.assertEqual(self.rows(r, "orders")[-1]["status"], "cancelled")
        self.assertEqual(D(r.summary["final_equity"]), D("9999.69985"))
        self.assertEqual(cfg.contracts["X"].fee(D(1000), "maker"), D("-.2"))
        self.assertEqual(f["liquidity"], "taker")

    def test_observed_quote_and_stale_quote_fallback(self):
        events = warm() + [event(97, "quote", bid=99, ask=101), trade(100, 105)]
        for age, price, basis in [
            (5, 101, "observed_bbo_approximation"),
            (2, 105, "print_assumption"),
        ]:
            r = self.simulate(events, config(max_book_age_ms=age))
            (f,) = self.rows(r, "fills")
            self.assertEqual((D(f["price"]), f["execution_basis"]), (price, basis))

    def test_l2_sweep_and_no_passive_fill(self):
        rows = warm() + [snap(), trade(99, 99), delta(100, 1, 2)]
        cfg = config(execution_mode="book")
        r = self.simulate(rows, cfg)
        fills = self.rows(r, "fills")
        self.assertEqual(
            [(v["ts"], D(v["price"]), D(v["contracts"])) for v in fills],
            [(100, 101, 1), (100, 102, D(".5"))],
        )
        self.assertEqual(D(r.summary["spread_cost"]), D("1.5"))
        self.assertEqual(D(r.summary["slippage_cost"]), D(".5"))
        r = self.simulate(
            rows, replace(cfg, strategy=replace(cfg.strategy, order_type="limit_ioc"))
        )
        self.assertFalse(self.rows(r, "fills"))
        self.assertEqual(self.rows(r, "orders")[-1]["reason"], "ioc_unfilled")
        r = self.simulate(
            rows,
            replace(
                cfg,
                strategy=replace(
                    cfg.strategy, order_type="limit_ioc", limit_offset_bps=100
                ),
            ),
        )
        self.assertEqual([D(f["price"]) for f in self.rows(r, "fills")], [101])
        with self.assertRaises(ValueError):
            replace(
                cfg,
                execution_mode="trade_only",
                strategy=replace(cfg.strategy, order_type="limit_ioc"),
            )

    def test_ioc_cannot_capture_newly_marketable_price_or_depth(self):
        cfg = config(execution_mode="book")
        rows = warm() + [snap(), delta(100, 1, 2, asks=[[100, 5], [101, 20]])]
        limit = replace(cfg, strategy=replace(cfg.strategy, order_type="limit_ioc"))
        self.assertEqual(self.simulate(rows, limit).summary["fills"], 0)
        r = self.simulate(rows, cfg)
        self.assertEqual(
            [(D(f["price"]), D(f["contracts"])) for f in self.rows(r, "fills")],
            [(D(101), D(1)), (D(102), D("0.5"))],
        )
        # A snapshot only after arrival cannot retroactively supply an arrival book.
        later = self.simulate(warm() + [snap(99)], cfg)
        self.assertEqual(
            later.summary["order_reason_counts"], {"no_fresh_book_at_arrival": 1}
        )
        self.assertEqual(later.summary["fills"], 0)

    def test_book_gaps_staleness_and_missing_snapshots(self):
        for e, cfg in [
            (delta(100, 3, 4), config(execution_mode="book")),
            (delta(103, 1, 2), config(execution_mode="book", max_book_age_ms=3)),
        ]:
            r = self.simulate(warm() + [snap(), e], cfg)
            self.assertFalse(self.rows(r, "fills"))
            self.assertEqual(
                self.rows(r, "orders")[-1]["reason"], "book_sequence_gap_or_stale"
            )
        with self.assertRaisesRegex(ValueError, "snapshots"):
            self.simulate(warm() + [trade(99)], config(execution_mode="book"))

    def test_consumed_levels_do_not_refill_on_unchanged_snapshot(self):
        b = Book()
        c = contract()
        b.update(snap(), c, 100)
        o = Order(1, "X", 1, D(1), D(1), 0, 0, 0, 999, None)
        f = next(b.offers(o))
        b.consume(o, f, D(1))
        b.update(snap(98, uid=2), c, 100)
        self.assertEqual([v.price for v in b.offers(o)], [102])
        b.update(delta(99, 2, 3, asks=[[101, 2]]), c, 100)
        self.assertEqual(next(b.offers(o)).qty, 1)
        b.update(delta(100, 7, 8), c, 100)
        b.update(snap(101, uid=5), c, 100)
        self.assertFalse(b.valid)
        b.update(snap(102, uid=8), c, 100)
        self.assertTrue(b.valid)
        with self.assertRaises(ValueError):
            b.update(delta(103, 8, 9, asks=[[103, -1]]), c, 100)

    def test_partial_exit_reversal_fees_funding_and_account_identity(self):
        cfg = config(contracts={"X": contract(multiplier=2)})
        p = Portfolio(cfg)
        p.marks["X"] = (100, D(100))

        def fill(s, qty, price):
            o = Order(1, "X", s, D(qty), D(qty), 0, 0, 0, 500, None)
            return p.apply(
                o,
                100,
                Take(D(qty), D(price), D(price), ZERO, ZERO, ZERO, "test"),
                D(qty),
            )[1]

        fill(1, 1, 95)
        fill(1, 1, 105)
        self.assertEqual(p.positions["X"].average, 100)
        self.assertEqual(p.funding("X", 100, D(".01")), -4)
        fill(-1, 1, 110)
        p.marks["X"] = (101, D(105))
        self.assertEqual(p.positions["X"].unrealized(D(105), D(2)), 10)
        first = fill(-1, 2, 90)
        self.assertEqual(p.positions["X"].average, 90)
        p.marks["X"] = (101, D(90))
        self.assertEqual(p.funding("X", 101, D(".01")), D("1.8"))
        second = fill(1, 1, 80)
        pos = p.positions["X"]
        self.assertEqual(pos.qty, 0)
        self.assertEqual(pos.realized, 20)
        self.assertEqual(pos.fees, D("1.14"))
        self.assertEqual(
            first["net_pnl"] + second["net_pnl"], p.cash - cfg.initial_balance
        )
        self.assertEqual(p.cash, D("10016.66"))
        self.assertEqual((pos.closed, pos.wins), (2, 1))

    def test_funding_chronology_and_coverage(self):
        cfg = config(funding="historical")
        settle = event(100, "funding", rate=".01", mark_price=110)
        r = self.simulate(warm() + [trade(99), settle], cfg)
        self.assertEqual(D(r.summary["funding_cashflow"]), D("-2.2"))
        self.assertEqual(D(r.summary["final_equity"]), D("10017.6"))
        # At the same timestamp the actual source sequence determines who pays.
        r = self.simulate(warm() + [settle, trade(100, seq=1)], cfg)
        self.assertEqual(D(r.summary["funding_cashflow"]), 0)
        for rows in (
            [trade(99)],
            [settle, {**settle, "seq": 1}],
            [{**settle, "ts": 101}],
        ):
            with self.assertRaisesRegex(ValueError, "funding"):
                self.simulate(warm() + rows, cfg)
        with self.assertRaisesRegex(ValueError, "zero policy"):
            self.simulate(warm() + [settle], config())

    def test_no_last_trade_margin_substitution(self):
        rows = warm()[1:] + [trade(99)]
        r = self.simulate(rows)
        self.assertEqual(self.rows(r, "orders")[-1]["reason"], "no_fresh_reference")
        cfg = config(
            valuation="unlevered_trade_reference", contracts={"X": contract(leverage=1)}
        )
        r = self.simulate(rows, cfg)
        self.assertIsNone(r.summary["final_account"]["maintenance_margin"])
        self.assertEqual(r.summary["fills"], 1)
        with self.assertRaises(ValueError):
            replace(cfg, funding="historical")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.simulate(
                warm() + [event(98, "mark", price=100), trade(99)],
                config(max_reference_age_ms=4),
            )

    def test_risk_limits_and_maintenance_monitor(self):
        for cfg, reason in [
            (config(max_gross_notional=50), "gross_notional_limit"),
            (config(initial_balance=80), "insufficient_collateral"),
            (config(contracts={"X": contract(max_position=1)}), "position_limit"),
        ]:
            r = self.simulate(warm() + [trade(99)], cfg)
            self.assertEqual(self.rows(r, "orders")[-1]["reason"], reason)
        r = self.simulate(
            warm() + [trade(99), event(100, "mark", price=1)],
            config(initial_balance=110),
        )
        self.assertEqual(r.summary["maintenance_breach_episodes"], 1)
        self.assertGreater(D(r.summary["maximum_drawdown"]), 1)
        self.assertEqual(D(r.summary["per_instrument"]["X"]["final_position"]), 2)

    def test_multi_instrument_common_collateral_and_reproducibility(self):
        rows = [
            {**e, "seq": j}
            for j, a in enumerate(("X", "Y"))
            for e in warm(a) + [trade(99, a=a)]
        ]
        rows.sort(key=lambda e: (e["ts"], e["seq"]))
        cfg = config(
            contracts={"X": contract(), "Y": contract()}, max_gross_notional=300
        )
        a, b = self.simulate(rows, cfg), self.simulate(rows, cfg)
        self.assertEqual(a.summary, b.summary)
        self.assertEqual(self.rows(a, "fills")[0]["asset"], "X")
        self.assertEqual(a.summary["per_instrument"]["Y"]["fills"], 0)
        self.assertEqual(
            (a.root / "manifest.json").read_bytes(),
            (b.root / "manifest.json").read_bytes(),
        )
        a.save(self.dir / "saved")
        with self.assertRaises(FileExistsError):
            a.save(self.dir / "saved")

    def test_gap_resets_windows_and_cancels_pending(self):
        rows = warm() + [event(97, "gap")]
        for i in range(96, 193):
            rows.append(
                trade(i + 2, bar=dict(index=i, generation="g", dib_config="fixed5k"))
            )
        r = self.simulate(rows, config(end_ms=200))
        self.assertEqual(
            [s["bar"]["index"] for s in self.rows(r, "signals")], [95, 192]
        )
        self.assertEqual(self.rows(r, "orders")[1]["reason"], "source_gap")
        self.assertFalse(self.rows(r, "fills"))

    def test_publication_rejects_corruption_and_tail_cannot_hide_time_regression(self):
        r = self.simulate(warm() + [trade(99)])
        (r.root / "fills.jsonl").write_text("broken")
        with self.assertRaisesRegex(ValueError, "checksum"):
            r.save(self.dir / "unpublished")
        self.assertFalse((self.dir / "unpublished").exists())
        with self.assertRaisesRegex(ValueError, "regressing"):
            self.simulate(warm() + [trade(140), trade(98)])

    def test_expiry_filters_and_strategy(self):
        r = self.simulate(warm() + [trade(110)], config(order_ttl_ms=12))
        self.assertEqual(self.rows(r, "orders")[-1]["reason"], "ttl")
        r = self.simulate(
            warm() + [trade(99)],
            config(strategy=replace(config().strategy, size=".25")),
        )
        self.assertEqual(self.rows(r, "orders")[-1]["reason"], "lot_or_minimum")
        s = config().strategy
        self.assertEqual(s.target({"long": 1, "short": 1}, 2), 0)
        self.assertEqual(s.target({"short": 1}, 2), -2)
        self.assertEqual(replace(s, reverse=False).target({"short": 1}, 2), 0)
        self.assertEqual(replace(s, max_holding_bars=3).target({"long": 1}, 2, 3), 0)
        self.assertEqual(s.target({"long": 1}, 0), 2)
        with self.assertRaises(ValueError):
            config(contracts={"X": contract(), "Y": contract(quote_currency="USDT")})


class PreparedAndCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import os

        if not os.environ.get("QUANT_PATCHTST_DIB_PYTHON"):
            raise unittest.SkipTest(
                "integration replay needs the qualified synthetic DIB worker"
            )
        from quant_patchtst.simulation.example import make_example
        from quant_patchtst.training import train, export
        from quant_patchtst.inference import ModelCatalog
        import torch

        torch.set_num_threads(1)
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        demo = make_example(cls.root / "demo")
        cls.demo = demo
        run = train(
            demo / "prepared",
            "fixed5k",
            ["shared"],
            "2024-01-01T00:18:30Z",
            cls.root / "run",
            epochs=1,
        )
        cls.bundle = export(run, cls.root / "bundle")
        cls.predictor = ModelCatalog.open(cls.bundle).load(
            dib_config="fixed5k", condition="shared"
        )

    def test_custom_model_and_native_prepared_windows(self):
        cfg = BacktestConfig(**json.loads((self.demo / "trade_only.json").read_bytes()))
        cfg = replace(
            cfg,
            valuation="unlevered_trade_reference",
            funding="assume_zero",
            contracts={a: replace(c, leverage=1) for a, c in cfg.contracts.items()},
        )
        with Backtester(
            self.predictor,
            cfg,
            MarketData(self.demo / "prepared", prepared_config="fixed5k"),
        ).run() as r:
            manifest = json.loads((r.root / "manifest.json").read_bytes())
            self.assertEqual(
                manifest["model"]["model_id"], self.predictor.metadata["model_id"]
            )
            self.assertEqual(len(manifest["source_files"]), 5)
            self.assertGreater(r.summary["fills"], 0)
            self.assertEqual(set(r.summary["per_instrument"]), {"DEMO_A", "DEMO_B"})
            self.assertEqual(r.summary["data_origin"], "synthetic")

    def test_official_catalog_book_replay(self):
        from quant_patchtst.inference import ModelCatalog

        official = Path(__file__).resolve().parents[1] / "pretrained/final-v1"
        if not official.is_dir():
            self.skipTest("official bundle distributed separately")
        model = ModelCatalog.open(official).load(
            dib_config="fixed5k", condition="short"
        )
        cfg = BacktestConfig(**json.loads((self.demo / "book.json").read_bytes()))
        with Backtester(model, cfg, self.demo / "events.jsonl").run() as r:
            self.assertGreater(r.summary["fills"], 0)
            signal = ReplayTests.rows(r, "signals")[0]
            self.assertEqual(set(signal["scores"]), {"short"})
            self.assertTrue(
                all(f["liquidity"] == "taker" for f in ReplayTests.rows(r, "fills"))
            )

    def test_ambiguous_clock_ties_and_source_integrity(self):
        from quant_patchtst.simulation.example import BASE

        cfg = BacktestConfig(**json.loads((self.demo / "book.json").read_bytes()))
        supplement = self.root / "ambiguous"
        supplement.write_text(json.dumps(event(BASE, "mark", a="DEMO_A", price="40")))
        with self.assertRaisesRegex(ValueError, "cross-feed order"):
            Backtester(
                self.predictor,
                cfg,
                MarketData(
                    self.demo / "prepared",
                    prepared_config="fixed5k",
                    supplement=supplement,
                ),
            ).run()
        # Copy just the manifest; compare an intentionally changed first artifact with its frozen digest.
        import shutil

        tampered = self.root / "bad"
        (tampered / "DEMO_A").mkdir(parents=True)
        for name in ("dataset.json", "dataset.sha256"):
            shutil.copyfile(self.demo / "prepared" / name, tampered / name)
        (tampered / "DEMO_A/trades.parquet").write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            MarketData(tampered, prepared_config="fixed5k").open(
                cfg.contracts, "fixed5k"
            )


class ResearchAdapterTests(unittest.TestCase):
    def test_month_slice_keeps_physical_order_and_skips_partial_first_bar(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from quant_patchtst.simulation.research import completions, ResearchMonth

        with TemporaryDirectory() as d:
            tape = Path(d) / "bars"
            pq.write_table(
                pa.table(
                    dict(
                        num_trades=[3, 5, 2, 2],
                        close=[1.0, 2.0, 3.0, 4.0],
                        close_time=[5, 5, 6, 7],
                    )
                ),
                tape,
                row_group_size=2,
            )
            self.assertEqual(
                list(completions(tape, 6, 10)),
                [(7, 1, 5, 2.0, True), (9, 2, 6, 3.0, False)],
            )
            with self.assertRaisesRegex(ValueError, "pre-holdout"):
                ResearchMonth(d, "2025-10")
