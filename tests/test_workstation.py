"""Read-only workstation regressions. Inputs are synthetic or January 2020 development data."""

import asyncio
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from quant_patchtst.workstation.store import Store, wire, now
from quant_patchtst.workstation.feeds import Binance, Depth
from quant_patchtst.workstation.protocol import decode, frame
from quant_patchtst.workstation import archive

ASSET = "ETHUSDT"


def trade(a, **fields):
    return dict(
        dict(
            e="aggTrade", s=ASSET, p="100", q="2", T=100, E=103, f=a, l=a, a=a, m=False
        ),
        **fields,
    )


def wrapped(e):
    return wire(dict(stream=e["s"].lower() + "@aggTrade", data=e))


class StoreTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "db"
        self.s = Store(self.path)
        self.addCleanup(lambda: self.s.db.close())

    def capture(self, *events):
        self.s.capture([("market", 107, wrapped(e)) for e in events])
        self.s.drain()

    def status(self):
        return self.s.current(ASSET)["status"]

    def test_durable_capture_before_cursor_and_equal_times(self):
        self.s.capture([("market", 107, wrapped(trade(i))) for i in (8, 9)])
        self.assertEqual(self.s.setting("raw_cursor", 0), 0)
        self.s.db.close()
        self.s = Store(self.path)
        self.s.drain()
        self.capture(trade(9, q="2.00"))
        self.assertEqual(self.status(), "verified")
        self.assertEqual(
            self.s.db.execute("select count(*) from tape").fetchone()[0], 2
        )
        t, r, raw = self.s.db.execute(
            "select t.t,r.received,r.payload from tape t join raw r on r.id=t.raw_id limit 1"
        ).fetchone()
        self.assertEqual((t, r, json.loads(raw)["data"]["E"]), (100, 107, 103))

    def test_conflict_inversion_and_fresh_generation(self):
        self.capture(trade(1), trade(1, p="99"))
        self.assertEqual(self.status(), "quarantined")
        sid = self.s.current(ASSET)["id"]
        with self.s.db:
            self.s.restart_generation(ASSET)
            self.s.pause(ASSET, "disconnect before first trade")
        self.capture(trade(20), trade(21, T=99))
        self.assertEqual(self.status(), "quarantined")
        self.assertNotEqual(sid, self.s.current(ASSET)["id"])

    def test_bridge_requires_exact_two_sided_overlap(self):
        self.capture(trade(5), trade(8), trade(9))
        self.assertEqual(self.status(), "recovering")
        page = [trade(i) for i in range(5, 9)]
        for x in page:
            del x["E"]
        self.s.capture(
            [("rest_page", 120, wire(dict(e="rest_page", s=ASSET, data=page)))]
        )
        self.s.drain()
        self.s.repair(ASSET, page[:-1], 4)
        self.assertEqual(self.status(), "recovering")
        self.s.capture(
            [("recovery", 121, wire(dict(e="repair", s=ASSET, trades=page)))]
        )
        self.s.drain()
        self.assertEqual(self.status(), "verified")
        self.assertEqual(self.s.current(ASSET)["last"], 9)
        self.assertEqual(
            self.s.db.execute(
                "select count(*) from tape where origin='catch-up'"
            ).fetchone()[0],
            4,
        )

    def test_wrong_rest_overlap_or_price_rejected(self):
        self.capture(trade(5), trade(7))
        self.s.repair(ASSET, [trade(5), trade(6), trade(7, q=3)], 1)
        self.assertEqual(self.status(), "quarantined")

    def test_wrong_channel_cannot_create_control_events(self):
        self.capture(trade(1))
        self.s.capture(
            [
                (
                    "market",
                    105,
                    wire(
                        dict(
                            stream="ethusdt@aggTrade",
                            data=dict(e="new_generation", s=ASSET),
                        )
                    ),
                )
            ]
        )
        self.s.drain()
        self.assertEqual(self.status(), "recovering")
        self.assertEqual(
            self.s.db.execute("select count(*) from stream").fetchone()[0], 1
        )

    def test_invalid_raw_stops_cursor(self):
        self.s.capture([("market", 103, wrapped(trade(1)))])
        with self.s.db:
            self.s.db.execute("update raw set payload='{}'")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.s.drain()
        self.assertEqual(self.s.setting("raw_cursor", 0), 0)

    def test_malformed_trade_is_quarantined(self):
        self.capture(trade(2, q="-1"))
        self.assertEqual(self.status(), "quarantined")


class BookTests(unittest.TestCase):
    def setUp(self):
        self.b = Depth()
        self.t = now()
        self.b.snapshot(dict(lastUpdateId=10, bids=[["9", "1"]], asks=[["12", "1"]]))

    def delta(self, first, end, prior, **kw):
        return dict(
            dict(
                U=first, u=end, pu=prior, E=self.t + 1, T=self.t, b=[["10", "2"]], a=[]
            ),
            **kw,
        )

    def test_bridge_duplicate_updates_delete_stale(self):
        self.assertFalse(self.b.top())
        self.b.apply(self.delta(7, 9, 6))
        first = self.delta(8, 11, 7)
        self.b.apply(first)
        self.b.apply(first)
        self.assertEqual(self.b.top()["bid"], "10")
        self.b.apply(self.delta(12, 13, 11, b=[["10", "0"]]))
        self.assertEqual(self.b.top()["bid"], "9")
        with patch("quant_patchtst.workstation.feeds.now", return_value=self.t + 5001):
            self.assertFalse(self.b.top())

    def test_gap_requires_fresh_snapshot(self):
        with self.assertRaisesRegex(ValueError, "chain"):
            self.b.apply(self.delta(11, 13, 10))
        self.b.apply(self.delta(8, 10, 7))
        with self.assertRaisesRegex(ValueError, "chain"):
            self.b.apply(self.delta(14, 16, 13))
        self.b.snapshot(dict(lastUpdateId=17, bids=[["9", "1"]], asks=[["12", "2"]]))
        self.assertFalse(self.b.top())
        self.b.apply(self.delta(16, 18, 15))
        self.assertTrue(self.b.top())

    def test_crossed_book(self):
        with self.assertRaisesRegex(ValueError, "crossed"):
            self.b.apply(self.delta(9, 10, 8, b=[["13", "1"]]))


class FeedTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.s = Store(Path(self.tmp.name) / "db")
        self.f = Binance(self.s, (ASSET,))

    async def asyncTearDown(self):
        self.s.db.close()
        self.tmp.cleanup()

    async def test_disconnect_recaptures_then_verifies_rest_overlap(self):
        feed = self.f
        feed.http = MagicMock()
        cm = feed.http.ws_connect.return_value
        cm.__aenter__ = AsyncMock(return_value=object())
        feed.receive = AsyncMock(
            side_effect=[
                wrapped(trade(1)),
                ConnectionError("lost"),
                wrapped(trade(3)),
                asyncio.CancelledError(),
            ]
        )
        with (
            patch("asyncio.sleep", new=AsyncMock()),
            self.assertRaises(asyncio.CancelledError),
        ):
            await feed.retry("market", feed.market)
        self.assertEqual(feed.retries["market"], 1)
        self.assertEqual(self.s.current(ASSET)["status"], "recovering")
        feed.rest = AsyncMock(
            return_value=[
                {k: v for k, v in trade(i).items() if k not in ("s", "e", "E")}
                for i in (1, 2, 3)
            ]
        )
        with (
            patch(
                "asyncio.sleep",
                new=AsyncMock(side_effect=[None, asyncio.CancelledError()]),
            ),
            self.assertRaises(asyncio.CancelledError),
        ):
            await feed.recover()
        self.assertEqual(self.s.current(ASSET)["status"], "verified")
        self.assertEqual(self.s.current(ASSET)["last"], 3)
        self.assertEqual(
            self.s.db.execute(
                "select count(*) from raw where feed='rest_page'"
            ).fetchone()[0],
            1,
        )

    async def test_depth_resynchronizes_after_lost_sequence(self):
        f = self.f
        f.http = MagicMock()
        snap = dict(lastUpdateId=10, bids=[["9", "1"]], asks=[["12", "1"]])
        f.rest = AsyncMock(side_effect=[snap, dict(snap, lastUpdateId=20)])

        def msg(first, end, prior):
            return wire(
                dict(
                    stream="ethusdt@depth@100ms",
                    data=dict(
                        e="depthUpdate",
                        s=ASSET,
                        U=first,
                        u=end,
                        pu=prior,
                        E=now(),
                        T=now(),
                        b=[],
                        a=[],
                    ),
                )
            )

        f.receive = AsyncMock(
            side_effect=[
                msg(9, 11, 8),
                msg(15, 16, 14),
                msg(19, 21, 18),
                asyncio.CancelledError(),
            ]
        )
        with (
            patch("asyncio.sleep", new=AsyncMock()),
            self.assertRaises(asyncio.CancelledError),
        ):
            await f.retry(ASSET, lambda: f.depth(ASSET))
        self.assertEqual(f.books[ASSET].top()["update"], 21)
        self.assertEqual(f.rest.await_count, 2)

    async def test_connector_mark_and_funding(self):
        f = self.f
        f.http = MagicMock()
        mark = dict(
            e="markPriceUpdate",
            s=ASSET,
            E=now(),
            T=now() + 1000,
            p="102.25",
            r="-0.0001",
        )
        f.receive = AsyncMock(
            side_effect=[
                wire(dict(stream="ethusdt@markPrice@1s", data=mark)),
                asyncio.CancelledError(),
            ]
        )
        with self.assertRaises(asyncio.CancelledError):
            await f.market()
        self.assertEqual(f.marks[ASSET]["rate"], "-0.0001")
        self.assertEqual(f.marks[ASSET]["event"], mark["E"])


class ResourceTests(unittest.TestCase):
    def test_versioned_protocol(self):
        self.assertEqual(decode(frame({"op": "view"}))["op"], "view")
        with self.assertRaises(ValueError):
            decode(b'{"v":17}\n')

    def test_recorded_window_matches_real_trades(self):
        spec = archive.example()
        self.assertEqual(len(spec["times"]), 96)
        end = spec["preview_end_id"] - spec["first_id"]
        last = json.loads(next(archive.events(end))[0])
        self.assertEqual(
            (last["a"], last["p"], last["T"]),
            (spec["preview_end_id"], spec["closes"][-1], spec["times"][-1]),
        )
        self.assertNotIn("E", last)


@unittest.skipUnless(
    os.environ.get("QUANT_PATCHTST_DIB_PYTHON"), "requires qualified DIB runtime"
)
class KernelTests(unittest.TestCase):
    def test_all_five_against_historical_builder_and_independent_replay(self):
        import subprocess
        import pyarrow as pa
        import pyarrow.parquet as pq
        import numpy as np
        import quant_patchtst.training
        from quant_patchtst.workstation.worker import Worker
        from quant_patchtst.workstation.processing import Processor

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = pq.read_table(archive.ROOT / "eth-202001.parquet")
            t = pa.table(
                dict(
                    price=record["price"],
                    quantity=record["quantity"],
                    aggressor=np.where(record["is_buyer_maker"].to_numpy(), -1, 1),
                    event_time_ms=record["transact_time"],
                )
            )
            pq.write_table(t, root / "trade.parquet")
            proc = Processor(root / "state", Worker())
            self.addCleanup(proc.close)
            configs = proc.worker.info["configs"]
            subprocess.run(
                [
                    os.environ["QUANT_PATCHTST_DIB_PYTHON"],
                    "-IB",
                    str(
                        Path(quant_patchtst.training.__file__).with_name(
                            "dib_worker.py"
                        )
                    ),
                    str(root / "trade.parquet"),
                    str(root),
                    *configs,
                ],
                check=True,
                timeout=180,
            )
            store = proc.store
            # Journal enough real trades to cover the initial checkpoint and cut mid-bar.
            expected = {}
            for cfg in configs:
                expected[cfg] = pq.read_table(root / cfg / "bars.parquet").to_pylist()
                self.assertEqual(
                    json.loads((root / cfg / "dib.json").read_text())[
                        "independent_replay"
                    ],
                    "PASS",
                )
            spec = archive.example()
            cut = 8193
            # Exercise a compact online checkpoint through Processor, including a damaged checkpoint.
            for n, block in enumerate(archive.events(0)):
                if n * 512 >= cut:
                    break
                store.capture(
                    [("archive", 123, text) for text in block[: cut - n * 512]]
                )
                store.drain()
            while proc.advance():
                pass
            row = store.db.execute("select * from stream").fetchone()
            self.assertEqual((row["done"], row["checkpoint_n"]), (cut, 8192))
            self.assertEqual(json.loads(row["tail"])["fixed5k"]["count"], cut)
            with store.db:
                store.db.execute("update stream set checkpoint_hash='bad'")
            proc.offset.clear()
            with self.assertRaisesRegex(ValueError, "checksum"):
                proc.advance()
            with store.db:
                store.db.execute(
                    "update stream set checkpoint_hash=?", (row["checkpoint_hash"],)
                )
            self.assertEqual(proc.advance(), 1)

            # Feed the same archive in irregular batches, resume all five numerical states.
            w = proc.worker
            sid = "historical-parity"
            w.call("restore", sid, states={}, kernel=w.info["kernel"])
            inputs = list(
                zip(
                    record["price"].to_pylist(),
                    record["quantity"].to_pylist(),
                    record["is_buyer_maker"].to_pylist(),
                    record["transact_time"].to_pylist(),
                )
            )
            out = {cfg: [] for cfg in configs}
            stride = 1373
            for i in range(0, len(inputs), stride):
                checkpoint = i == stride * 17
                res = w.call(
                    "apply", sid, trades=inputs[i : i + stride], checkpoint=checkpoint
                )
                for cfg, part in res["output"].items():
                    out[cfg].extend(part["bars"])
                if checkpoint:
                    w.call("drop", sid)
                    w.call(
                        "restore", sid, states=res["states"], kernel=w.info["kernel"]
                    )
            for cfg in configs:
                ord0 = 0
                self.assertEqual(len(out[cfg]), len(expected[cfg]))
                for idx, (online, historical) in enumerate(
                    zip(out[cfg], expected[cfg])
                ):
                    ord1 = ord0 + historical["num_trades"]
                    self.assertEqual(
                        online,
                        dict(
                            historical,
                            idx=idx,
                            first_ordinal=ord0,
                            last_ordinal=ord1 - 1,
                        ),
                    )
                    ord0 = ord1
                tail = json.loads((root / cfg / "dib.json").read_text())["tail"]
                part = res["output"][cfg]
                for src, dest in dict(
                    num_trades="count",
                    imbalance="theta",
                    volume="volume",
                    quote_volume="quote_volume",
                    open_time="open_time",
                    close_time="close_time",
                ).items():
                    self.assertEqual(tail[src], part[dest])
                self.assertEqual(ord0 + part["count"], spec["records"])

    def test_processor_blocks_jobs_on_gap_and_window_damage(self):
        from quant_patchtst.workstation.worker import Worker
        from quant_patchtst.workstation.processing import Processor, selection
        import gzip

        with tempfile.TemporaryDirectory() as tmp:
            proc = Processor(Path(tmp) / "state", Worker())
            self.addCleanup(proc.close)
            bundle = Path(__file__).resolve().parents[1] / "pretrained/final-v1"
            if not bundle.exists():
                self.skipTest("requires official bundle")
            s = proc.store
            proc.select(selection(bundle, "fixed5k", "long"))
            with gzip.open(archive.ROOT / "demo.jsonl.gz", "rt") as f:
                block = [
                    ("demo", 120, line.strip()) for line in f if '"ETHUSDT"' in line
                ]
            s.capture(block)
            while s.drain():
                pass
            while proc.advance():
                pass
            jobs = s.db.execute("select count(*) from job").fetchone()[0]
            self.assertGreater(jobs, 0)
            self.assertEqual(s.db.execute("select min(idx) from job").fetchone()[0], 95)
            self.assertEqual(proc.predict(1), 1)
            sig = json.loads(s.db.execute("select body from signal").fetchone()[0])
            self.assertEqual(set(sig["scores"]), {"long"})
            self.assertEqual(sig["first_bar"], 0)
            with s.db:
                s.pause(ASSET, "sequence lost")
            self.assertEqual(proc.predict(2), 0)
            self.assertEqual(proc.advance(), 0)
            with s.db:
                s.db.execute("update stream set status='verified'")
                s.db.execute("update bar set sha='damaged' where idx=95")
            with self.assertRaisesRegex(ValueError, "damaged"):
                proc.predict(1)
            self.assertEqual(
                s.db.execute("select count(*) from signal").fetchone()[0], 1
            )


if __name__ == "__main__":
    unittest.main()
