"""Chart data contracts: recorded windows, dynamic discovery and signal provenance."""

import asyncio
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock

import numpy as np

from quant_patchtst.workstation.store import Store, digest, now, wire
from quant_patchtst.workstation.windows.recording import Recording
from quant_patchtst.workstation.windows.service import (
    ChartService,
    instruments,
    public_candles,
)


class ChartDataTests(unittest.TestCase):
    def test_roster_filters_contracts_without_training_asset_gate(self):
        symbol = dict(
            symbol="NEWUSDT",
            contractType="PERPETUAL",
            quoteAsset="USDT",
            status="TRADING",
        )
        self.assertEqual(
            instruments(
                dict(
                    symbols=[
                        symbol,
                        dict(symbol, quoteAsset="USDC"),
                        dict(symbol, status="PENDING_TRADING"),
                        dict(symbol, contractType="CURRENT_QUARTER"),
                    ]
                )
            ),
            ["NEWUSDT"],
        )
        with tempfile.TemporaryDirectory() as tmp:
            s = Store(Path(tmp) / "db", ["NEWUSDT"])
            try:
                tick = dict(
                    s="NEWUSDT",
                    e="aggTrade",
                    p="2",
                    q="1",
                    m=False,
                    T=10,
                    E=11,
                    f=1,
                    l=1,
                    a=1,
                )
                s.capture(
                    [("market", 12, wire(dict(stream="newusdt@aggTrade", data=tick)))]
                )
                s.drain()
                self.assertEqual(s.current("NEWUSDT")["status"], "verified")
            finally:
                s.db.close()

    def test_recorded_time_candle_excludes_future_extreme_and_pages(self):
        r = Recording.__new__(Recording)
        r.times = np.array([0, 100, 59999, 60000, 60000, 120000])
        r.prices = np.array([4, 3, 5, 6, 99, 7])
        r.boundaries = {}
        r.cursor = 3
        candles = r.candles(60, None, None, 20)
        self.assertEqual([(b["time"], b["high"]) for b in candles], [(0, 5), (60, 6)])
        self.assertEqual(r.candles(60, 60, None, 20), candles[:1])
        r.cursor = 5
        self.assertEqual([b["high"] for b in r.candles(60, None, 60, 2)], [99, 7])

    def test_malformed_exchange_candles_fail_closed(self):
        row = [60000, "2", "4", "1", "3", 0, 119999]
        self.assertEqual(public_candles([row], 60)[0]["time"], 60)
        for bad in (
            [row, row],
            [row[:6] + [120000]],
            [[60001, *row[1:]]],
            [[row[0], 2, 1, 4, 3, 0, 119999]],
        ):
            with self.assertRaises(ValueError):
                public_candles(bad, 60)


class LiveReadTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_discovery_history_and_stale_status(self):
        with tempfile.TemporaryDirectory() as d:
            s = ChartService(d, "live", "NEWUSDT")
            try:
                s.public = AsyncMock(
                    return_value={
                        "symbols": [
                            dict(
                                symbol=s.asset,
                                contractType="PERPETUAL",
                                quoteAsset="USDT",
                                status="TRADING",
                            )
                        ]
                    }
                )
                self.assertEqual(await s.discover(), [s.asset])
                s.public.return_value = [[60000, 2, 4, 1, 3, 0, 119999]]
                self.assertEqual((await s.candles("1m", 120, None))[0]["close"], 3)
                s.public.assert_awaited_with(
                    "klines",
                    dict(symbol=s.asset, interval="1m", limit=300, endTime=119999),
                )
                self.assertFalse(s.state("fixed5k")["ready"])
                s.feed.health["market"] = "connected"
                s.feed.last_trade[s.asset] = (
                    now() - 11000,
                    now() - 11000,
                    now() - 11000,
                )
                self.assertFalse(s.state("fixed5k")["fresh"])
            finally:
                await s.close()


@unittest.skipUnless(
    os.getenv("QUANT_PATCHTST_DIB_PYTHON"), "requires qualified isolated worker"
)
class RecordedChartTests(unittest.IsolatedAsyncioTestCase):
    async def test_models_scores_alignment_stop_gap_and_duplicate_protection(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(__file__).resolve().parents[1]
            s = ChartService(d, "archive")
            try:
                await s.initialize()
                self.assertEqual(
                    {c: len(bs) for c, bs in s.recording.bars.items()},
                    {
                        "fixed5k": 97,
                        "fixed10k": 8,
                        "fixed20k": 4,
                        "fixed28k": 2,
                        "dynema28k": 5,
                    },
                )
                start = s.recording.cursor
                await asyncio.sleep(0.26)
                self.assertGreater(s.recording.cursor, start)
                self.assertIsNone(s.event)
                for model in await s.command(
                    dict(op="models", path=str(root / "pretrained/final-v1"))
                ):
                    await s.command(
                        dict(
                            op="select",
                            path=str(root / "pretrained/final-v1"),
                            cfg=model["dib_config"],
                            condition=model["condition"],
                            device="cpu",
                        )
                    )
                for h in ("long", "short", "shared"):
                    await s.command(
                        dict(
                            op="select",
                            cfg="fixed5k",
                            condition=h,
                            device="cpu",
                            path=str(root / "pretrained/final-v1"),
                        )
                    )
                    event = await s.command(dict(op="generate"))
                    score = event["score"]
                    self.assertIsNotNone(score)
                    self.assertEqual(
                        set(score["scores"]),
                        {"long", "short"} if h == "shared" else {h},
                    )
                    self.assertEqual(score["idx"], 95)
                    self.assertEqual(
                        score["window_sha256"],
                        "e455a60252a22daf0298a9a36ec13db948bb50efed4086b05b0b33edb8b74e11",
                    )
                    if h == "shared":
                        self.assertAlmostEqual(
                            score["scores"]["long"], 0.2949832674, places=5
                        )
                    await asyncio.sleep(0.26)
                    again = await s.command(dict(op="generate"))
                    self.assertNotEqual(again["id"], event["id"])
                    self.assertGreater(
                        again["decision_agg_id"], event["decision_agg_id"]
                    )
                    self.assertEqual(
                        again["score"]["window_sha256"], score["window_sha256"]
                    )
                    self.assertTrue(
                        again["entry_id"] is None
                        or again["entry_id"] == again["decision_agg_id"] + 1
                    )
                    self.assertEqual(
                        s.s.db.execute(
                            "SELECT count(*) FROM signal WHERE idx=95 AND model=?",
                            (
                                digest(
                                    wire([s.selected["sha256"], s.selected["weight"]])
                                ),
                            ),
                        ).fetchone()[0],
                        1,
                    )
                with s.s.db:
                    s.s.pause(s.asset, "test gap", True)
                f = await s.command(dict(op="frame", cfg="fixed5k", axis="dib"))
                self.assertFalse(f["state"]["ready"])
                self.assertIsNone(f["event"])
                self.assertFalse(f["signals"])
            finally:
                await s.close()
