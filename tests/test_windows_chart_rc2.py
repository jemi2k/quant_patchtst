"""Boundary checks for the Windows chart's trade handoff and visual levels."""

import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np

from data_engine.labels import APPROVED_CONFIG, TradeBar, iter_labels
from quant_patchtst.workstation.store import digest, wire
from quant_patchtst.workstation.windows.history import warm_history
from quant_patchtst.workstation.windows.service import ChartService


class ChartCandidateTests(unittest.IsolatedAsyncioTestCase):
    async def test_prefix_meets_live_anchor_exactly_once(self):
        for conflict in (False, True):
            with self.subTest(conflict=conflict), tempfile.TemporaryDirectory() as root:
                s = ChartService(root, "live", "ETHUSDT")
                page = [
                    dict(a=i, f=i, l=i, p="10", q="1", m=False, T=100 + i)
                    for i in range(4)
                ]

                def capture(i):
                    e = dict(
                        a=i,
                        f=i,
                        l=i,
                        p="10",
                        q="1",
                        m=False,
                        T=100 + i,
                        E=110 + i,
                        e="aggTrade",
                        s=s.asset,
                    )
                    s.feed.capture("market", dict(stream="ethusdt@aggTrade", data=e))

                async def rest(*args, **kwargs):
                    capture(4)  # a live event received during the REST request
                    return page[:-1] + [dict(page[-1], p="11" if conflict else "10")]

                try:
                    capture(3)
                    s.feed.rest = AsyncMock(side_effect=rest)
                    await warm_history(s)
                    capture(4)  # duplicate at socket handoff
                    capture(5)
                    row = s.s.current(s.asset)
                    self.assertEqual(row["status"], "verified")
                    tape = s.s.db.execute("SELECT * FROM tape ORDER BY a").fetchall()
                    self.assertEqual(
                        [r["a"] for r in tape], list(range(3 if conflict else 0, 6))
                    )
                    for r in tape:
                        self.assertEqual(digest(wire(tuple(r)[:-1])), r["sha"])
                    self.assertEqual(bool(s.history_notice), conflict)
                finally:
                    await s.close()

    async def test_next_execution_levels_match_the_training_labels(self):
        with tempfile.TemporaryDirectory() as root:
            s = ChartService(root, "archive")
            try:
                prices = np.array([100 + (i % 9) for i in range(97)], dtype=float)
                times = np.minimum(np.arange(97), 95)
                bars = [
                    TradeBar(
                        t,
                        t,
                        p,
                        p,
                        p,
                        p,
                        np.array([p]),
                        np.array([t]),
                        np.array([False]),
                    )
                    for t, p in zip(times, prices)
                ]
                target = next(
                    iter_labels(
                        bars,
                        asset=s.asset,
                        dib_config="fixed5k",
                        generation="r",
                        config=APPROVED_CONFIG,
                    )
                )
                s.recording = SimpleNamespace(
                    first=0, cursor=95, prices=prices, times=times
                )
                hashes = []
                with s.s.db:
                    for i, p in enumerate(prices[:96]):
                        body = wire(dict(close=p))
                        hashes.append(digest(body))
                        s.s.db.execute(
                            "INSERT INTO bar VALUES(?,?,?,?,?)",
                            ("r", "fixed5k", i, body, hashes[-1]),
                        )
                score = dict(
                    generation="r",
                    cfg="fixed5k",
                    idx=95,
                    last_agg_id=95,
                    decision_time=95,
                    window_sha256=digest(wire(hashes)),
                )
                self.assertIsNone(s.levels(score))
                s.recording.cursor = 96
                levels = s.levels(score)
                for head in ("long", "short"):
                    self.assertEqual(
                        levels[head],
                        dict(
                            tp=target[head + "_target_price"],
                            sl=target[head + "_stop_price"],
                        ),
                    )
            finally:
                await s.close()
