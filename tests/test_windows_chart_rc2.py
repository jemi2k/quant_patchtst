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
from quant_patchtst.workstation.windows.signals import (
    decision_window,
    update_event,
    advance_event,
)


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
                with s.s.db:
                    for i, p in enumerate(prices[:96]):
                        body = wire(
                            dict(
                                idx=i,
                                num_trades=1,
                                close=p,
                                first_ordinal=i,
                                last_ordinal=i,
                                open_time=int(times[i]),
                                close_time=int(times[i]),
                            )
                        )
                        s.s.db.execute(
                            "INSERT INTO bar VALUES(?,?,?,?,?)",
                            ("r", "fixed5k", i, body, digest(body)),
                        )
                row = dict(id="r", asset=s.asset, first=0, status="verified")
                *_, sigma = decision_window(s.s.db, row, "fixed5k", 95)
                e = dict(
                    score=dict(generation="r", cfg="fixed5k"),
                    sigma=sigma,
                    entry_id=None,
                    cursor=95,
                    cursor_time=95,
                    deadline_bar=103,
                    heads={k: dict(status="waiting") for k in ("long", "short")},
                )
                self.assertFalse(update_event(s, row, e))
                s.recording.cursor = 96
                self.assertTrue(update_event(s, row, e))
                self.assertEqual(e["entry_id"], 96)
                for h, result in e["heads"].items():
                    self.assertEqual(result["tp"], target[h + "_target_price"])
                    self.assertEqual(result["sl"], target[h + "_stop_price"])
                    self.assertEqual(result["status"], "recording_end")
            finally:
                await s.close()

    def test_first_touch_and_inclusive_deadline_per_head(self):
        e = dict(
            cursor=20,
            cursor_time=80,
            entry_id=None,
            sigma=0.1,
            heads={k: dict(status="waiting") for k in ("long", "short")},
        )
        advance_event(e, [(21, 80, 100)], 25)
        # A short stop can resolve independently while long remains active.
        advance_event(e, [(22, 80, e["heads"]["short"]["sl"]), (23, 81, 100)], 25)
        self.assertEqual(e["heads"]["short"]["end_id"], 22)
        self.assertEqual(e["heads"]["long"]["status"], "active")
        advance_event(
            e, [(24, 82, 100), (25, 82, e["heads"]["long"]["tp"]), (26, 82, 1)], 25
        )
        self.assertEqual(e["heads"]["long"]["status"], "target")
        self.assertEqual(e["heads"]["long"]["end_id"], 25)
        e = dict(
            cursor=20,
            cursor_time=80,
            entry_id=None,
            sigma=0.1,
            heads={"short": dict(status="waiting")},
        )
        advance_event(e, [(21, 80, 100), (22, 81, 100), (23, 81, 50)], 22)
        self.assertEqual(e["heads"]["short"]["status"], "expiry")
        self.assertEqual(e["heads"]["short"]["end_id"], 22)
