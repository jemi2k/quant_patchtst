"""Coverage selection uses calendar metadata, DIB times/counts and validity masks only."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data_engine.cpcv_coverage import coverage_rows, select_boundary


EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
DAY = timedelta(days=1)
DAY_MS = 86400000


def stamp(s):
    return (datetime.fromisoformat(s).replace(tzinfo=timezone.utc) - EPOCH) // timedelta(milliseconds=1)


def tape(root, asset, start="2024-01-01", end="2026-09-28", *, gap=None, valid=True):
    start_ms, end_ms = stamp(start), stamp(end)
    days = np.arange(start_ms, end_ms+1, DAY_MS, dtype=np.int64)
    bars_path, label_path = root / (asset+"-bars.parquet"), root / (asset+"-labels.parquet")
    # No close/price, outcomes, event-ending times or class signs exist in this fixture.
    pq.write_table(pa.table(dict(open_time=days-1, close_time=days, num_trades=np.ones(len(days), dtype=np.int64))),
                   bars_path)
    masks = np.full(len(days)-95, valid, dtype=bool)
    pq.write_table(pa.table(dict(long_valid=masks, short_valid=masks)), label_path)
    from_day = datetime.fromisoformat(start)
    months = sorted({(from_day + i*DAY).strftime("%Y-%m") for i in range(len(days))})
    return dict(asset=asset, dib_config="fixed28k", generation="gen-synthetic", source_months=months,
                bars_path=bars_path, label_path=label_path, candidate_samples=len(masks),
                closed_break_ordinals=[] if gap is None else [gap])


class CoverageTests(unittest.TestCase):
    def test_full_archives_and_eight_bar_followup_select_longest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = tape(root, "A"), tape(root, "B", start="2024-04-11", end="2026-09-19", valid=False)
            report = select_boundary([b, a], "2026-09")
            self.assertEqual(report["source_end_exclusive_ms"], stamp("2026-10-01"))
            self.assertEqual(report["selected_months"], 12)
            self.assertEqual(report["selected_holdout_ms"], stamp("2025-10-01"))
            self.assertEqual([alt["holdout_ms"] for alt in report["alternatives"]],
                             list(map(stamp, ("2026-04-01", "2026-01-01", "2025-10-01"))))
            rows = report["alternatives"][-1]["streams"]
            self.assertEqual(rows[1]["last_full_horizon_decision_ms"], stamp("2026-09-11"))
            self.assertEqual(rows[1]["holdout"]["both_valid_on_evaluable"], 0)
            self.assertEqual(rows[0]["holdout"]["incomplete_right_edge_mask_counts"]["both_valid"], 8)
            self.assertEqual(rows[1]["holdout"]["incomplete_right_edge_mask_counts"]["short_unresolved"], 8)
            self.assertEqual(rows[1]["holdout"]["all_mask_counts"]["neither_valid"], rows[1]["holdout"]["candidates"])
            self.assertNotIn("all_mask_counts", rows[0]["development"])
            self.assertEqual(rows[0]["holdout"]["incomplete_eight_bars_at_tape_end"], 8)
            self.assertEqual(rows[0]["development"]["horizons_crossing_holdout"], 8)
            self.assertEqual(rows[0]["development"]["last_observed_eighth_close_ms"], stamp("2025-09-30"))
            self.assertEqual(report["alternatives"][-1]["summary"]["holdout"]["smallest_streams"], ["B/fixed28k"])

    def test_missing_month_and_short_history_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = tape(Path(tmp), "A")
            record["source_months"].remove("2025-12")
            report = select_boundary([record], "2026-09")
            self.assertEqual(report["selected_months"], 9)
            self.assertEqual(report["alternatives"][-1]["streams"][0]["missing_holdout_source_months"], ["2025-12"])
            with self.assertRaisesRegex(ValueError, "source horizon"):
                select_boundary([record], "2026-08")
            short = tape(Path(tmp), "B", start="2026-04-01")
            with self.assertRaisesRegex(ValueError, "no candidate holdout"):
                select_boundary([short], "2026-09")

    def test_history_and_future_breaks_count_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = tape(Path(tmp), "A", start="2024-01-01", end="2025-07-01", gap=251)
            cutoff = stamp("2025-01-01")
            row = coverage_rows([record], cutoff)[0]
            times = list(range(stamp("2024-01-01"), stamp("2025-07-02"), DAY_MS))
            for name in ("development", "holdout"):
                side = lambda i: (times[i] < cutoff) == (name == "development")
                expected = [i for i in range(95,len(times)-8) if side(i) and side(i+8)
                            and 251 not in range(i-95,i+9)]
                self.assertEqual(row[name]["structurally_evaluable"], len(expected))
                self.assertEqual(row[name]["first_evaluable_decision_ms"], times[min(expected)])
                self.assertEqual(row[name]["last_evaluable_decision_ms"], times[max(expected)])


if __name__ == "__main__":
    unittest.main()
