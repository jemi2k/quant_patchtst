"""CPCV support tests use invented histories and never read the historical holdout."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from data_engine.cpcv_support import count_cell, write_support


def cell(asset, role, l, s, *, group=1, pair="G1-G2", complete=None, lc=None, sc=None, purge=None, embargo=None):
    # -1 is a missing original label in this synthetic integration.
    l, s = np.asarray(l), np.asarray(s)
    if complete is None:
        complete = np.ones(len(l), dtype=bool)
    lc, sc, purge, embargo = [np.zeros(len(l), dtype=bool) if v is None else np.array(v, dtype=bool)
                             for v in (lc, sc, purge, embargo)]
    lv, sv = l >= 0, s >= 0
    eligible = complete & ((lv & ~lc) | (sv & ~sc))
    return count_cell(asset, "fixed5k", pair, group, role, complete=complete, long_label=l, short_label=s,
                      long_valid=lv, short_valid=sv, long_censored=lc, short_censored=sc,
                      purged=purge, embargoed=embargo, train=(role == "train") & eligible & ~(purge | embargo),
                      test=(role == "test") & eligible)


class SupportTests(unittest.TestCase):
    def test_purged_embargo_conservation_one_head_rows_and_censored_signs(self):
        c = cell("A", "train", [1, 0, -1, 1, -1, 0, 1], [0, -1, 1, -1, -1, -1, 0],
                 complete=[1, 1, 1, 1, 0, 1, 1], lc=[0, 0, 0, 1, 0, 0, 1],
                 purge=[1, 1, 0, 0, 0, 0, 0], embargo=[0, 1, 1, 0, 0, 0, 0])
        self.assertEqual(c["candidates"], 7)
        self.assertEqual(c["complete_windows"], 6)
        self.assertEqual(c["long_source_valid"], 5)
        self.assertEqual(c["long_holdout_censored"], 2)
        self.assertEqual(c["fully_censored_at_holdout"], 1)
        self.assertEqual(c["neither_source_valid"], 1)
        self.assertEqual(c["one_development_valid"], 4)
        self.assertEqual(c["eligible_train_before_filters"], 5)
        self.assertEqual(c["final_train"], 2)
        self.assertEqual(c["long_holdout_censored"], 2)
        self.assertEqual(c["label_purged"], 2)
        self.assertEqual(c["input_embargoed"], 2)
        self.assertEqual(c["both_purged_and_embargoed"], 1)
        self.assertEqual(c["embargo_only"], 1)
        self.assertEqual(c["excluded_by_either"], 3)
        self.assertEqual(c["development_long_positive"], 1)
        self.assertEqual(c["train_long_class_support"], "no_positives")
        self.assertEqual(c["train_short_class_support"], "no_positives")
        self.assertEqual(c["train_short_prevalence"], 0.)

    def test_holdout_support_never_exposes_outcomes(self):
        c = count_cell("A", "fixed5k", None, 0, "holdout", complete=[True, False], long_label=[1, 0])
        self.assertEqual(c["holdout_excluded"], 2)
        self.assertEqual(c["complete_windows"], 1)
        self.assertFalse(any("valid" in k or "positive" in k or "prevalence" in k for k in c))

    def test_audit_inconsistency_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "conservation"):
            count_cell("A", "fixed5k", 1, 1, "train", complete=[True], long_label=[1], short_label=[0],
                       long_valid=[True], short_valid=[True], long_censored=[False], short_censored=[False],
                       purged=[True], embargoed=[True], train=[True], test=[False])
        with self.assertRaisesRegex(ValueError, "nonbinary"):
            cell("A", "test", [2], [-1])

    def test_files_preserve_empty_single_class_and_pooled_prevalence(self):
        rows = [cell("A", "test", [1], [0]),
                cell("B", "test", [0, 0, 0, 0], [1, 0, -1, 1]),
                cell("C", "test", [], []),
                cell("A", "train", [-1], [1], group=3),
                count_cell("A", "fixed5k", None, 0, "holdout", complete=[True]*5),
                count_cell("B", "fixed5k", None, 0, "holdout", complete=[]),
                count_cell("C", "fixed5k", None, 0, "holdout", complete=[])]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            outputs = write_support(directory, rows, boundaries=np.arange(9)*10)
            snapshot = {name: (directory / name).read_bytes() for name in outputs.values()}
            write_support(directory, list(reversed(rows)), boundaries=np.arange(9)*10)
            self.assertEqual(snapshot, {name: (directory / name).read_bytes() for name in outputs.values()})
            with (directory/outputs["folds"]).open() as f:
                fold, = csv.DictReader(f)
            with (directory/outputs["cells"]).open() as f:
                data = list(csv.DictReader(f))
            with (directory/outputs["configurations"]).open() as f:
                config, = csv.DictReader(f)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                write_support(directory, rows+rows[:1])
        self.assertEqual(fold["holdout_excluded"], "5")
        self.assertEqual(fold["candidates"], "6")
        self.assertEqual(fold["test_long_prevalence"], "0.2")
        self.assertEqual(fold["test_long_single_class_cells"], "2")
        self.assertEqual(config["train_long_folds_without_both_classes"], "1")
        self.assertEqual(fold["train_long_prevalence"], "")
        self.assertEqual(fold["train_short_class_support"], "no_negatives")
        empty, = [r for r in data if r["role"] == "test" and r["asset"] == "C"]
        self.assertEqual(empty["test_long_class_support"], "no_valid")
        self.assertEqual(empty["long_minority_support_rank"], "")
        self.assertTrue(all(r["long_minority_support_rank"] == "1" for r in data
                            if r["role"] == "test" and r["asset"] != "C"))


if __name__ == "__main__":
    unittest.main()
