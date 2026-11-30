"""Synthetic OOS validation, publication and noninterpolated AP tests."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from training.predictions import KEY, verify_paired_predictions, verify_predictions, write_predictions


def members():
    return pa.table({
        "asset": ["A", "A", "A", "B", "B", "A"], "dib_config": ["cfg"] * 6,
        "generation": ["genA"] * 3 + ["genB", "genB", "genA"],
        "decision_bar_index": [95, 96, 97, 95, 96, 98], "decision_time": [1, 1, 2, 1, 3, 4],
        "group": [1, 1, 1, 1, 2, 2], "complete_window": [True] * 6, "test_splits": [1] * 6,
        "long_valid": [True] * 5 + [False], "long_label": [0, 1, 1, 0, 1, None],
        "short_valid": [True, False, True, True, True, True], "short_label": [0, None, 0, 1, 1, 0]})


TASKS = ("long", "short")
ASSETS = ("A", "B", "C")
ID = dict(dib_config="cfg", split="G1-G2", condition="shared", checkpoint_sha256="abc")
LOGITS = np.array([[3, 1.e3], [1, 10], [1, 5], [-2, -1.e3], [2, -1], [-3, 0]], dtype=np.float32)


def batch(rows, logits):
    return rows.select((*KEY, "decision_time")), logits


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dest = Path(self.tmp.name) / "oos"
        self.rows = members()

    def write(self, batches=None, expected=None):
        return write_predictions(self.dest, self.rows if expected is None else expected, TASKS,
                                 [batch(self.rows, LOGITS)] if batches is None else batches,
                                 identity=ID, assets=ASSETS)

    def test_masks_ties_macro_and_stable_extreme_logits(self):
        # Interleaved assets, colliding bar index/decision time, unordered batches.
        ix, jx = [5, 3], [2, 4, 0, 1]
        receipt = self.write([batch(self.rows.take(ix), LOGITS[ix]), batch(self.rows.take(jx), LOGITS[jx])])
        table = pq.ParquetFile(self.dest / "predictions.parquet").read()
        self.assertEqual(table["long_logit"].to_pylist(), list(LOGITS[:, 0]))
        self.assertEqual(table["long_label"].to_pylist(), self.rows["long_label"].to_pylist())
        metrics = json.loads((self.dest / "metrics.json").read_text())["tasks"]
        a_long = metrics["long"]["per_asset"]["A"]
        self.assertAlmostEqual(a_long["average_precision"], 2 / 3)
        self.assertAlmostEqual(metrics["long"]["macro"]["average_precision"], (1+2/3)/2)
        self.assertAlmostEqual(metrics["long"]["macro"]["prevalence"], (2/3 + 1/2)/2)
        self.assertEqual(metrics["short"]["per_asset"]["A"]["average_precision"], None)
        self.assertEqual(metrics["short"]["per_asset"]["B"]["average_precision"], 1.)
        self.assertEqual(metrics["short"]["macro_denominators"]["average_precision"], 1)
        self.assertEqual(metrics["short"]["macro_denominators"]["log_loss"], 2)
        self.assertEqual(metrics["short"]["per_asset"]["C"]["n"], 0)
        self.assertGreater(metrics["short"]["pooled"]["log_loss"], 300)
        self.assertEqual(receipt["valid_rows"], {"long": 5, "short": 5})
        self.assertEqual(self.write(batches=[]), receipt)

    def test_average_precision_toy_distinguishes_trapezoidal_area(self):
        from sklearn.metrics import average_precision_score, auc, precision_recall_curve
        self.write()
        metrics = json.loads((self.dest / "metrics.json").read_text())["tasks"]["long"]
        y, z = [0, 1, 1], [3., 1., 1.]
        precision, recall, _ = precision_recall_curve(y, z)
        self.assertAlmostEqual(metrics["per_asset"]["A"]["average_precision"], average_precision_score(y, z))
        self.assertNotAlmostEqual(metrics["per_asset"]["A"]["average_precision"], auc(recall, precision))

    def test_rejects_unknown_generation_missing_and_duplicate_keys(self):
        shifted = self.rows.set_column(self.rows.schema.get_field_index("generation"), "generation",
                                       pa.array(["wrong"] * 6))
        for groups in ([batch(shifted, LOGITS)], [batch(self.rows.slice(1), LOGITS[1:])],
                       [batch(self.rows, LOGITS), batch(self.rows.slice(0, 1), LOGITS[:1])]):
            with self.subTest():
                with self.assertRaises(ValueError):
                    self.write(groups)
                self.assertFalse(self.dest.exists())
        bad_time = self.rows.set_column(self.rows.schema.get_field_index("decision_time"), "decision_time",
                                        pa.array([0] * 6))
        with self.assertRaisesRegex(ValueError, "decision time"):
            self.write([batch(bad_time, LOGITS)])

    def test_sanity_of_membership_finite_logits_and_labels(self):
        for name, values in (("group", [0]*6), ("test_splits", [0]*6), ("long_valid", [True]*6)):
            with self.subTest(name):
                broken = self.rows.set_column(self.rows.schema.get_field_index(name), name, pa.array(values))
                with self.assertRaises(ValueError):
                    self.write(expected=broken)
        z = LOGITS.copy()
        z[-1, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.write([batch(self.rows, z)])
        self.assertFalse(self.dest.exists())

    def test_verification_rejects_changed_logits_and_metrics(self):
        self.write()
        path = self.dest / "metrics.json"
        metrics_text = path.read_text()
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "metrics"):
            verify_predictions(self.dest, self.rows, TASKS, identity=ID, assets=ASSETS)
        path.write_text(metrics_text)
        path = self.dest / "predictions.parquet"
        table = pq.read_table(path)
        table = table.set_column(table.schema.get_field_index("short_label"), "short_label",
                                 pa.array([0, None, 0, 0, 1, 0]))
        pq.write_table(table, path)
        with self.assertRaisesRegex(ValueError, "source rows"):
            verify_predictions(self.dest, self.rows, TASKS, identity=ID, assets=ASSETS)

    def test_paired_valid_cohort(self):
        self.write()
        other = Path(self.tmp.name) / "long-only"
        rows = self.rows.filter(pc.equal(self.rows["long_valid"], True)).take([1, 0, 4, 3, 2])
        ident = dict(ID, condition="independent_long")
        write_predictions(other, rows, ("long",), [batch(rows, LOGITS[:5, :1])], identity=ident, assets=ASSETS)
        self.assertEqual(verify_paired_predictions(self.dest, other, "long")["rows"], 5)
        third = Path(self.tmp.name) / "wrong-long-only"
        rows = rows.set_column(rows.schema.get_field_index("long_label"), "long_label", pa.array([0]*5))
        write_predictions(third, rows, ("long",), [batch(rows, LOGITS[:5, :1])], identity=ident, assets=ASSETS)
        with self.assertRaisesRegex(ValueError, "keys, labels or fold differ"):
            verify_paired_predictions(self.dest, third, "long")


if __name__ == "__main__":
    unittest.main()
