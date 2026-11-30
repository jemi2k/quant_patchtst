"""Development-only DIB joins and head-specific tensor alignment."""

import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from training.data import FoldData, load_development_closes


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        records = []
        for asset, delta in (("A", 0), ("B", 1)):
            path = self.base / (asset + ".parquet")
            closes = np.arange(110, dtype=np.float64) + 1 + delta
            times = np.arange(110, dtype=np.int64) + delta
            # Poison all holdout closes in a row group straddling the cutoff.
            closes[times >= 103] = -1
            pq.write_table(pa.table(dict(close_time=times, close=closes)), path, row_group_size=30)
            records.append(dict(asset=asset, dib_config="fixed5k", generation="g" + asset, bars_path=str(path),
                                dib_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                label_path=str(self.base / "must-never-be-read")))
        self.manifest = dict(configs=["fixed5k"], holdout_start_ms=103, sources=records)
        self.closes = load_development_closes(self.manifest, "fixed5k")
        rows = []
        for asset, index, lv, sv in (("B", 95, True, False), ("A", 97, False, True),
                                     ("A", 95, True, True), ("B", 96, True, True)):
            dt = int(asset == "B")
            row = dict(asset=asset, dib_config="fixed5k", generation="g" + asset, decision_bar_index=index,
                       decision_time=index+dt, input_first_bar_index=index-95, input_last_bar_index=index,
                       input_first_time=index-95+dt, input_last_time=index+dt, group=1, complete_window=True,
                       decision_ordinal=index*2)
            for head, mask in (("long", lv), ("short", sv)):
                row.update({head + "_label": int(index % 2) if mask else None, head + "_valid": mask,
                            head + "_start_time": index+dt, head + "_end_time": index+dt+1 if mask else None,
                            head + "_start_ordinal": index*2, head + "_end_ordinal": index*2+3 if mask else None})
            rows.append(row)
        self.rows = pa.Table.from_pylist(rows)

    def replace(self, field, values):
        return self.rows.set_column(self.rows.schema.get_field_index(field), field, pa.array(values))

    def test_union_and_single_head_exact_inputs(self):
        dual = FoldData(self.closes, self.rows, ("long", "short"), "cpu")
        self.assertEqual((len(dual), dual.union_size), (4, 4))
        x, y, mask, w = dual.batch([0, 2, 1])
        np.testing.assert_allclose(x[:, :, 0].numpy(),
                                   np.log(np.stack([np.arange(2, 98), np.arange(1, 97), np.arange(3, 99)])),
                                   rtol=1e-7)
        self.assertEqual(tuple(x.shape), (3, 96, 1))
        self.assertEqual(mask.tolist(), [[True, False], [True, True], [False, True]])
        np.testing.assert_equal(y.numpy(), [[1, np.nan], [1, 1], [np.nan, 1]])
        self.assertEqual(w[0, 1].item(), 0.)
        for task, keep in (("long", [0, 2, 3]), ("short", [1, 2, 3])):
            single = FoldData(self.closes, self.rows, (task,), "cpu")
            self.assertEqual(single.union_positions.tolist(), keep)
            self.assertEqual(single.union_size, 4)
            np.testing.assert_equal(single.x.numpy(), dual.x[keep].numpy())
            np.testing.assert_equal(single.weights.weights[:, 0], dual.weights.weights[keep, dual.tasks.index(task)])
        test = FoldData(self.closes, self.rows, ("short",), "cpu", training=False)
        self.assertIsNone(test.weights)
        self.assertEqual(test.table["asset"].to_pylist(), ["A", "A", "B"])
        with self.assertRaisesRegex(ValueError, "no training weights"):
            test.batch([0])
        self.assertEqual(self.closes["A"].close_times[-1], 102)
        self.assertEqual(self.closes["B"].close_times[-1], 102)

    def test_corrupt_keys_history_or_censoring_fail(self):
        for field, values in (("complete_window", [True, True, False, True]),
                              ("generation", ["bad"] * 4), ("input_first_time", [0] * 4),
                              ("decision_bar_index", [94, 97, 95, 96]), ("group", [0, 1, 1, 1]),
                              ("long_label", [1, 0, 1, 0]), ("short_end_time", [None, 103, 96, 98])):
            with self.subTest(field):
                with self.assertRaises(ValueError):
                    FoldData(self.closes, self.replace(field, values), ("long", "short"), "cpu")
        doubled = pa.concat_tables([self.rows, self.rows.slice(0, 1)])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            FoldData(self.closes, doubled, ("long",), "cpu")

    def test_bad_dib_checksum_rejected(self):
        self.manifest["sources"][0]["dib_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "DIB checksum"):
            load_development_closes(self.manifest, "fixed5k")


if __name__ == "__main__":
    unittest.main()
