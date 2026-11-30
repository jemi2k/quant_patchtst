"""Synthetic CPCV sample joins and sealed 96-close model batches."""

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data_engine.cpcv_samples import LABEL_ROOT, load_stream, pooled_batch, verify_sources
from data_engine.label_output import label_schema
from data_engine.label_source import _sha256
from data_engine.labels import APPROVED_CONFIG, TASKS


def fixture(root, asset="A", start=1600000000000, bars_count=201, gap=None, without_spec=False):
    cfg, gen = "fixed5k", "gen-synthetic"
    path = Path(root) / asset
    path.mkdir()
    times = (start + np.arange(bars_count, dtype=np.int64) * 100).tolist()
    # Three trades per completed DIB. One task may resolve before an uncertain future.
    close = list(range(1, bars_count + 1))
    bars_path, label_path = path / "bars.parquet", path / "labels.parquet"
    pq.write_table(pa.table(dict(open_time=np.subtract(times, 2), close_time=times,
                                 close=np.asarray(close, dtype=float), num_trades=[3] * bars_count)), bars_path)
    spec = dict(version=2, dib_config=cfg, asset=asset, generation=gen,
                parameters=asdict(APPROVED_CONFIG), max_trade_gap_ms=None, known_gaps=[],
                manifest_sha256="manifest", barriers="log_target_2_stop_1", tape="completed_DIBs_only",
                expiry="valid_zero", time_unit="UTC epoch milliseconds")
    schema = label_schema()
    if not without_spec:
        schema = schema.with_metadata({b"label_spec": json.dumps(spec).encode()})
    rows = []
    for i in range(95, bars_count):
        clean = gap is None or not (i - 95 <= gap <= i)
        observed = clean and i + 1 < bars_count
        row = dict(asset=asset, dib_config=cfg, generation=gen, decision_bar_index=i,
                   decision_time=times[i], decision_ordinal=3*i + 2,
                   history_start_bar_index=i - 95 if clean else None,
                   history_start_time=times[i - 95] if clean else None,
                   entry_time=times[i + 1] - 2 if observed else None,
                   entry_ordinal=3*(i + 1) if observed else None)
        for j, task in enumerate(TASKS):
            valid = observed and (j == 0 or i != 95)
            row.update({task + "_valid": valid, task + "_label": 1-j if valid else None,
                        task + "_start_time": times[i], task + "_start_ordinal": 3*i + 2,
                        task + "_end_time": times[i + 1] if valid else None,
                        task + "_end_ordinal": 3*(i+1) + 1+j if valid else None,
                        task + "_end_bar_index": i + 1 if valid else None,
                        task + "_reason": ("target", "stop")[j] if valid else
                        "insufficient_history" if not clean else "incomplete_future"})
        rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), label_path)
    return dict(asset=asset, dib_config=cfg, generation=gen, bars=bars_count, closed_trades=bars_count*3,
                candidate_samples=bars_count-95, closed_break_ordinals=[] if gap is None else [3*gap],
                manifest_sha256="manifest", bars_path=str(bars_path), label_path=str(label_path),
                dib_sha256=_sha256(bars_path), label_sha256=_sha256(label_path))


class SampleTests(unittest.TestCase):
    def test_exact_windows_and_separate_censored_mask(self):
        with tempfile.TemporaryDirectory() as directory:
            record = fixture(directory)
            stream = load_stream(record)
            batch = stream.batch([95, 96], np.array([[True, False], [False, True]]))
            self.assertEqual(tuple(batch["x"].shape), (2, 96, 1))
            np.testing.assert_allclose(batch["x"][0,:,0], np.log(np.arange(1, 97)), rtol=1e-7)
            np.testing.assert_allclose(batch["x"][1,:,0], np.log(np.arange(2, 98)), rtol=1e-7)
            np.testing.assert_array_equal(batch["valid_mask"], [[True, False], [False, True]])
            np.testing.assert_equal(batch["y"].numpy(), [[1., np.nan], [np.nan, 0.]])
            self.assertEqual(batch["metadata"]["input_first_bar_index"].to_pylist(), [0, 1])
            self.assertNotIn("long_label", batch["metadata"].column_names)
            self.assertNotIn("entry_time", batch["metadata"].column_names)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                stream.batch([95], np.array([[True, True]]))
            with self.assertRaisesRegex(ValueError, "unsupervised"):
                stream.batch([96], np.array([[False, False]]))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                stream.batch([94], np.array([[True, True]]))
            self.assertEqual(record["dib_sha256"], _sha256(Path(record["bars_path"])))
            self.assertEqual(record["label_sha256"], _sha256(Path(record["label_path"])))

    def test_gap_window_and_recovery(self):
        with tempfile.TemporaryDirectory() as directory:
            record = fixture(directory, gap=100)
            stream = load_stream(record)
            usable = stream.index["complete_window"].to_pylist()
            self.assertTrue(usable[99-95])
            self.assertFalse(usable[100-95])
            self.assertFalse(usable[195-95])
            self.assertTrue(usable[196-95])
            with self.assertRaisesRegex(ValueError, "crosses a source break"):
                stream.batch([195], np.array([[True, False]]))
            with self.assertRaisesRegex(ValueError, "gap inventory"):
                load_stream(dict(record, closed_break_ordinals=[]))

    def test_async_pooled_order_and_model_specific_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            streams = {a: load_stream(fixture(directory, a, start=t, bars_count=n))
                       for a, t, n in (("A", 10000000, 201), ("B", 11000000, 105))}
            selection = pa.concat_tables([streams["B"].index.slice(1,1), streams["A"].index.slice(5,1),
                                          streams["B"].index.slice(2,1)])
            b = pooled_batch(streams, selection, tasks=("short",))
            self.assertEqual(b["metadata"]["asset"].to_pylist(), ["B", "A", "B"])
            self.assertEqual(b["metadata"]["decision_bar_index"].to_pylist(), [96, 100, 97])
            self.assertEqual(tuple(b["y"].shape), (3, 1))
            self.assertTrue(np.all(b["y"].numpy() == 0))
            with self.assertRaisesRegex(ValueError, "one DIB configuration"):
                pooled_batch(streams, selection.set_column(selection.schema.get_field_index("dib_config"),
                                                           "dib_config", pa.array(["fixed5k","fixed10k","fixed5k"])))

    def test_schema_and_hash_enforced(self):
        with tempfile.TemporaryDirectory() as directory:
            record = fixture(directory, without_spec=True)
            with self.assertRaisesRegex(ValueError, "label_spec"):
                load_stream(record)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_stream(dict(record, label_sha256="unexpected"))

    @unittest.skipUnless((LABEL_ROOT / "freeze.json").is_file(), "requires locally published historical matrix")
    def test_all_published_indices_reconcile_without_modifying_sources(self):
        records, digests = verify_sources()
        self.assertEqual(len(records), 35)
        counts = dict(candidates=0, clean=0, either=0)
        for rec in records:
            stream = load_stream(rec)
            index = stream.index
            counts["candidates"] += len(index)
            counts["clean"] += int(index["complete_window"].to_numpy().sum())
            counts["either"] += int(np.logical_or(index["long_valid"].to_numpy(), index["short_valid"].to_numpy()).sum())
            self.assertEqual(index["decision_bar_index"][0].as_py(), 95)
            self.assertEqual(_sha256(Path(rec["label_path"])), rec["label_sha256"])
            self.assertEqual(_sha256(Path(rec["bars_path"])), rec["dib_sha256"])
        self.assertEqual(counts, dict(candidates=957512, clean=948443, either=948287))
        self.assertEqual(digests, verify_sources()[1])


if __name__ == "__main__":
    unittest.main()
