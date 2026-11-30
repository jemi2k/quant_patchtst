"""End-to-end CPCV publication and model access on two asynchronous synthetic tapes."""

import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data_engine.cpcv import build, path_membership, read_fold, verify_run
from data_engine.cpcv_samples import load_stream, pooled_batch
from data_engine.cpcv_split import PATHS, SPLITS
from data_engine.label_source import _sha256
from data_engine.test_cpcv_samples import fixture


def tree_checksums(root):
    return {p.relative_to(root).as_posix(): _sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}


def sample_keys(table):
    return list(zip(table["asset"].to_pylist(), table["decision_bar_index"].to_pylist()))


class RunnerTests(unittest.TestCase):
    start = 1577836800000
    holdout = start + 70000

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        base = Path(cls.temporary.name)
        cls.source = base / "source"
        cls.source.mkdir()
        cls.records = []
        for asset, offset, count in (("A", 0, 740), ("B", 3507, 702)):
            record = fixture(cls.source, asset, start=cls.start + offset, bars_count=count)
            record.update(history_start_ms=cls.start + offset - 2,
                          last_close_ms=cls.start + offset + (count-1)*100, audit_sha256="f"*64)
            cls.records.append(record)
        # The A decision two bars before the cutoff has a valid short stop in
        # development, but the long target resolves exactly on the cutoff.
        record = cls.records[0]
        label_path = Path(record["label_path"])
        table = pq.ParquetFile(label_path).read()
        rows = table.to_pylist()
        rows[698 - 95].update(long_end_bar_index=700, long_end_time=cls.holdout, long_end_ordinal=700 * 3 + 1)
        pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), label_path)
        record["label_sha256"] = _sha256(label_path)
        cls.provenance = {name: "0"*64 for name in
                          ("freeze.json", "input_manifest.json", "summary.json", "per_stream.csv", "gaps.json", "REPORT.md")}
        before = tree_checksums(cls.source)
        cls.root = base / "run"
        build(cls.root, cls.records, cls.provenance, cls.holdout)
        if before != tree_checksums(cls.source):
            raise AssertionError("CPCV publication changed an input")

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_path_keys_and_actual_group_support(self):
        dev = pq.ParquetFile(self.root / "development/fixed5k.parquet").read()
        hold = pq.ParquetFile(self.root / "holdout/fixed5k.parquet").read()
        self.assertTrue(all(t < self.holdout for t in dev["decision_time"].to_pylist()))
        self.assertTrue(all(t >= self.holdout for t in hold["decision_time"].to_pylist()))
        self.assertFalse({"entry_time", "long_label", "short_label", "long_valid", "short_valid", "long_reason",
                          "short_reason", "long_end_time", "short_end_time"} & set(hold.column_names))
        self.assertEqual(len(dev) + len(hold), sum(record["candidate_samples"] for record in self.records))
        self.assertTrue(any(t < self.holdout for t in hold["input_first_time"].to_pylist()))
        eligible = dev.filter(pc.or_(dev["long_valid"], dev["short_valid"]))
        # Assign the groups independently, from the first timestamp in either bar history.
        left = self.start - 2
        edges = [left + (self.holdout - left)*i//8 for i in range(9)]
        group_by_key = dict(zip(sample_keys(eligible),
                                np.searchsorted(edges, eligible["decision_time"].to_numpy(), side="right")))
        observed_test = {}
        for pair in SPLITS:
            test = read_fold(self.root, "fixed5k", pair, "test")
            observed_test[pair] = sample_keys(test)
            expected = {sample for sample, group in group_by_key.items() if group in pair}
            self.assertEqual(set(observed_test[pair]), expected)
            self.assertEqual(len(observed_test[pair]), len(expected))
            train = read_fold(self.root, "fixed5k", pair, "train")
            self.assertFalse(expected & set(sample_keys(train)))
        for path in PATHS:
            routed = [sample for pair in path for sample in observed_test[pair]]
            self.assertEqual(len(routed), len(group_by_key))
            self.assertEqual(set(routed), set(group_by_key))
        with (self.root / "support_folds.csv").open(newline="") as handle:
            support = list(csv.DictReader(handle))
        self.assertEqual(len(support), 28)
        self.assertEqual(sorted(int(row["final_test"]) for row in support),
                         sorted(map(len, observed_test.values())))

    def test_censored_head_and_multi_asset_batch(self):
        test = read_fold(self.root, "fixed5k", (7, 8), "test")
        target = test.filter(pc.and_(pc.equal(test["asset"], "A"), pc.equal(test["decision_bar_index"], 698)))
        self.assertEqual(len(target), 1)
        self.assertEqual(target["long_valid"].to_pylist(), [False])
        self.assertEqual(target["short_valid"].to_pylist(), [True])
        self.assertEqual(target["long_end_time"].to_pylist(), [None])
        self.assertEqual(target["long_label"].to_pylist(), [None])
        self.assertLess(target["short_end_time"][0].as_py(), self.holdout)
        only_long = read_fold(self.root, "fixed5k", (7, 8), "test", tasks=("long",))
        only_short = read_fold(self.root, "fixed5k", (7, 8), "test", tasks=("short",))
        self.assertNotIn(("A", 698), sample_keys(only_long))
        self.assertIn(("A", 698), sample_keys(only_short))
        selected = pa.concat_tables([target, test.filter(pc.equal(test["asset"], "B")).slice(0, 1)])
        batch = pooled_batch({r["asset"]: load_stream(r) for r in self.records}, selected)
        self.assertEqual(batch["metadata"]["asset"].to_pylist(), ["A", "B"])
        self.assertEqual(tuple(batch["x"].shape), (2, 96, 1))
        self.assertTrue(np.isnan(batch["y"][0, 0].item()))
        self.assertEqual(batch["valid_mask"][0].tolist(), [False, True])

    def test_path_route_is_chronological_and_head_specific(self):
        route = path_membership(self.root, "fixed5k", 1, tasks=("short",))
        times = route["decision_time"].to_pylist()
        self.assertEqual(times, sorted(times))
        self.assertIn(("A", 698), sample_keys(route))
        self.assertNotIn(("A", 698), sample_keys(path_membership(self.root, "fixed5k", 1, tasks=("long",))))
        for pair in PATHS[0]:
            expected = read_fold(self.root, "fixed5k", pair, "test", tasks=("short",))
            routed = route.filter(pc.equal(route["oos_split"], "G%d-G%d" % pair))
            self.assertEqual(set(sample_keys(routed)), set(sample_keys(expected)))

    def test_reproducibility_and_integrity(self):
        second = Path(self.temporary.name) / "second"
        build(second, self.records, self.provenance, self.holdout)
        self.assertEqual(tree_checksums(self.root), tree_checksums(second))
        with self.assertRaises(FileExistsError):
            build(second, self.records, self.provenance, self.holdout)
        verify_run(second)
        damaged = second / "development/fixed5k.parquet"
        with damaged.open("ab") as f:
            f.write(b"damaged fixture")
        with self.assertRaises(ValueError):
            verify_run(second)
        with self.assertRaises(ValueError):
            read_fold(second, "fixed5k", (1, 2), "test")

    def test_cli_requires_holdout(self):
        output = Path(self.temporary.name) / "must-not-publish"
        process = subprocess.run([sys.executable, "-B", "-m", "data_engine.cpcv", "--output", str(output)],
                                 capture_output=True, text=True, check=False)
        self.assertEqual(process.returncode, 2)
        self.assertIn("required: --holdout-start", process.stderr)
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
