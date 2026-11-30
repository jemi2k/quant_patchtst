"""Corrupt disposable published artifacts to exercise independent persisted validation."""

import csv
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from data_engine.cpcv import build
from data_engine.cpcv_validate import validate_run_files
from data_engine.test_cpcv_samples import fixture


class PersistedReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        start = 1600000000000
        boundary = start + 50_000
        cls.records = []
        for asset, offset, count in (("A", 0, 612), ("B", 177, 498),
                                     ("HoldoutOnly", 55_800, 135)):
            rec = fixture(base, asset, start=start+offset, bars_count=count)
            rec.update(history_start_ms=start+offset-2, last_close_ms=start+offset+(count-1)*100)
            cls.records.append(rec)
        cls.root = base/"cv"
        manifest = build(cls.root, cls.records, {}, boundary)
        cls.edges = [start-2 + (g*(boundary-(start-2)))//8 for g in range(9)]
        cls.cfg = manifest["sources"][0]["dib_config"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def replay(self):
        return validate_run_files(self.root, self.edges, [self.cfg], records=self.records)

    def change_parquet(self, which, mutate):
        path = self.root/which/(self.cfg+".parquet")
        data = path.read_bytes()
        self.addCleanup(path.write_bytes, data)
        table = pq.ParquetFile(path).read()
        pq.write_table(mutate(table), path)

    def test_exhaustive_replay_checks_holdout_only_asset(self):
        audit = self.replay()
        cell = audit["configs"][self.cfg]
        self.assertEqual(sum(r["candidate_samples"] for r in self.records), audit["catalog_rows"])
        self.assertEqual(cell["paths_verified"], 7)
        self.assertEqual(cell["splits_verified"], 28)
        self.assertEqual(audit["utc_edges_ms"], self.edges)
        self.assertEqual(cell["support_cells"], 3*(28*8+1))

    def test_corrupted_membership_bit_in_valid_uint32(self):
        def flip(table):
            name = "purged_splits"
            values = table[name].to_pylist()
            values[8] ^= 1
            return table.set_column(table.schema.get_field_index(name), name, pa.array(values, type=pa.uint32()))
        self.change_parquet("development", flip)
        with self.assertRaisesRegex(ValueError, "purged"):
            self.replay()

    def test_censored_reason_and_label_provenance(self):
        def reveal(table):
            name = "long_label"
            values = table[name].to_pylist()
            i = table["long_holdout_censored"].to_pylist().index(True)
            values[i] = 1
            return table.set_column(table.schema.get_field_index(name), name, pa.array(values, type=pa.int8()))
        self.change_parquet("development", reveal)
        with self.assertRaisesRegex(ValueError, "long_label"):
            self.replay()

    def test_future_dependent_cause_is_redacted_when_deadline_is_unavailable(self):
        def reveal(table):
            name = "short_reason"
            reasons = table[name].to_pylist()
            reasons[reasons.index("unresolved_at_cutoff")] = "incomplete_future"
            return table.set_column(table.schema.get_field_index(name), name, pa.array(reasons))
        self.change_parquet("development", reveal)
        with self.assertRaisesRegex(ValueError, "short_reason"):
            self.replay()

    def test_extra_holdout_or_development_fields_rejected(self):
        self.change_parquet("holdout", lambda t: t.append_column("short_label", pa.nulls(len(t), type=pa.int8())))
        with self.assertRaisesRegex(ValueError, "holdout catalog schema"):
            self.replay()

    def test_wrong_pooled_prevalence_fails_even_if_class_counts_are_intact(self):
        path = self.root/"support_folds.csv"
        original = path.read_bytes()
        self.addCleanup(path.write_bytes, original)
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        rows[-1]["test_long_prevalence"] = "0.34"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "support mismatch"):
            self.replay()


if __name__ == "__main__":
    unittest.main()
