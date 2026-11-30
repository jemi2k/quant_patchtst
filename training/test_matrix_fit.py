"""Exercise CPCV fit dispatch and immutable validation/receipt behavior without CUDA."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa

from data_engine.cpcv_split import SPLITS
from training import matrix_fit as mf
from training.predictions import verify_predictions, write_predictions
from training.qualify import _bytes
from training.test_predictions import ASSETS, LOGITS, TASKS, batch, members


def _column(table, name, values):
    return table.set_column(table.schema.get_field_index(name), name, pa.array(values))


class MatrixFitTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.pair = (2, 7)
        bit = 1 << SPLITS.index(self.pair)
        self.test = _column(_column(members(), "test_splits", [bit]*6), "group", [2, 2, 2, 7, 7, 7])
        self.train = _column(members(), "group", [1, 1, 1, 6, 6, 6]).append_column("train_splits", pa.array([bit]*6))
        self.fit = mf._identity("cfg", self.pair, "shared", "protocol")

    def test_scope_checks_exclude_other_splits_configs_and_unsupervised_rows(self):
        mf._check_memberships(self.train, self.test, "cfg", self.pair)
        for train, test, config in (
                (self.train, self.test, "another"),
                (_column(self.train, "group", [2]*6), self.test, "cfg"),
                (self.train, _column(self.test, "test_splits", [1]*6), "cfg"),
                (self.train, _column(self.test, "complete_window", [False]*6), "cfg"),
                (_column(self.train, "short_valid", [False]*6), self.test, "cfg")):
            with self.subTest(config=config):
                with self.assertRaisesRegex(ValueError, "membership differs"):
                    mf._check_memberships(train, test, config, self.pair)

    def test_each_head_retains_only_its_effective_masks_in_frozen_order(self):
        for condition, tasks in (("shared", TASKS), ("long", ("long",)), ("short", ("short",))):
            fit = mf._identity("cfg", self.pair, condition, "protocol")
            self.assertEqual(fit["split"], "G2-G7")
            expected = mf._task_rows(self.test, tasks)
            self.assertEqual(len(expected), 6 if condition == "shared" else 5)
            if condition == "long":
                self.assertEqual(expected["decision_time"].to_pylist(), [1, 1, 2, 1, 3])
            if condition == "short":
                self.assertEqual(expected["decision_time"].to_pylist(), [1, 2, 1, 3, 4])
            idx = list(range(6)) if condition == "shared" else [
                i for i, active in enumerate(self.test[condition + "_valid"].to_pylist()) if active]
            cols = [TASKS.index(task) for task in tasks]
            dest = self.dir / condition
            published = write_predictions(dest, expected, tasks, [batch(expected, LOGITS[idx][:, cols])],
                                          identity=fit, assets=ASSETS)
            self.assertEqual(verify_predictions(dest, expected, tasks, identity=fit, assets=ASSETS), published)

    def test_failed_final_validation_never_publishes_success(self):
        args = self.dir, "cfg", self.pair, "shared", {}, self.train, self.test, "protocol"
        with patch.object(mf, "_train_and_predict") as work, patch.object(mf, "_completion", side_effect=ValueError("bad OOS")):
            with self.assertRaisesRegex(ValueError, "bad OOS"):
                mf.execute_fit(*args)
        work.assert_called_once()
        self.assertTrue((self.dir / "fit.json").is_file())
        self.assertFalse((self.dir / "completion.json").exists())

    def test_existing_receipt_mismatch_is_read_only_and_fails_closed(self):
        path = self.dir / "completion.json"
        old = _bytes({"status": "PASS", "training_updates": 3})
        path.write_bytes(old)
        with patch.object(mf, "_completion", return_value={"status": "PASS", "training_updates": 4}), patch.object(
                mf, "_train_and_predict") as work:
            with self.assertRaisesRegex(ValueError, "receipt differs"):
                mf.execute_fit(self.dir, "cfg", self.pair, "shared", {}, self.train, self.test, "protocol")
        work.assert_not_called()
        self.assertEqual(path.read_bytes(), old)


if __name__ == "__main__":
    unittest.main()
