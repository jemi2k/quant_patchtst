"""Synthetic tests for exact batch attribution and deterministic observation."""
import hashlib
import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pyarrow as pa

from data_engine.dib_configs import CONFIGS
from training import engine
from training.matrix_audit import (_audit_epoch, _condition_rows, consolidate_matrix,
                                   observe_final_batches)
from training.test_weighting import _coefficients, _fold
from training.weighting import EpochWeightAudit, fold_weights


def simulate(fold, batches, capture_dir=None):
    audit = engine.EpochWeightAudit(fold)
    for batch in batches:
        coeff = _coefficients(fold.weights[batch].copy())
        bce = coeff * np.arange(1, len(batch)+1, dtype=float)[:, None]
        audit.add(batch, coeff, bce)
    return audit.finish()


class MatrixAuditTests(unittest.TestCase):
    def setUp(self):
        self.table = _fold().append_column("decision_time",pa.array([1,2,3,1,2]))
        self.fold = fold_weights(self.table, ("long","short"))
        self.order = np.array([0,1,2,3,4], dtype=np.int64)
        self.digest = hashlib.sha256(self.order.tobytes()).hexdigest()
        self.batches = [self.order[:4], self.order[4:]]

    def test_observer_does_not_change_result_repeated_retry_is_identical(self):
        original = simulate(self.fold,self.batches)
        with TemporaryDirectory() as d:
            with observe_final_batches(d):
                self.assertEqual(simulate(self.fold,self.batches),original)
                self.assertEqual(simulate(self.fold,self.batches),original)
            self.assertIs(engine.EpochWeightAudit, EpochWeightAudit)
            p = Path(d)/"final-batches"/(self.digest+".json")
            capture = json.loads(p.read_bytes())
            self.assertEqual(capture["indices"], [4])
            self.assertEqual(capture["coefficients"], [[1.,0.]])
            record = dict(asset_weight_audit=original, order_sha256=self.digest)
            rows, final = _audit_epoch(self.table,self.fold,self.order,record,4,capture,{})
            b = next(r for r in rows if r["asset"]=="B" and r["task"]=="long")
            self.assertEqual(b["final_weight_share"],1)
            self.assertEqual(b["final_bce_share"],1)
            self.assertGreater(b["final_coefficient_fraction_of_asset_epoch"],0.5)
            self.assertEqual(b["final_ess"],1)
            self.assertEqual(b["partial"],True)
            self.assertFalse(final[0]["short_valid"])
            self.assertEqual(final[0]["decision_bar_index"],96)
            self.assertEqual(final[0]["long_weighted_bce"],1)
            self.assertIsNone(next(r for r in rows if r["task"]=="short")["final_bce_share"])
            capture["indices"] = [3]
            with self.assertRaisesRegex(ValueError,"does not match replay"):
                _audit_epoch(self.table,self.fold,self.order,record,4,capture,{})

    def test_old_fit_unknown_loss_and_epoch_ess_corruption_detected(self):
        record=dict(asset_weight_audit=simulate(self.fold,self.batches),order_sha256=self.digest)
        rows, final=_audit_epoch(self.table,self.fold,self.order,record,4,None,{})
        self.assertTrue(all(r["final_weighted_bce"] is None and not r["final_bce_observed"] for r in rows))
        self.assertEqual(final[0]["long_coefficient"],1)
        self.assertIsNone(final[0]["long_weighted_bce"])
        record["asset_weight_audit"]["tasks"]["long"]["assets"]["B"]["realized_ess"] += 1
        with self.assertRaisesRegex(ValueError,"asset ESS"):
            _audit_epoch(self.table,self.fold,self.order,record,4,None,{})

    def test_full_final_batch_and_order_corruption(self):
        record = dict(order_sha256=self.digest, asset_weight_audit=simulate(self.fold,[self.order]))
        rows, final = _audit_epoch(self.table,self.fold,self.order,record,5,None,{})
        self.assertTrue(all(not r["partial"] for r in rows))
        self.assertEqual(len(final),5)
        with self.assertRaisesRegex(ValueError,"order does not match"):
            _audit_epoch(self.table,self.fold,self.order[::-1],record,5,None,{})

    def test_missing_independent_head_removed_before_shuffle(self):
        long, inverse = _condition_rows(self.table, ("long",))
        self.assertEqual(inverse.tolist(),[0,1,-1,2,3])
        self.assertEqual(len(long),4)

    def test_observer_cleanup_and_incomplete_matrix(self):
        with TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,"aborted"):
                with observe_final_batches(d):
                    raise ValueError("aborted")
            self.assertIs(engine.EpochWeightAudit,EpochWeightAudit)
            with self.assertRaisesRegex(ValueError,"missing 420"):
                consolidate_matrix([],d)

    def test_all_canonical_keys_consolidated_with_source_hashes(self):
        names = ("epochs.csv","asset_epochs.csv","final_rows.parquet")
        content = b"epoch\n1\n"
        digest = hashlib.sha256(content).hexdigest()
        totals = dict(optimizer_updates=12,sample_visits=24,wall_seconds=10,gpu_seconds=8,
                      epochs=12,pcgrad_dual_updates=0,pcgrad_conflicts=0,
                      final_bce_observed_epochs=12,peak_reserved_bytes=20,
                      peak_allocated_bytes=10,gradient_norm_max=2,gradient_norm_min=1)
        with TemporaryDirectory() as d:
            destination = Path(d)/"summary"
            audits = []
            for cfg, (i,j), cond in itertools.product(
                    CONFIGS, itertools.combinations(range(1,9), 2), ("long","short","shared")):
                p = Path(d)/cfg/f"G{i}-G{j}"/cond
                p.mkdir(parents=True)
                fit = dict(dib_config=cfg,split=f"G{i}-G{j}",condition=cond,protocol_sha256="frozen")
                for name in names:
                    (p/name).write_bytes(content)
                (p/"receipt.json").write_text(json.dumps(dict(fit=fit, totals=totals,
                                                               files={k:digest for k in names})))
                audits.append(p)
            result = consolidate_matrix(audits,destination)
            self.assertEqual(result["fits"],420)
            self.assertEqual(result,consolidate_matrix(reversed(audits),destination))
            (p/names[0]).write_text("changed")
            with self.assertRaisesRegex(ValueError,"checksum mismatch"):
                consolidate_matrix(audits,destination)


if __name__ == "__main__":
    unittest.main()
