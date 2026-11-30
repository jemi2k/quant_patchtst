"""Fold-local uniqueness, normalization and complete-epoch attribution checks."""

import unittest

import numpy as np
import pyarrow as pa

from training.weighting import EpochWeightAudit, fold_weights, interval_uniqueness


def _fold():
    # A is a three-event stream. B's identical ordinals are unrelated.
    starts = [10, 12, 20, 10, 15]
    le = [12, 15, None, 10, 18]
    se = [None, 13, 22, 12, None]
    return pa.table(dict(asset=["A","A","A","B","B"], dib_config=["c"]*5, generation=["gA"]*3+["gB"]*2,
                         decision_bar_index=[96,97,98,95,96], decision_ordinal=starts,
                         long_start_ordinal=starts, short_start_ordinal=starts,
                         long_end_ordinal=le, short_end_ordinal=se,
                         long_valid=[v is not None for v in le], short_valid=[v is not None for v in se]))


def _coefficients(w):
    w = np.asarray(w)
    return np.divide(w, w.sum(axis=0), out=np.zeros_like(w), where=w.sum(axis=0) > 0)


class UniquenessTests(unittest.TestCase):
    def test_sweep_matches_direct_count_including_shared_endpoints(self):
        rng = np.random.default_rng(2026)
        for _ in range(20):
            starts = rng.integers(90, 121, size=15)
            ends = starts + rng.integers(0, 10, size=15)
            concurrent = np.sum([(starts <= i) & (i <= ends) for i in range(140)], axis=1)
            expected = [(1 / concurrent[a:b+1]).mean() for a,b in zip(starts,ends)]
            np.testing.assert_allclose(interval_uniqueness(starts, ends), expected, rtol=1e-12)
        big = 2**44
        np.testing.assert_array_equal(interval_uniqueness([big-1,big], [big,big]), [.75,.5])

    def test_reject_invalid_interval_types_and_overflow(self):
        for starts, ends in [([2],[1]), ([-1], [3]), ([3.0],[4.1]),
                             ([3], [np.iinfo(np.int64).max]), (np.array([[1,2]]), [3,4])]:
            with self.assertRaises(ValueError):
                interval_uniqueness(starts,ends)

    def test_compute_within_asset_head_and_retained_rows_only(self):
        table = _fold()
        combined = fold_weights(table, ("long","short"))
        np.testing.assert_allclose(combined.uniqueness,
                                   [[5/6,0], [7/8,1], [0,1], [1,1], [1,0]])
        for a in range(2):
            np.testing.assert_allclose(combined.weights[combined.asset_codes==a].sum(axis=0), 1.)
        for j, task in enumerate(combined.tasks):
            valid = table[task+"_valid"].to_numpy()
            single = fold_weights(table.filter(pa.array(valid)), (task,))
            np.testing.assert_array_equal(single.weights[:,0], combined.weights[valid,j])
        # An excluded interval at row 1 must never contribute concurrency.
        sub = fold_weights(table.take(pa.array([0,3,4])), ("long",))
        np.testing.assert_array_equal(sub.uniqueness[:,0], [1.,1.,1.])

    def test_reject_invalid_stream_or_mask(self):
        t = _fold()
        for column, new in [("short_valid", pa.array([True]*5)), ("dib_config", pa.array(["x"]*2+["y"]*3)),
                            ("short_start_ordinal", pa.array([11,12,20,10,15]))]:
            with self.assertRaises(ValueError):
                fold_weights(t.set_column(t.schema.get_field_index(column), column, new), ("long","short"))
        with self.assertRaisesRegex(ValueError, "repeated decisions"):
            fold_weights(t.take(pa.array([0,0,1])), ("long","short"))

    def test_actual_weighted_loss_and_ess_across_unbalanced_minibatches(self):
        w = fold_weights(_fold(), ("long","short"))
        audit = EpochWeightAudit(w)
        c = np.zeros_like(w.weights)
        loss = np.zeros_like(w.weights)
        per_row_bce = np.array([[1,0],[2,1],[0,3],[7,6],[11,0]])
        for ids in ([0,1,2], [3], [4]):
            c[ids] = _coefficients(w.weights[ids])
            loss[ids] = per_row_bce[ids] * c[ids]
            audit.add(ids, c[ids], loss[ids])
        result = audit.finish()
        self.assertEqual(result["sample_visits"], 5)
        self.assertEqual(result["batches"], 3)
        for j, task in enumerate(w.tasks):
            t = result["tasks"][task]
            for a, asset in enumerate(w.assets):
                ids = w.asset_codes==a
                x, y = c[ids,j], loss[ids,j]
                data = t["assets"][asset]
                self.assertAlmostEqual(data["planned_weight_share"], .5)
                self.assertAlmostEqual(data["realized_weight_share"], x.sum()/c[:,j].sum(), places=6)
                self.assertAlmostEqual(data["realized_bce_share"], y.sum()/loss[:,j].sum(), places=6)
                self.assertAlmostEqual(data["realized_ess"], x.sum()**2/(x*x).sum(), places=6)
            self.assertAlmostEqual(t["mean_step_bce"], loss[:,j].sum()/t["active_updates"], places=6)
        self.assertAlmostEqual(result["tasks"]["long"]["assets"]["A"]["realized_weight_share"], 1/3)
        self.assertEqual(result["tasks"]["short"]["active_updates"], 2)

    def test_missing_duplicate_and_wrong_contribution_are_detected(self):
        w = fold_weights(_fold(), ("long","short"))
        audit = EpochWeightAudit(w)
        with self.assertRaisesRegex(ValueError, "missing"):
            audit.finish()
        ids = [0,2]
        coeff = _coefficients(w.weights[ids])
        with self.assertRaisesRegex(ValueError, "unmasked"):
            audit.add(ids, coeff, np.ones_like(coeff))
        with self.assertRaisesRegex(ValueError, "differ"):
            audit.add(ids, .5 * coeff, coeff)
        audit.add(ids, coeff, coeff)
        with self.assertRaisesRegex(ValueError, "repeated"):
            audit.add(ids, coeff, coeff)


if __name__ == "__main__":
    unittest.main()
