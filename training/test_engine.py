"""Synthetic tests of optimizer, PCGrad logging, pairing and exact epoch restart."""

from dataclasses import replace
import json
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from configs import Config
from train_step import _pcgrad_sum, train_step
from training.engine import (Settings, UpdateSchedule, _optimizer, epoch_order, initialize_model, run_fit)
from training.weighting import FoldWeights


class SmallData:
    tasks = ("long", "short")

    def __init__(self):
        rng = np.random.default_rng(15)
        self.x = torch.tensor(rng.normal(size=(17, 96, 1)), dtype=torch.float32)
        y = rng.integers(0, 2, size=(17, 2)).astype(np.float32)
        self.mask = torch.ones(17, 2, dtype=torch.bool)
        self.mask[::3, 1] = False
        self.mask[1::4, 0] = False
        self.mask[~self.mask.any(dim=1), 0] = True
        y[~self.mask.numpy()] = np.nan
        self.y = torch.tensor(y)
        codes = np.arange(17) % 2
        raw = self.mask.numpy().astype(np.float64)
        w = raw.copy()
        for code in (0, 1):
            w[codes == code] /= w[codes == code].sum(axis=0)
        self.weights = FoldWeights(("A", "B"), self.tasks, codes, raw, w.astype(np.float32))
        self.union_positions = np.arange(17)
        self.union_size = 17

    def __len__(self):
        return len(self.x)

    def batch(self, idx):
        return self.x[idx], self.y[idx], self.mask[idx], torch.from_numpy(self.weights.weights[idx])


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cfg = Config(d_model=8, n_heads=2, d_ff=16, e_layers=1)
        cls.settings = replace(Settings(), epochs=3, batch_size=4, warmup_fraction=.2)

    def test_matched_parameters_and_independent_objects(self):
        dual, di = initialize_model("shared", "c1", "G1-G2", self.cfg)
        for c in ("long", "short"):
            single, si = initialize_model(c, "c1", "G1-G2", self.cfg)
            self.assertEqual(si["backbone_sha256"], di["backbone_sha256"])
            self.assertEqual(si["head_sha256"][c], di["head_sha256"][c])
            self.assertNotEqual(dual.heads[c].weight.data_ptr(), single.heads[c].weight.data_ptr())
        self.assertNotEqual(di["head_sha256"]["long"], di["head_sha256"]["short"])
        _, other = initialize_model("shared", "c2", "G1-G2", self.cfg)
        self.assertNotEqual(di["backbone_sha256"], other["backbone_sha256"])

    def test_decay_groups_warmup_cosine_and_paired_order(self):
        model, _ = initialize_model("shared", "c", "s", self.cfg)
        opt = _optimizer(model, Settings())
        ids = {id(t) for t in opt.param_groups[0]["params"]}
        self.assertTrue(all((t.ndim >= 2) == (id(t) in ids) for t in model.parameters()))
        schedule = UpdateSchedule(opt, 100, Settings())
        lrs = []
        for _ in range(100):
            lrs.append(schedule.next_lr())
            schedule.completed += 1
        self.assertAlmostEqual(lrs[0], .0003/5)
        self.assertEqual(lrs[4], .0003)
        self.assertEqual(lrs[-1], .00003)
        self.assertTrue(np.all(np.diff(lrs[4:]) < 0))
        both = np.arange(24)
        subset = np.array([i for i in both if i%4])
        inverse = np.full(24, -1)
        inverse[subset] = np.arange(len(subset))
        ref = epoch_order(both, 2026, "c", "s", 2)
        order = epoch_order(inverse, 2026, "c", "s", 2)
        np.testing.assert_array_equal(subset[order], ref[np.isin(ref, subset)])
        self.assertFalse(np.array_equal(ref, epoch_order(both, 2026, "c", "s", 1)))

    def test_projection_telemetry_and_nonfinite_fail_before_update(self):
        a = (torch.tensor([2., -3.]),)
        b = (torch.tensor([-1., 1.]),)
        telemetry = {}
        observed = _pcgrad_sum(a, b, telemetry)[0]
        dot, na, nb = telemetry["pcgrad_dots"].tolist()
        self.assertLess(dot, 0)
        expected = a[0] - dot / nb * b[0] + b[0] - dot / na * a[0]
        torch.testing.assert_close(observed, expected)
        model, _ = initialize_model("shared", "c", "s", self.cfg)
        opt = _optimizer(model, Settings())
        data = SmallData()
        x, y, valid, w = data.batch(np.arange(5))
        with patch.object(opt, "step", wraps=opt.step) as step:
            with self.assertRaises(FloatingPointError):
                train_step(model, opt, x * math.nan, y, w, valid_mask=valid, telemetry={})
            step.assert_not_called()

    def _check_resume(self, device):
        data = SmallData()
        kwargs = dict(identity="locked-fixture", device=device, architecture=self.cfg, settings=self.settings)
        def run(path, **extra):
            return run_fit(path, "shared", "fixed5k", "G1-G2", data, **kwargs, **extra)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            full, l1 = run(root / "full")
            rng_after = (random.random(), np.random.rand(), torch.rand(3, device=device).cpu())
            run(root / "restart", stop_after_epoch=1)
            random.seed(111)
            np.random.seed(515)
            torch.manual_seed(123)
            # Simulate power loss between atomic checkpoint and JSON publication.
            (root/"restart"/"epochs.json").write_text("[]")
            res, l2 = run(root / "restart")
            self.assertEqual(rng_after[:2], (random.random(), np.random.rand()))
            torch.testing.assert_close(rng_after[2], torch.rand(3, device=device).cpu(), atol=0, rtol=0)
            for name, value in full.state_dict().items():
                self.assertTrue(torch.equal(value, res.state_dict()[name]), name)
            for a, b in zip(l1, l2):
                for field in ("loss_by_task", "gradient_norm_mean", "order_sha256", "asset_weight_audit", "pcgrad"):
                    self.assertEqual(a[field], b[field])
                self.assertEqual(a["optimizer_updates"], 5)
                self.assertEqual(a["sample_visits"], len(data))
                self.assertGreater(a["pcgrad"]["dual_updates"], 0)
                for task, audit in a["asset_weight_audit"]["tasks"].items():
                    self.assertAlmostEqual(audit["mean_step_bce"], a["loss_by_task"][task]["mean"], places=6)
            self.assertEqual(l2[-1]["lr_last"], self.settings.end_lr)
            self.assertEqual(json.loads((root/"restart"/"epochs.json").read_text()), l2)
            with self.assertRaisesRegex(ValueError, "identity"):
                run_fit(root/"restart", "shared", "fixed5k", "G1-G2", data, **{**kwargs, "identity":"wrong"})

    def test_exact_epoch_boundary_restart(self):
        self._check_resume("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not visible to this test process")
    def test_cuda_exact_epoch_boundary_restart(self):
        self._check_resume("cuda")


if __name__ == "__main__":
    unittest.main()
