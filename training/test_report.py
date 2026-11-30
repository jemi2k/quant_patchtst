"""Exercise reporting gates with six small artificial completion directories."""

import csv
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa

from training.predictions import write_predictions
from training.report import CONFIGS, CONDITIONS, SPLIT, write_report
from training.test_predictions import members, batch
from training.weighting import EpochWeightAudit, fold_weights
from training.test_weighting import _fold, _coefficients


def _save(path, data):
    payload = (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


def _fixture(root):
    protocol = _save(root/"protocol.json", {"test":"synthetic"})
    for cfg in CONFIGS:
        for condition, tasks in CONDITIONS.items():
            d = root/cfg/SPLIT/condition
            d.mkdir(parents=True)
            fit = dict(dib_config=cfg, split=SPLIT, condition=condition, protocol_sha256=protocol, manifest_sha256="m")
            header = dict(fit, fit_hash=sha256((json.dumps(fit, sort_keys=True, indent=2)+"\n").encode()).hexdigest())
            _save(d/"fit.json",header)
            checkpoint = condition.encode()
            (d/"last.pt").write_bytes(checkpoint)
            identity = dict(header, checkpoint_sha256=sha256(checkpoint).hexdigest())
            init = dict(backbone_sha256=cfg, head_sha256={t:cfg+t for t in tasks})
            init_sha = _save(d/"initialization.json",init)
            train = _fold()
            if len(tasks)==1:
                train = train.filter(train[tasks[0]+"_valid"])
            w = fold_weights(train,tasks)
            coef = _coefficients(w.weights)
            audit = EpochWeightAudit(w)
            audit.add(np.arange(len(train)),coef,coef)
            epochs = []
            for epoch in range(1,13):
                epochs.append(dict(epoch=epoch,optimizer_updates=1,cumulative_updates=epoch,sample_visits=len(train),
                                   wall_seconds=2.,gpu_seconds=1.9,peak_allocated_bytes=100,peak_reserved_bytes=120,
                                   gradient_norm_min=1,gradient_norm_mean=1,gradient_norm_max=1,
                                   pcgrad=dict(conflicts=0,dual_updates=int(len(tasks)==2)),lr_last=3e-5,
                                   loss_by_task={t:dict(min=1.,mean=1.,max=1.,updates=1) for t in tasks},
                                   asset_weight_audit=audit.finish()))
            epochs_sha = _save(d/"epochs.json",epochs)
            rows = members()
            rows = rows.set_column(rows.schema.get_field_index("dib_config"),"dib_config", pa.array([cfg]*len(rows)))
            if len(tasks)==1:
                rows = rows.filter(rows[tasks[0]+"_valid"])
            pred = np.ones((len(rows),len(tasks)),dtype=np.float32)
            receipt = write_predictions(d/"oos",rows,tasks,[batch(rows,pred)],identity=identity,assets=["A","B","C"])
            _save(d/"completion.json",dict(identity,status="PASS",sample_visits=len(train)*12,training_updates=12,
                                           epochs_sha256=epochs_sha,initialization_sha256=init_sha,oos=receipt))
            if cfg=="fixed28k" and condition=="shared":
                _save(d/"recovery.json",dict(epoch=1,next_update=2,checkpoint_sha256="0"*64))


class ReportTests(unittest.TestCase):
    def test_report_reconciles_epoch_and_pair_evidence_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            _fixture(root)
            r=write_report(root)
            self.assertEqual(r["completed_fits"],6)
            self.assertEqual(len(r["paired_checks"]),4)
            self.assertEqual(write_report(root),r)
            with (root/"report/epochs.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),72)
            with (root/"report/asset_weights.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))),2*12*4*2)
            (root/"fixed28k"/SPLIT/"long"/"epochs.json").write_text("[]")
            with self.assertRaisesRegex(ValueError,"digest"):
                write_report(root)

    def test_incomplete_directory_cannot_publish_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            _save(root/"protocol.json",{})
            with self.assertRaises(FileNotFoundError):
                write_report(root)
            self.assertFalse((root/"report").exists())


if __name__ == "__main__":
    unittest.main()
