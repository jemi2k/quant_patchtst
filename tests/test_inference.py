"""Client and regression tests. No training or holdout imports."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from safetensors.numpy import load_file

from quant_patchtst.inference import ModelCatalog, WindowMetadata

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT/"pretrained/final-v1"
FIX = ROOT/"qualification/inference-final-v1"


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.catalog = ModelCatalog.open(BUNDLE)
        cls.model = cls.catalog.load(dib_config="fixed5k", condition="shared")
        cls.x = np.linspace(2, 3, 96)

    def test_catalog(self):
        self.assertEqual(len(set(self.catalog.list_models())), 15)
        with self.assertRaises(TypeError):
            self.catalog.load(dib_config="fixed5k")
        for cfg,cond in [("dynamic28k","shared"),("fixed28k","best")]:
            with self.assertRaises(ValueError):
                self.catalog.load(dib_config=cfg,condition=cond)
        info = self.model.metadata
        info["architecture"]["seq_len"] = 8
        self.assertEqual(self.model.metadata["architecture"]["seq_len"], 96)

    def test_source_checkpoints_unchanged(self):
        seal = ROOT/"runs/final-v1/checkpoints.json"
        if not seal.exists():
            self.skipTest("original research run not supplied")
        digest = hashlib.sha256(seal.read_bytes()).hexdigest()
        for fit in json.loads(seal.read_bytes())["fits"]:
            info = self.catalog.describe(dib_config=fit["dib_config"],condition=fit["condition"])
            self.assertEqual(digest,info["checkpoint_manifest_sha256"])
            self.assertEqual(info["source_checkpoint_sha256"],fit["checkpoint_sha256"])
            self.assertEqual(hashlib.sha256((seal.parent/fit["checkpoint_path"]).read_bytes()).hexdigest(),
                             fit["checkpoint_sha256"])

    def test_cpu_golden_for_all_exports(self):
        receipt = json.loads((FIX/"receipt.json").read_bytes())
        self.assertEqual(hashlib.sha256((BUNDLE/"manifest.json").read_bytes()).hexdigest(),receipt["manifest_sha256"])
        for name, digest in receipt["fixtures"].items():
            self.assertEqual(hashlib.sha256((FIX/name).read_bytes()).hexdigest(),digest)
        fixtures = load_file(str(FIX/"development.safetensors"))
        for cfg,cond in self.catalog.list_models():
            with self.subTest(cfg=cfg,cond=cond):
                p = self.catalog.load(dib_config=cfg,condition=cond)
                key = cfg+"-"+cond
                ref = fixtures[key+"/logits"]
                result = p.predict(log_closes=fixtures[key+"/input"])
                tasks = ("long","short") if cond=="shared" else (cond,)
                self.assertEqual(result.tasks,tasks)
                self.assertEqual(tuple(result.scores),tasks)
                z = np.column_stack([result.logits[t] for t in tasks])
                s = np.column_stack([result.scores[t] for t in tasks])
                self.assertEqual(z.dtype,np.dtype("float32"))
                self.assertEqual(s.dtype,np.dtype("float64"))
                np.testing.assert_allclose(z,ref,atol=2e-4,rtol=2e-5)
                np.testing.assert_allclose(s,1/(1+np.exp(-ref.astype(np.float64))),atol=5.1e-5,rtol=2e-5)

    def test_preprocessing_shapes_order(self):
        raw = np.stack([np.exp(self.x),np.exp(self.x[::-1]),np.ones(96)])
        logs = np.log(raw).astype(np.float32)
        a = self.model.predict_from_closes(closes=raw)
        b = self.model.predict(log_closes=logs[:,:,None])
        for t in a.tasks:
            np.testing.assert_array_equal(a.logits[t],b.logits[t])
            for i in range(3):
                np.testing.assert_allclose(a.logits[t][i:i+1],self.model.predict(log_closes=logs[i]).logits[t],
                                           atol=2e-4,rtol=2e-5)
        # Log prices can be zero or negative.
        self.model.predict(log_closes=-self.x)

    def test_bad_inputs(self):
        for x in [np.zeros(95),np.zeros(97),np.zeros((96,1)),np.zeros((0,96)),np.zeros((2,96,2)),
                  np.ma.array(self.x, mask=[True]+[False]*95),np.zeros(96,dtype=bool),np.zeros(96,dtype=complex),["1"]*96,np.full(96,1e300),
                  np.full(96,np.nan),np.full(96,np.inf)]:
            with self.assertRaises(ValueError):
                self.model.predict(log_closes=x)
        for v in [-1.,0.,np.nan,np.inf]:
            with self.assertRaises(ValueError):
                self.model.predict_from_closes(closes=np.full(96,v))

    def test_metadata(self):
        base=dict(asset="ETHUSDT",dib_config="fixed5k",bar_indices=range(96),close_times=[5]*96,
                  generation="external-1",gap_flags=[False]*96,completed=[True]*96)
        rows=[WindowMetadata(**base),dict(base,asset="SOLUSDT")]
        p=self.model.predict(log_closes=[self.x,self.x],metadata=rows)
        self.assertEqual([r.asset for r in p.metadata],["ETHUSDT","SOLUSDT"])
        self.assertEqual((p.metadata[0].decision_bar_index,p.metadata[0].decision_time),(95,5))
        for override in [dict(dib_config="fixed28k"),dict(decision_bar_index=96),dict(close_times=range(96,0,-1)),
                         dict(asset=["ETHUSDT","SOLUSDT"]),dict(bar_indices=[0,*range(2,97)]),
                         dict(gap_flags=[True]+[False]*95),dict(completed=[True]*95+[False]),
                         dict(decision_time=6),dict(decision_bar_index=20),dict(bar_indices=[True]*96)]:
            with self.assertRaises(ValueError):
                self.model.predict(log_closes=self.x,metadata=dict(base,**override))
        with self.assertRaises(ValueError):
            self.model.predict(log_closes=self.x,metadata=rows)

    def test_concurrency(self):
        inputs = [self.x*(1+i/123)+np.sin(self.x*i) for i in range(6)]
        def forward(x):
            return self.model.predict(log_closes=x).logits["long"]
        baseline=list(map(forward,inputs))
        with ThreadPoolExecutor(max_workers=3) as pool:
            for ref,out in zip(baseline,pool.map(forward,inputs)):
                np.testing.assert_array_equal(ref,out)

    def test_unavailable_device(self):
        with patch("torch.cuda.is_available",return_value=False), self.assertRaisesRegex(RuntimeError,"unavailable"):
            self.catalog.load(dib_config="fixed5k",condition="shared",device="cuda")

    def test_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"manifest.json").write_bytes((BUNDLE/"manifest.json").read_bytes())
            cat=ModelCatalog.open(root)
            with self.assertRaises(FileNotFoundError):
                cat.load(dib_config="fixed5k",condition="shared")
            weights=root/self.model.metadata["file"]
            weights.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError,"checksum"):
                cat.load(dib_config="fixed5k",condition="shared")
            (root/"manifest.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError,"manifest"):
                ModelCatalog.open(root)


if __name__ == "__main__":
    unittest.main()
