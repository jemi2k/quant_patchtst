"""Inference-only synthetic checks for the independent qualification replay."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from training.data import DevelopmentCloses
from training.engine import epoch_order
from training.predictions import write_predictions
from training.replay import _check_members, _logit_replay, _verify_epochs, compare_metrics
from training.test_predictions import ASSETS, ID, LOGITS, TASKS, batch, members


class ReplayTests(unittest.TestCase):
    def test_independent_metrics_ties_extremes_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/"oos"
            expected = members()
            logits = LOGITS.copy()
            logits[3:5, 0] = 32.
            write_predictions(dest, expected, TASKS, [batch(expected, logits)], identity=ID,assets=ASSETS)
            saved = pq.read_table(dest/"predictions.parquet")
            metrics = json.loads((dest/"metrics.json").read_text())
            self.assertEqual(compare_metrics(saved,metrics,TASKS,ASSETS), {"long":5,"short":5})
            _check_members(expected,saved,TASKS,ID)
            j = expected.schema.get_field_index("generation")
            with self.assertRaisesRegex(ValueError,"source keys"):
                _check_members(expected.set_column(j,"generation",pa.array(["bad"]*6)),saved,TASKS,ID)
            for loc, field in (("macro","average_precision"),("macro_denominators","average_precision"),
                               ("pooled","log_loss")):
                corrupt = copy.deepcopy(metrics)
                corrupt["tasks"]["long"][loc][field] = -2
                with self.assertRaises(ValueError):
                    compare_metrics(saved,corrupt,TASKS,ASSETS)

    def test_rebuild_windows_and_fp32_logits_detect_one_bit_change(self):
        closes = {a: DevelopmentCloses(a, "cfg", "g"+a, 1011, np.arange(910,1011),
                               (np.arange(101,dtype=np.float32)+j)/22.3)
                  for j,a in enumerate(("A","B"))}
        expected = pa.table(dict(asset=["A","B","B","A","B"], generation=["gA","gB","gB","gA","gB"],
                                 decision_bar_index=[95,97,100,98,96], decision_time=[1005,1007,1010,1008,1006]))
        class Model(torch.nn.Module):
            tasks=("long","short")
            def forward(self, x):
                return torch.stack((x[:,0,0], x[:,-1,0]),dim=1)
        y = np.asarray([[closes[a].log_closes[i-95],closes[a].log_closes[i]] for a,i in zip(
            expected["asset"].to_pylist(),expected["decision_bar_index"].to_pylist())],dtype=np.float32)
        table=pa.table(dict(long_logit=y[:,0],short_logit=y[:,1]))
        result=_logit_replay(Model(),expected,table,closes,2,"cpu")
        self.assertEqual(result,hashlib.sha256(y.tobytes()).hexdigest())
        y[-1,1] = np.nextafter(y[-1,1], np.float32(np.inf))
        mutated=pa.table(dict(long_logit=y[:,0],short_logit=y[:,1]))
        with self.assertRaisesRegex(ValueError,"replayed logits differ"):
            _logit_replay(Model(),expected,mutated,closes,2,"cpu")

    def test_reconstruct_eligible_shuffle_and_update_counts(self):
        train=members()
        fit=dict(dib_config="cfg",split="G1-G2")
        options=dict(seed=2026,epochs=3,batch_size=2)
        inverse=np.array([0,1,2,3,4,-1],dtype=np.int64)
        rows=[]
        for e in (1,2,3):
            shuffled=epoch_order(inverse,2026,"cfg","G1-G2",e)
            rows.append(dict(order_sha256=hashlib.sha256(shuffled.tobytes()).hexdigest(),
                             sample_visits=5,optimizer_updates=3,cumulative_updates=e*3,epoch=e))
        checkpoint=dict(epochs=rows, epoch=3, scheduler={"completed":9})
        self.assertEqual(_verify_epochs(checkpoint,rows,train,("long",),fit,options), (15,9))
        rows[-1]["order_sha256"]=rows[0]["order_sha256"]
        with self.assertRaisesRegex(ValueError,"sample order"):
            _verify_epochs(checkpoint,rows,train,("long",),fit,options)


if __name__ == "__main__":
    unittest.main()
