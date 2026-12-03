"""Custom-data contract and pipeline regression tests on synthetic tapes only."""

import copy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.numpy import load_file

from quant_patchtst.inference import ModelCatalog
from quant_patchtst.training import example, export, prepare, train, cross_validate
from quant_patchtst.training.common import digest, read, ref
from quant_patchtst.training.fit import boundary, cohorts, Indexed, load_dataset
from quant_patchtst.training.importer import normalize, validate_spec

CFG = "fixed5k"
CUTOFF = "2024-01-01T00:18:30Z"


class TapeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = dict(
            provider="demo",
            quote_currency="USD",
            granularity="trade",
            columns={
                k: k
                for k in (
                    "event_time_ms",
                    "aggressor",
                    "event_order",
                    "price",
                    "quantity",
                )
            },
            side_format="signed",
            instruments={"X": {"sequence": "contiguous", "files": ["p", "q"]}},
        )
        self.write("p", [1, 1], [4, 5])
        self.write("q", [2, 3], [6, 7])

    def write(self, file, t, ids, **extra):
        data = dict(
            event_time_ms=t,
            event_order=ids,
            price=[2.0, 4.0],
            quantity=[1.0, 2.0],
            aggressor=[1, -1],
        )
        pq.write_table(pa.table({**data, **extra}), self.root / file)

    def normalize(self):
        validate_spec(self.spec)
        return normalize(
            self.root, self.spec, "X", self.root / "canonical", batch_size=1
        )

    def test_gap_and_multiplier(self):
        part = self.spec["instruments"]["X"]
        part.update(known_gaps=[[3, 4]], base_multiplier=2)
        self.write("q", [2, 3], [7, 8])
        stats = self.normalize()
        t = pq.read_table(self.root / "canonical")
        self.assertEqual(t["break_before"].to_pylist(), [False, False, True, True])
        self.assertEqual(t["quantity"].to_pylist(), [2, 4, 2, 4])
        self.assertEqual(stats["breaks"], 2)

    def test_order_across_files_and_batches(self):
        for times, ids in [
            ([1, 2], [5, 7]),
            ([0, 2], [6, 7]),
            ([2, 3], [1, 2]),
            ([2, 2], [6, 6]),
        ]:
            with self.subTest(times=times, ids=ids), self.assertRaises(ValueError):
                self.write("q", times, ids)
                self.normalize()

    def test_timestamp_tiebreak_resets_and_maker_sign(self):
        self.spec["side_format"] = "buyer_maker"
        self.spec["instruments"]["X"]["sequence"] = "timestamp_tiebreak"
        self.write("p", [1, 1], [7, 8], aggressor=[True, False])
        self.write("q", [2, 2], [0, 1], aggressor=[True, False])
        self.normalize()
        self.assertEqual(
            pq.read_table(self.root / "canonical")["aggressor"].to_pylist(),
            [-1, 1, -1, 1],
        )

    def test_missing_side_timestamp_unit_and_invalid_trade(self):
        for update in [
            dict(aggressor=[0, 1]),
            dict(quantity=[0.0, 2.0]),
            dict(price=[np.nan, 1.0]),
            dict(price=[1.0, None]),
            dict(event_time_ms=pa.array([1, 2], type=pa.timestamp("ms"))),
        ]:
            with self.subTest(update=update), self.assertRaises(ValueError):
                self.write("q", [2, 3], [6, 7], **update)
                self.normalize()
        self.spec["instruments"]["X"]["files"].append("absent")
        self.write("q", [2, 3], [6, 7])
        with self.assertRaises(FileNotFoundError):
            self.normalize()

    def test_repeated_partitions_and_unknown_units(self):
        self.spec["instruments"]["X"]["files"] = ["p", "p"]
        with self.assertRaises(ValueError):
            self.normalize()
        self.spec["quote_currency"] = "BTC"
        with self.assertRaises(ValueError):
            validate_spec(self.spec)

    def test_endpoint_and_timezone(self):
        self.assertEqual(boundary(CUTOFF), boundary("2024-01-01T01:18:30+01:00"))
        for x in ["2024-01-01", False, -1, "2024-01-01T00:00:00.000001Z"]:
            with self.assertRaises(ValueError):
                boundary(x)


@unittest.skipUnless(
    os.environ.get("QUANT_PATCHTST_DIB_PYTHON"), "requires the qualified DIB worker"
)
class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.data = prepare(
            example(cls.root / "demo"),
            [CFG, "fixed10k", "fixed20k", "fixed28k", "dynema28k"],
            cls.root / "dataset",
        )
        cls.training_run = train(
            cls.data,
            CFG,
            ["shared", "long", "short"],
            CUTOFF,
            cls.root / "run",
            epochs=1,
        )
        cls.bundle = export(
            cls.training_run,
            cls.root / "bundle",
            selectors=[(CFG, "shared"), (CFG, "short")],
        )

    def test_full_warmup_and_tail_in_all_streams(self):
        m = read(self.data / "dataset.json")
        self.assertEqual(len(m["streams"]), 10)
        for s in m["streams"]:
            p = self.data / s["asset"] / s["dib_config"]
            d = read(p / "dib.json")
            bars = pq.read_table(p / "bars.parquet")
            self.assertEqual(s["label_replay"], "PASS")
            self.assertEqual(d["independent_replay"], "PASS")
            self.assertGreaterEqual(bars["num_trades"][0].as_py(), 20000)
            self.assertEqual(
                sum(bars["num_trades"].to_pylist()) + s["tail_trades"], 24000
            )
            self.assertEqual(s["candidates"], max(0, len(bars) - 95))

    def test_effective_cutoff_masks_and_inputs(self):
        _, _, closes, t = load_dataset(self.data, CFG)
        cut = boundary(CUTOFF)
        a, b, censored = cohorts(t, cut)
        self.assertTrue(all(censored[h] > 0 for h in ("long", "short")))
        for h in ("long", "short"):
            self.assertTrue(
                all(end < cut for end in a[h + "_end_time"].drop_null().to_pylist())
            )
        idx = Indexed(a, closes, ("long", "short"), True)
        self.assertTrue((idx.mask[:, 0] != idx.mask[:, 1]).any())
        rows = np.array([0, len(idx) - 1])
        x = idx.inputs(rows).numpy()
        for j, row in enumerate(rows):
            asset = idx.table["asset"][int(row)].as_py()
            last = idx.last[row]
            np.testing.assert_array_equal(
                x[j, :, 0], closes[asset][last - 95 : last + 1]
            )
        self.assertGreaterEqual(min(b["decision_time"].to_pylist()), cut)
        self.assertLess(min(b["history_start_time"].to_pylist()), cut)

    def test_subset_export_and_scores(self):
        c = ModelCatalog.open(
            self.bundle, expected_sha256=digest(self.bundle / "manifest.json")
        )
        self.assertEqual(c.list_models(), ((CFG, "shared"), (CFG, "short")))
        for cfg, cond in c.list_models():
            model = c.load(dib_config=cfg, condition=cond)
            self.assertEqual(model.metadata["training_assets"], ["DEMO_A", "DEMO_B"])
            probe = load_file(str(self.training_run / cond / "probe.safetensors"))
            z = model.predict(log_closes=probe["input"])
            np.testing.assert_allclose(
                np.column_stack(list(z.logits.values())),
                probe["logits"],
                atol=2e-4,
                rtol=2e-5,
            )
        with self.assertRaises(ValueError):
            c.load(dib_config=CFG, condition="long")
        with self.assertRaises(ValueError):
            ModelCatalog.open(self.bundle, expected_sha256="0" * 64)
        with self.assertRaises(ValueError):
            export(self.training_run, self.root / "final-v1")

    def test_corrupted_bundle_fails_closed(self):
        data = read(self.bundle / "manifest.json")
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            for section, key, value in [
                ("architecture", "d_model", 1),
                ("input_contract", "transform", "identity"),
                ("model", "tasks", ["short"]),
                ("model", "file", "../weights.safetensors"),
                ("model", "export_sha256", "0" * 64),
                ("model", "training_assets", ["EXTRA"]),
                (None, "release", "final-v1"),
                (None, "models", data["models"] * 2),
            ]:
                with self.subTest(key=key), self.assertRaises(ValueError):
                    m = copy.deepcopy(data)
                    rec = (
                        m["models"][0]
                        if section == "model"
                        else (m[section] if section else m)
                    )
                    rec[key] = value
                    (d / "manifest.json").write_text(json.dumps(m))
                    ModelCatalog.open(d)
            (d / "manifest.json").write_bytes(
                (self.bundle / "manifest.json").read_bytes()
            )
            (d / data["models"][0]["file"]).write_bytes(b"damage")
            c = ModelCatalog.open(d)
            with self.assertRaisesRegex(ValueError, "checksum"):
                c.load(dib_config=CFG, condition="shared")

    def test_resume_matches_uninterrupted_weights(self):
        engine = ref("training.engine")
        orig = engine.run_fit

        def interrupt(*args, **kw):
            orig(*args, **kw, stop_after_epoch=1)
            raise InterruptedError("after epoch one")

        args = (self.data, CFG, ["long"], CUTOFF)
        with (
            patch.object(engine, "run_fit", side_effect=interrupt),
            self.assertRaises(InterruptedError),
        ):
            train(*args, self.root / "resume", epochs=2)
        run = train(*args, self.root / "resume", epochs=2)
        other = train(*args, self.root / "continuous", epochs=2)
        self.assertEqual(
            digest(run / "long/final.safetensors"),
            digest(other / "long/final.safetensors"),
        )
        before = digest(run / "completion.json")
        train(*args, run, epochs=2)
        self.assertEqual(before, digest(run / "completion.json"))
        with self.assertRaises(ValueError):
            train(*args, run, epochs=3)
        (run / "long/probe.safetensors").write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            export(run, self.root / "damaged-export")
        self.assertFalse((self.root / "damaged-export").exists())

    def test_gap_censors_events_and_restarts_input_history(self):
        spec = read(self.root / "demo/spec.json")
        bars = pq.read_table(self.data / "DEMO_A" / CFG / "bars.parquet")
        # Put the discontinuity immediately before an actual observed entry.
        times = pq.read_table(self.data / "DEMO_A" / "trades.parquet")[
            "event_time_ms"
        ].to_numpy()
        offset = int(sum(bars["num_trades"].to_pylist()[:250]))
        gap_time = int(times[offset])
        spec["instruments"] = {"DEMO_A": spec["instruments"]["DEMO_A"]}
        spec["instruments"]["DEMO_A"]["known_gaps"] = [[gap_time, gap_time + 1]]
        source = self.root / "demo/gaps.json"
        source.write_text(json.dumps(spec))
        dataset = prepare(source, [CFG], self.root / "gap-dataset")
        stream = read(dataset / "dataset.json")["streams"][0]
        self.assertGreaterEqual(
            stream["heads"]["long"]["reasons"]["insufficient_history"], 96
        )
        self.assertGreater(stream["heads"]["long"]["reasons"]["data_gap"], 0)
        verified = pq.read_table(dataset / "DEMO_A" / CFG / "labels.parquet")
        for row in verified.to_pylist():
            if row["long_reason"] == "data_gap":
                self.assertIsNone(row["long_label"])
                self.assertFalse(row["long_valid"])
        self.assertTrue(
            any(
                row["history_start_time"] and row["history_start_time"] > gap_time
                for row in verified.to_pylist()
            )
        )

    def test_sparse_cpcv(self):
        run = cross_validate(
            self.data, "fixed28k", "short", CUTOFF, self.root / "sparse-cv", epochs=1
        )
        m = read(run / "cv.json")
        self.assertEqual(len(m["folds"]), 28)
        self.assertTrue(all(r["status"] == "empty_test" for r in m["folds"].values()))
        self.assertEqual(len(m["paths"]), 7)
        self.assertTrue(
            all(r["status"] == "non_estimable" for r in m["paths"].values())
        )


if __name__ == "__main__":
    unittest.main()
