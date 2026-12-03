"""Run from an installed wheel, outside the checkout, with a fresh output path."""

import argparse
import json
import os
from pathlib import Path
import sys
import shutil
import subprocess

import numpy as np
import torch
import pyarrow.parquet as pq
from safetensors.numpy import load_file
from quant_patchtst.inference import ModelCatalog


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--cuda", action="store_true", help="train and score on CUDA too"
    )
    args = parser.parse_args()
    if args.cuda:
        # Match the qualified FP32 training math in this verification process.
        # ModelCatalog leaves the caller's global PyTorch settings alone.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=False)
    cli = shutil.which("quant-patchtst", path=str(Path(sys.executable).parent))
    if not cli:
        raise RuntimeError("install quant-patchtst[train] in this interpreter first")
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    env.pop("PYTHONPATH", None)

    def call(*params):
        subprocess.run([cli, *params], cwd=root, env=env, check=True)

    call("example", "--out", "tapes")
    configs = ("fixed5k", "fixed10k", "fixed20k", "fixed28k", "dynema28k")
    call(
        "prepare",
        "--spec",
        "tapes/spec.json",
        "--out",
        "prepared",
        *(part for cfg in configs for part in ("--dib-config", cfg)),
    )
    dataset = json.loads((root / "prepared/dataset.json").read_bytes())
    assert len(dataset["streams"]) == 10 and all(
        s["label_replay"] == "PASS" for s in dataset["streams"]
    )
    common = [
        "--dataset",
        "prepared",
        "--epochs",
        "1",
        "--validation-start",
        "2024-01-01T00:18:30Z",
    ]
    call(
        "train",
        *common,
        "--dib-config",
        "fixed5k",
        "--condition",
        "shared",
        "--condition",
        "long",
        "--condition",
        "short",
        "--out",
        "fixed",
    )
    call(
        "train",
        *common,
        "--dib-config",
        "dynema28k",
        "--condition",
        "long",
        "--out",
        "adaptive",
    )
    call("export", "--run", "fixed", "--run", "adaptive", "--out", "models")
    variants = [("models", {"fixed5k": "fixed", "dynema28k": "adaptive"}, "cpu")]
    if args.cuda:
        call(
            "train",
            *common,
            "--dib-config",
            "fixed5k",
            "--condition",
            "shared",
            "--device",
            "cuda",
            "--out",
            "gpu",
        )
        call("export", "--run", "gpu", "--out", "gpu-model")
        variants.append(("gpu-model", {"fixed5k": "gpu"}, "cuda"))
    for folder, runs, device in variants:
        bundle = root / folder
        receipt = json.loads((bundle / "export_receipt.json").read_bytes())
        catalog = ModelCatalog.open(bundle, expected_sha256=receipt["manifest_sha256"])
        expected = (
            {("fixed5k", "shared")}
            if device == "cuda"
            else {
                ("fixed5k", "shared"),
                ("fixed5k", "long"),
                ("fixed5k", "short"),
                ("dynema28k", "long"),
            }
        )
        assert set(catalog.list_models()) == expected
        for cfg, cond in catalog.list_models():
            probe = load_file(str(root / runs[cfg] / cond / "probe.safetensors"))
            predictor = catalog.load(dib_config=cfg, condition=cond, device=device)
            scored = predictor.predict(log_closes=probe["input"])
            np.testing.assert_allclose(
                np.column_stack(list(scored.logits.values())),
                probe["logits"],
                atol=2e-4,
                rtol=2e-5,
            )
            bars = pq.ParquetFile(
                root / "prepared" / "DEMO_A" / cfg / "bars.parquet"
            ).read(columns=["close"])
            scores = predictor.predict_from_closes(
                closes=bars["close"].to_numpy()[-96:]
            ).scores
            if not all(np.isfinite(v).all() for v in scores.values()):
                raise ValueError("nonfinite synthetic prediction")
            print(folder, cfg, cond, {task: float(z[0]) for task, z in scores.items()})
    print("Installed workflow passed. Synthetic data only.")


if __name__ == "__main__":
    main()
