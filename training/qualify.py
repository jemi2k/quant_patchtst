"""Run the six approved G1-G2 qualification fits, with restartable receipts."""

from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from packaging.requirements import Requirement
import torch

from configs import Config
from data_engine.cpcv import _read_manifest, read_fold
from data_engine.label_source import _sha256
from training.data import FoldData, load_development_closes
from training.engine import MODELS, Settings, deterministic_runtime, run_fit
from training.predictions import write_predictions, verify_paired_predictions


CPCV = Path("data/cpcv/approved-v2-holdout-20251001")
MANIFEST_SHA = "037a979d1b1a01b3bfcc0d253ae43ed026893160ddf69e1a3e2b8edaab31507b"
ROOT = Path("runs/qualification-v1")
CONFIGS = ("fixed28k", "fixed5k")
CONDITIONS = ("shared", "long", "short")
PAIR = (1, 2)
SPLIT = "G1-G2"
SETTINGS = Settings()


def _bytes(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name, delete=False) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        name = Path(tmp.name)
    try:
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def _freeze(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"frozen identity mismatch: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic(path, data)


def _protocol(root, manifest):
    lock = Path("requirements.lock")
    installed = {}
    for line in lock.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        requirement = Requirement(line)
        version = metadata.version(requirement.name)
        if version not in requirement.specifier:
            raise ValueError(f"{requirement} differs from installed {version}")
        installed[requirement.name] = version
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("one visible CUDA qualification GPU is required")
    files = [Path(p) for p in ("configs.py", "models/PatchTST.py", "train_step.py", "requirements.lock",
             "training/qualify.py", "training/engine.py", "training/weighting.py", "training/predictions.py",
             "training/data.py")]
    files.extend(sorted(Path("layers").glob("*.py")))
    files.extend(sorted(Path("data_engine").glob("cpcv*.py")))
    digests = {}
    for path in files:
        data = path.read_bytes()
        digests[str(path)] = hashlib.sha256(data).hexdigest()
        if path.name in manifest["implementation_sha256"] and digests[str(path)] != manifest["implementation_sha256"][path.name]:
            raise ValueError(f"CPCV implementation differs from the approved manifest: {path}")
        _freeze(root / "source" / path, data)
    device = torch.cuda.get_device_properties(0)
    runtime = dict(python=sys.version, executable=sys.executable, torch=torch.__version__, packages=installed,
                   cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpu=device.name,
                   gpu_bytes=device.total_memory, capability=[device.major, device.minor],
                   driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                                  text=True).strip(), platform=platform.platform(),
                   cublas_workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"], torch_threads=torch.get_num_threads())
    protocol = dict(phase="six-fit-qualification-v1", dib_configs=list(CONFIGS), split=SPLIT, conditions=list(CONDITIONS),
                    manifest_path=str(CPCV / "manifest.json"), manifest_sha256=MANIFEST_SHA,
                    holdout_start_utc=manifest["holdout_start_utc"], training=asdict(SETTINGS), architecture=asdict(Config()),
                    precision="FP32, TF32 disabled", optimizer="AdamW; decay linear and Conv1d weights only",
                    schedule="5% of total steps rounded up; linear warmup then cosine, final update at end_lr",
                    epochs_policy="12 complete passes; final checkpoint; no validation-based selection",
                    weighting="per asset per valid task: average inverse training-event concurrency over closed execution ordinals, normalized to unit asset mass",
                    loss="within-minibatch self-normalized BCE per active head; two active heads use backbone PCGrad",
                    sampling="one deterministic pooled union permutation per epoch, filtered for the condition",
                    metric="equal-asset non-interpolated average precision separately for Long and Short",
                    source_sha256=digests, runtime=runtime,
                    git_revision=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                    inputs=[{k:r[k] for k in ("asset","dib_config","generation","dib_sha256","label_sha256","audit_sha256")}
                            for r in manifest["sources"] if r["dib_config"] in CONFIGS],
                    development_sha256={c:manifest["files"][f"development/{c}.parquet"] for c in CONFIGS})
    _freeze(root / "protocol.json", _bytes(protocol))
    return _sha256(root / "protocol.json")


def _predict(model, data):
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(data), SETTINGS.batch_size):
            selection = slice(start, start + SETTINGS.batch_size)
            inputs = data.x[selection]
            yield data.table.slice(start, len(inputs)), model(inputs)


def _one_fit(directory, cfg, condition, sources, train, test, protocol_sha):
    tasks = MODELS[condition].tasks
    directory.mkdir(parents=True, exist_ok=True)
    fit = dict(dib_config=cfg, split=SPLIT, condition=condition, protocol_sha256=protocol_sha,
               manifest_sha256=MANIFEST_SHA)
    fit_hash = hashlib.sha256(_bytes(fit)).hexdigest()
    _freeze(directory / "fit.json", _bytes(dict(fit, fit_hash=fit_hash)))
    start = perf_counter()
    data = FoldData(sources, train, tasks, "cuda")
    expected_visits = len(data) * SETTINGS.epochs
    expected_updates = math.ceil(len(data)/SETTINGS.batch_size) * SETTINGS.epochs
    if cfg == CONFIGS[0] and condition == CONDITIONS[0]:
        checkpoint = directory / "last.pt"
        recovery = directory / "recovery.json"
        if not recovery.exists():
            # Reload epoch one through the normal restart entry point in the real fit.
            run_fit(directory, condition, cfg, SPLIT, data, identity=fit_hash, stop_after_epoch=1)
            recovered = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if recovered["epoch"] != 1 or recovered["spec"]["identity"] != fit_hash:
                raise ValueError("unexpected qualification recovery checkpoint")
            _freeze(recovery, _bytes(dict(epoch=1, checkpoint_sha256=_sha256(checkpoint),
                                          next_update=recovered["scheduler"]["completed"]+1)))
            del recovered
    model, epochs = run_fit(directory, condition, cfg, SPLIT, data, identity=fit_hash)
    updates = sum(e["optimizer_updates"] for e in epochs)
    visits = sum(e["sample_visits"] for e in epochs)
    if len(epochs) != SETTINGS.epochs or updates != expected_updates or visits != expected_visits:
        raise ValueError("incomplete training coverage")
    del data
    out = FoldData(sources, test, tasks, "cuda", training=False)
    expected = read_fold(CPCV, cfg, PAIR, "test", tasks=tasks)
    checkpoint_sha = _sha256(directory / "last.pt")
    identity = dict(fit, fit_hash=fit_hash, checkpoint_sha256=checkpoint_sha)
    receipt = write_predictions(directory / "oos", expected, tasks, _predict(model, out),
                                identity=identity, assets=sorted(sources))
    complete = dict(identity, status="PASS", training_updates=updates, sample_visits=visits,
                    epochs_sha256=_sha256(directory/"epochs.json"),
                    initialization_sha256=_sha256(directory/"initialization.json"), oos=receipt)
    _freeze(directory / "completion.json", _bytes(complete))
    print(f"PASS {cfg}/{SPLIT}/{condition}, {updates} updates, {len(out)} OOS decisions, {perf_counter()-start:.1f}s this invocation", flush=True)


def main():
    deterministic_runtime()
    torch.set_num_threads(1)
    root = ROOT
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".qualification.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = _read_manifest(CPCV)
        if _sha256(CPCV / "manifest.json") != MANIFEST_SHA:
            raise ValueError("qualification requires the approved CPCV manifest")
        protocol_sha = _protocol(root, manifest)
        for cfg in CONFIGS:
            sources = load_development_closes(manifest, cfg)
            train = read_fold(CPCV, cfg, PAIR, "train")
            test = read_fold(CPCV, cfg, PAIR, "test")
            parent = root / cfg / SPLIT
            for condition in CONDITIONS:
                directory = parent / condition
                try:
                    _one_fit(directory, cfg, condition, sources, train, test, protocol_sha)
                except Exception as err:
                    directory.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                    _atomic(directory / ("failure-" + stamp + ".json"), _bytes(dict(error=repr(err))))
                    raise
            paired = {t: verify_paired_predictions(parent/"shared/oos", parent/t/"oos", t) for t in ("long","short")}
            _freeze(parent / "paired.json", _bytes(paired))
            del train, test, sources
        print("All six fits passed. Paired OOS keys and labels verified.", flush=True)


if __name__ == "__main__":
    main()
