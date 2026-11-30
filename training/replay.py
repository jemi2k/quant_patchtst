"""Independent, inference-only replay of the six final qualification checkpoints."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy.special import expit
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
import torch

from configs import Config
from data_engine.cpcv import _read_manifest, read_fold
from data_engine.label_source import _sha256
from training.data import load_development_closes
from training.engine import MODELS, deterministic_runtime
from training.qualify import CONDITIONS, CONFIGS, MANIFEST_SHA, PAIR, ROOT, SPLIT


def _json(path):
    return json.loads(path.read_text(encoding="utf8"))


def _canonical(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _equal(value, expected, field):
    if value != expected:
        raise ValueError("replay mismatch: " + field)


def _check_metric(value, expected, field):
    if expected is None:
        _equal(value, None, field)
    elif value is None or not math.isclose(value, expected, rel_tol=1e-12, abs_tol=1e-14):
        raise ValueError("independent metric mismatch: " + field)


def _metric_reference(y, score):
    n, positive = len(y), int(y.sum())
    metrics = dict(average_precision=None, brier=None, log_loss=None, prevalence=None)
    if n:
        p = expit(score)
        metrics["prevalence"] = positive / n
        metrics["average_precision"] = float(average_precision_score(y, score)) if positive else None
        metrics["brier"] = float(brier_score_loss(y, p, pos_label=1))
        # sklearn clips extremely confident finite probabilities. Use the exact
        # margin formula when its clipping would change the score.
        eps = np.finfo(p.dtype).eps
        probs = np.column_stack((expit(-score), p))
        if np.any(probs < eps):
            signed = np.where(y == 1, -score, score)
            metrics["log_loss"] = float((np.maximum(signed, 0.) + np.log1p(np.exp(-np.abs(signed)))).mean())
        else:
            metrics["log_loss"] = float(log_loss(y, probs, labels=[0, 1]))
    return dict(metrics, n=n, positive=positive, negative=n-positive,
                class_support="empty" if not n else "no_positives" if not positive else
                "no_negatives" if positive == n else "both_classes")


def compare_metrics(table, metrics, tasks, assets):
    """Verify per-asset and pooled independently computed scores and macro denominators."""
    assets = sorted(assets)
    names = table["asset"].to_numpy()
    fields = ("average_precision", "prevalence", "log_loss", "brier")
    valid_rows = {}
    _equal(sorted(metrics["tasks"]), sorted(tasks), "reported tasks")
    for task in tasks:
        mask = table[task+"_valid"].to_numpy()
        y = pc.drop_null(table[task+"_label"]).to_numpy().astype(np.int64, copy=False)
        if not np.array_equal(mask, pc.is_valid(table[task+"_label"]).to_numpy()):
            raise ValueError("inconsistent published label mask")
        logits = table[task+"_logit"].to_numpy().astype(np.float64)
        probs = table[task+"_probability"].to_numpy()
        if not np.isfinite(logits).all() or not np.allclose(expit(logits), probs, rtol=1e-14, atol=1e-307):
            raise ValueError("invalid persisted probability or logit")
        score = logits[mask]
        source = metrics["tasks"][task]
        _equal(sorted(source["per_asset"]), assets, "per-asset reporting roster")
        per_asset = {}
        selectors = [(a, names[mask] == a, source["per_asset"][a]) for a in assets]
        for name, select, actual in selectors + [(None, slice(None), source["pooled"])]:
            expected = _metric_reference(y[select], score[select])
            for field in fields:
                _check_metric(actual[field], expected[field], task + " " + str(name) + " " + field)
            for field in ("n", "positive", "negative", "class_support"):
                _equal(actual[field], expected[field], task + " " + field)
            if name is not None:
                per_asset[name] = expected
        for field in fields:
            eligible = [a for a in assets if per_asset[a][field] is not None]
            _equal(source["macro_denominators"][field], len(eligible), task + " macro denominator")
            _equal(sorted(source["macro_assets"][field]), eligible, task + " macro assets")
            values = [per_asset[a][field] for a in eligible]
            _check_metric(source["macro"][field], float(np.mean(values)) if values else None, task + " macro " + field)
        valid_rows[task] = int(mask.sum())
    return valid_rows


def _check_members(expected, saved, tasks, fit):
    fields = ["asset", "dib_config", "generation", "decision_bar_index", "decision_time", "group"]
    for t in tasks:
        fields += [t+"_valid", t+"_label"]
    if not saved.select(fields).equals(expected.select(fields), check_metadata=False):
        raise ValueError("predicted source keys, masks or labels differ from verified OOS membership")
    for field in ("split", "condition", "dib_config"):
        _equal(pc.unique(saved[field]).to_pylist(), [fit[field]], "OOS " + field)


def _logit_replay(model, expected, saved, closes, batch_size, device):
    """Read windows by asset and original bar index; never use the trainer's preloaded tensor."""
    model.eval()
    names = expected["asset"].to_numpy()
    bar = expected["decision_bar_index"].to_numpy()
    keys = expected["generation"].to_numpy()
    times = expected["decision_time"].to_numpy()
    tasks = model.tasks
    offsets = np.arange(-95, 1)
    score = np.column_stack([saved[head + "_logit"].to_numpy() for head in tasks])
    if score.dtype != np.float32 or not np.isfinite(score).all():
        raise ValueError("invalid saved FP32 logits")
    predictions = hashlib.sha256()
    with torch.inference_mode():
        for begin in range(0, len(expected), batch_size):
            end = min(begin+batch_size, len(expected))
            x = np.empty((end-begin, 96, 1), dtype=np.float32)
            for asset in np.unique(names[begin:end]):
                local = np.flatnonzero(names[begin:end] == asset)
                rows = begin + local
                s = closes[asset]
                idx = bar[rows]
                if (np.any(idx < 95) or np.any(idx >= len(s.close_times)) or
                        np.any(s.close_times[idx] != times[rows]) or np.any(keys[rows] != s.generation)):
                    raise ValueError("window differs from frozen development stream")
                x[local, :, 0] = s.log_closes[idx[:, None] + offsets]
            result = model(torch.from_numpy(x).to(device)).detach().cpu().contiguous().numpy()
            # Compare FP32 bit patterns, including signed zero.
            if result.dtype != np.float32 or not np.array_equal(result.view(np.uint32), score[begin:end].view(np.uint32)):
                raise ValueError(f"replayed logits differ in ordered OOS batch beginning at {begin}")
            predictions.update(result.tobytes())
    return predictions.hexdigest()


def _verify_epochs(checkpoint, logs, train, tasks, fit, training):
    valid = np.logical_or.reduce([train[t+"_valid"].to_numpy() for t in tasks])
    rows = int(valid.sum())
    lookup = np.full(len(train), -1, dtype=np.int64)
    lookup[valid] = np.arange(rows)
    updates = math.ceil(rows/training["batch_size"])
    _equal(checkpoint["epochs"], logs, "checkpoint epoch log")
    _equal(checkpoint["epoch"], training["epochs"], "final epoch")
    _equal(len(logs), training["epochs"], "complete epoch logs")
    for e, row in enumerate(logs, start=1):
        seed_key = [training["seed"], fit["dib_config"], fit["split"], "shuffle", e]
        digest = hashlib.sha256(json.dumps(seed_key, separators=(",", ":")).encode()).digest()
        seed = int.from_bytes(digest[:8], "big") % (2**63-1)
        permutation = np.random.Generator(np.random.PCG64(seed)).permutation(len(train))
        indices = lookup[permutation[valid[permutation]]]
        _equal(len(indices), rows, "sample visits")
        _equal(row["order_sha256"], hashlib.sha256(indices.tobytes()).hexdigest(), "actual epoch sample order")
        _equal((row["epoch"],row["sample_visits"],row["optimizer_updates"],row["cumulative_updates"]),
               (e, rows, updates, e*updates), "actual epoch update counts")
    _equal(checkpoint["scheduler"]["completed"], updates*len(logs), "final schedule position")
    return rows*len(logs), updates*len(logs)


def _replay_fit(root, protocol, manifest_dir, cfg, condition, sources, train, device):
    folder = root / cfg / SPLIT / condition
    fit = _json(folder / "fit.json")
    tag = {k: fit[k] for k in ("dib_config", "split", "condition", "protocol_sha256", "manifest_sha256")}
    _equal((tag["dib_config"],tag["split"],tag["condition"]), (cfg,SPLIT,condition), "fit identity")
    _equal(fit["fit_hash"], hashlib.sha256(_canonical(tag)).hexdigest(), "fit identity digest")
    _equal(tag["manifest_sha256"], MANIFEST_SHA, "fit manifest digest")
    _equal(tag["protocol_sha256"], _sha256(root/"protocol.json"), "fit protocol digest")
    complete = _json(folder/"completion.json")
    for key in fit:
        _equal(complete[key], fit[key], "completed "+key)
    _equal(complete["status"], "PASS", "completion")
    for field, name in (("checkpoint_sha256","last.pt"), ("epochs_sha256","epochs.json"),
                        ("initialization_sha256","initialization.json")):
        _equal(complete[field], _sha256(folder/name), name+" digest")
    checkpoint = torch.load(folder/"last.pt", map_location="cpu", weights_only=False)
    _equal(checkpoint["spec"]["identity"], fit["fit_hash"], "final checkpoint")
    _equal(checkpoint["spec"]["architecture"], protocol["architecture"], "architecture")
    model = MODELS[condition](Config(**protocol["architecture"])).float()
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    tasks = tuple(model.tasks)
    visits, updates = _verify_epochs(checkpoint, _json(folder/"epochs.json"), train, tasks, fit, protocol["training"])
    _equal((visits, updates), (complete["sample_visits"],complete["training_updates"]), "fit totals")
    expected = read_fold(manifest_dir, cfg, PAIR, "test", tasks=tasks)
    receipt = _json(folder/"oos/prediction_receipt.json")
    _equal(receipt, complete["oos"], "OOS completion receipt")
    _equal(receipt["identity"], dict(fit, checkpoint_sha256=complete["checkpoint_sha256"]), "OOS identity")
    _equal(receipt["status"], "PASS", "OOS status")
    _equal(receipt["tasks"], list(tasks), "OOS tasks")
    for name in ("predictions.parquet","metrics.json"):
        _equal(_sha256(folder/"oos"/name), receipt["sha256"][name], name+" digest")
    saved = pq.ParquetFile(folder/"oos/predictions.parquet").read()
    _check_members(expected, saved, tasks, fit)
    _equal(len(saved), receipt["rows"], "OOS row count")
    sha = _logit_replay(model, expected, saved, sources, protocol["training"]["batch_size"], device)
    valid = compare_metrics(saved, _json(folder/"oos/metrics.json"), tasks, sorted(sources))
    _equal(valid, receipt["valid_rows"], "scored rows")
    return dict(status="PASS", dib_config=cfg, condition=condition, split=SPLIT, logit_rows=len(saved),
                logits_reproduced=len(saved)*len(tasks), ordered_logit_sha256=sha, valid_rows=valid,
                checkpoint_sha256=complete["checkpoint_sha256"], epochs_replayed=len(checkpoint["epochs"]),
                sample_visits_verified=visits, updates_verified=updates)


def replay(root):
    """Verify the six frozen fit completions and publish the replay evidence only on success."""
    root = Path(root)
    protocol = _json(root/"protocol.json")
    manifest_file = Path(protocol["manifest_path"])
    _equal(_sha256(manifest_file), MANIFEST_SHA, "approved manifest")
    _equal(protocol["manifest_sha256"], MANIFEST_SHA, "protocol manifest hash")
    _equal(protocol["dib_configs"], list(CONFIGS), "qualification DIB configurations")
    _equal(protocol["conditions"], list(CONDITIONS), "qualification model conditions")
    _equal(protocol["split"], SPLIT, "qualification split")
    for file, digest in protocol["source_sha256"].items():
        _equal(_sha256(root/"source"/file), digest, "frozen source snapshot "+file)
        _equal(_sha256(Path(file)), digest, "runtime source "+file)
    manifest = _read_manifest(manifest_file.parent)
    inputs = [{k:r[k] for k in ("asset","dib_config","generation","dib_sha256","label_sha256","audit_sha256")}
              for r in manifest["sources"] if r["dib_config"] in CONFIGS]
    _equal(inputs, protocol["inputs"], "input provenance")
    for cfg in CONFIGS:
        _equal(protocol["development_sha256"][cfg], manifest["files"][f"development/{cfg}.parquet"],
               "development catalog provenance")
        for cond in CONDITIONS:
            if not (root/cfg/SPLIT/cond/"completion.json").is_file():
                raise RuntimeError(f"waiting for completed fit {cfg}/{cond}")
    deterministic_runtime()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("final replay requires the locked qualification GPU")
    _equal(torch.__version__, protocol["runtime"]["torch"], "PyTorch runtime")
    _equal(torch.version.cuda, protocol["runtime"]["cuda"], "CUDA runtime")
    _equal(torch.backends.cudnn.version(), protocol["runtime"]["cudnn"], "cuDNN runtime")
    _equal(torch.cuda.get_device_name(0), protocol["runtime"]["gpu"], "GPU model")
    torch.set_num_threads(protocol["runtime"]["torch_threads"])
    results = []
    for cfg in CONFIGS:
        sources = load_development_closes(manifest,cfg)
        train = read_fold(manifest_file.parent,cfg,PAIR,"train")
        for cond in CONDITIONS:
            results.append(_replay_fit(root,protocol,manifest_file.parent,cfg,cond,sources,train,"cuda"))
            print(f"PASS replay {cfg}/{cond}",flush=True)
    result = dict(status="PASS", protocol_sha256=_sha256(root/"protocol.json"),
                  method="exact-FP32-final-checkpoint-OOS-replay-v1", fits=results,
                  logit_rows=sum(f["logit_rows"] for f in results),
                  logits_reproduced=sum(f["logits_reproduced"] for f in results),
                  epochs_replayed=sum(f["epochs_replayed"] for f in results),
                  independent_metrics="sklearn average_precision_score, brier_score_loss, log_loss with stable margin cross-check for saturated probabilities")
    output = root / "replay.json"
    data = _canonical(result)
    if output.exists():
        _equal(output.read_bytes(), data, "existing replay receipt")
    else:
        with tempfile.NamedTemporaryFile(dir=root, prefix=".replay-") as temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
            os.link(temp.name, output)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    replay(parser.parse_args().root)
