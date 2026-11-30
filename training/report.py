"""Validate completed six-fit qualification evidence and publish its reports."""

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from training.predictions import verify_paired_predictions


CONFIGS = ("fixed5k", "fixed28k")
CONDITIONS = {"shared": ("long", "short"), "long": ("long",), "short": ("short",)}
SPLIT = "G1-G2"


def _json(path):
    return json.loads(path.read_bytes())


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _close(a, b):
    return math.isclose(a, b, rel_tol=2e-5, abs_tol=1e-10)


def _check_epoch(epoch, tasks, n):
    """Reconcile epoch accounting independently of the fit completion record."""
    update = epoch["optimizer_updates"]
    audit = epoch["asset_weight_audit"]
    _require(update == math.ceil(n / 256) == audit["batches"] and n == epoch["sample_visits"] == audit["sample_visits"],
             "epoch coverage differs from a complete pass")
    _require(epoch["cumulative_updates"] == epoch["epoch"] * update, "inconsistent update totals")
    _require(0 <= epoch["gradient_norm_min"] <= epoch["gradient_norm_mean"] <= epoch["gradient_norm_max"] < math.inf,
             "gradient norm outside finite range")
    _require(0 < epoch["gpu_seconds"] < math.inf and 0 < epoch["wall_seconds"] < math.inf
             and epoch["peak_reserved_bytes"] >= epoch["peak_allocated_bytes"] > 0, "invalid GPU measurements")
    pcgrad = epoch["pcgrad"]
    _require(0 <= pcgrad["conflicts"] <= pcgrad["dual_updates"] <= update, "invalid PCGrad counts")
    _require(len(tasks) == 2 or pcgrad["dual_updates"] == 0, "single-task fit recorded a joint projection")
    _require(set(audit["tasks"]) == set(tasks) == set(epoch["loss_by_task"]), "unexpected task in epoch")
    for task in tasks:
        data = audit["tasks"][task]
        loss = epoch["loss_by_task"][task]
        valid_assets = [v for v in data["assets"].values() if v["valid_visits"]]
        _require(valid_assets and 0 < loss["updates"] == data["active_updates"] <= update, "invalid active updates")
        _require(0 <= loss["min"] <= loss["mean"] <= loss["max"] < math.inf, "invalid loss range")
        _require(_close(loss["mean"], data["mean_step_bce"]), "minibatch losses disagree with per-asset BCE")
        share = 1 / len(valid_assets)
        _require(all(_close(a["planned_weight_share"], share) for a in valid_assets), "unequal planned asset mass")
        for key in ("realized_weight_share", "realized_bce_share"):
            _require(_close(sum(a[key] for a in valid_assets), 1.), f"{key} does not sum to one")
        _require(sum(a["valid_visits"] for a in valid_assets) == data["valid_visits"], "invalid task visit count")
        for entity in [data, *valid_assets]:
            for key in ("planned_ess", "realized_ess"):
                _require(1-1e-7 <= entity[key] <= entity["valid_visits"] + 1e-5, "invalid effective sample size")


def _collect_fit(root, config, condition, protocol_digest):
    directory = root / config / SPLIT / condition
    tasks = CONDITIONS[condition]
    completion = _json(directory / "completion.json")
    _require(completion["status"] == "PASS" and completion["protocol_sha256"] == protocol_digest,
             f"missing passing completion bound to protocol: {directory}")
    frozen = _json(directory / "fit.json")
    fit_hash = frozen.pop("fit_hash")
    serialized = (json.dumps(frozen, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    _require(hashlib.sha256(serialized).hexdigest() == fit_hash == completion["fit_hash"]
             and all(completion[k] == v for k,v in frozen.items()), "frozen fit identity disagrees with completion")
    for name, field in (("epochs.json", "epochs_sha256"), ("initialization.json", "initialization_sha256"),
                        ("last.pt", "checkpoint_sha256")):
        _require(completion[field] == _sha(directory / name), f"invalid digest: {directory / name}")
    oos = directory / "oos"
    receipt = _json(oos / "prediction_receipt.json")
    _require(receipt["status"] == "PASS" and receipt == completion["oos"] and receipt["tasks"] == list(tasks),
             "OOS receipt differs from completion")
    for name in ("predictions.parquet", "metrics.json"):
        _require(receipt["sha256"][name] == _sha(oos / name), f"invalid OOS digest: {oos / name}")
    identity = receipt["identity"]
    for key, value in (("condition",condition), ("dib_config",config), ("split",SPLIT),
                       ("fit_hash",fit_hash), ("checkpoint_sha256",completion["checkpoint_sha256"])):
        _require(identity[key] == value, f"prediction receipt conflicts with fit: {key}")
    epochs = _json(directory / "epochs.json")
    _require([e["epoch"] for e in epochs] == list(range(1, 13)), "a final 12-epoch checkpoint is required")
    n = epochs[0]["sample_visits"]
    for epoch in epochs:
        _check_epoch(epoch, tasks, n)
    _require(completion["sample_visits"] == n*12 and completion["training_updates"] == epochs[-1]["cumulative_updates"],
             "completion totals differ from training")
    _require(_close(epochs[-1]["lr_last"], 3e-5), "qualification schedule did not reach final learning rate")
    ident = dict(dib_config=config, split=SPLIT, condition=condition)
    fit = dict(ident, status="PASS", epochs=12, training_rows=n, optimizer_updates=completion["training_updates"],
               sample_visits=n*12, wall_seconds=sum(e["wall_seconds"] for e in epochs),
               gpu_seconds=sum(e["gpu_seconds"] for e in epochs),
               peak_allocated_bytes=max(e["peak_allocated_bytes"] for e in epochs),
               peak_reserved_bytes=max(e["peak_reserved_bytes"] for e in epochs),
               gradient_norm_min=min(e["gradient_norm_min"] for e in epochs),
               gradient_norm_max=max(e["gradient_norm_max"] for e in epochs),
               pcgrad_dual_updates=sum(e["pcgrad"]["dual_updates"] for e in epochs),
               pcgrad_conflicts=sum(e["pcgrad"]["conflicts"] for e in epochs), oos_rows=receipt["rows"],
               fit_hash=completion["fit_hash"], manifest_sha256=completion["manifest_sha256"],
               completion_file=str((directory/"completion.json").relative_to(root)),
               epochs_file=str((directory/"epochs.json").relative_to(root)),
               checkpoint=str((directory/"last.pt").relative_to(root)), checkpoint_sha256=completion["checkpoint_sha256"],
               predictions=str((oos/"predictions.parquet").relative_to(root)),
               predictions_sha256=receipt["sha256"]["predictions.parquet"])
    fit["samples_per_second"] = fit["sample_visits"] / fit["wall_seconds"]
    epoch_rows, asset_rows, metric_rows = [], [], []
    for e in epochs:
        row = dict(ident, **{k:v for k,v in e.items() if k not in ("asset_weight_audit","loss_by_task","pcgrad")})
        row.update(("pcgrad_"+k, v) for k,v in e["pcgrad"].items())
        for task in tasks:
            task_audit = e["asset_weight_audit"]["tasks"][task]
            row.update((task+"_loss_"+k, v) for k,v in e["loss_by_task"][task].items())
            for key in ("planned_ess","realized_ess","valid_visits"):
                row[task+"_"+key] = task_audit[key]
            for asset, values in task_audit["assets"].items():
                asset_rows.append(dict(ident, epoch=e["epoch"], task=task, asset=asset, **values))
        epoch_rows.append(row)
    metrics = _json(oos/"metrics.json")["tasks"]
    for task in tasks:
        record = metrics[task]
        _require(record["pooled"]["n"] == receipt["valid_rows"][task], "scoring mask differs from receipt")
        for asset, row in record["per_asset"].items():
            metric_rows.append(dict(ident, task=task, scope="asset", asset=asset, **row))
        metric_rows.append(dict(ident, task=task, scope="pooled", asset=None, **record["pooled"]))
        macro = dict(ident, task=task, scope="macro", asset=None, **record["macro"])
        macro.update((key+"_assets", n) for key,n in record["macro_denominators"].items())
        metric_rows.append(macro)
    return fit, epoch_rows, asset_rows, metric_rows, _json(directory/"initialization.json")


def _group_totals(fits):
    groups = []
    for config in CONFIGS:
        subset = [f for f in fits if f["dib_config"] == config]
        totals = {key:sum(f[key] for f in subset) for key in
                  ("optimizer_updates","sample_visits","wall_seconds","gpu_seconds","oos_rows")}
        groups.append(dict(dib_config=config, fits=len(subset), **totals,
                           samples_per_second=totals["sample_visits"]/totals["wall_seconds"],
                           peak_allocated_bytes=max(f["peak_allocated_bytes"] for f in subset),
                           peak_reserved_bytes=max(f["peak_reserved_bytes"] for f in subset)))
    return groups


def _csv(path, rows):
    fields = tuple(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fields, lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def _render(groups, fits, metrics, asset_rows):
    lines = ["# Six-fit training qualification", "",
             "Six final-epoch fits passed for G1–G2. Model selection used the frozen 12-epoch protocol.", "",
             "| DIB | Fits | Optimizer updates | Sample visits | Training wall (s) | GPU elapsed (s) |",
             "|---|---:|---:|---:|---:|---:|"]
    for x in groups:
        lines.append(f"| {x['dib_config']} | {x['fits']} | {x['optimizer_updates']:,} | {x['sample_visits']:,} | "
                     f"{x['wall_seconds']:.2f} | {x['gpu_seconds']:.2f} |")
    lines += ["", "Times sum epoch training loops. CUDA events measure elapsed stream time, including idle gaps during "
              "host-side batching. Inference, checkpoint I/O and time before a recovered epoch are outside these totals.",
              "", "| DIB | Condition | Samples/s | Peak allocated MiB | OOS rows | PCGrad conflicts / dual updates |",
              "|---|---|---:|---:|---:|---:|"]
    for x in fits:
        lines.append(f"| {x['dib_config']} | {x['condition']} | {x['samples_per_second']:.1f} | "
                     f"{x['peak_allocated_bytes']/2**20:.1f} | {x['oos_rows']:,} | "
                     f"{x['pcgrad_conflicts']:,} / {x['pcgrad_dual_updates']:,} |")
    support = [r for r in asset_rows if r["valid_visits"]]
    gaps = [abs(r["realized_weight_share"]-r["planned_weight_share"]) for r in support]
    lines += ["", f"The largest absolute deviation of an asset’s realized epoch weight share from its equal-asset target "
              f"was **{max(gaps)*100:.4f} percentage points**. The [asset audit](asset_weights.csv) gives the actual BCE "
              "contribution and effective sample size for every asset, task and epoch. The loss share is measured "
              "before PCGrad and depends on the model's errors as well as the example weights.", "",
              "## Out-of-sample predictive scores", "",
              "Average Precision sums precision times the increase in recall at each distinct score. The primary metric "
              "averages defined per-asset AP values equally. Assets with zero valid positives have undefined AP and "
              "are excluded from its denominator. The final-epoch scores below were produced after training.", "",
              "| DIB | Condition | Head | Macro AP | Assets in AP | Macro prevalence | Macro log loss | Macro Brier |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in metrics:
        if r["scope"] == "macro":
            vals = ["—" if r[k] is None else f"{r[k]:.5f}" for k in ("average_precision","prevalence","log_loss","brier")]
            lines.append(f"| {r['dib_config']} | {r['condition']} | {r['task']} | {vals[0]} | "
                         f"{r['average_precision_assets']} | {vals[1]} | {vals[2]} | {vals[3]} |")
    lines += ["", "[Run status, matched initializations and prediction pairing](summary.json) · "
              "[Fit paths and digests](fits.csv) · [Epoch losses, gradients and learning rates](epochs.csv) · "
              "[Per-asset and pooled predictive metrics](prediction_metrics.csv)", ""]
    return "\n".join(lines)


def write_report(root):
    """Reread the six completed fits, validate paired evidence and publish a new report directory atomically."""
    root = Path(root)
    protocol_digest = _sha(root/"protocol.json")
    fits, epochs, asset_rows, metrics, pairing = [], [], [], [], []
    for cfg in CONFIGS:
        initial = {}
        for condition in CONDITIONS:
            fit, es, ws, ms, init = _collect_fit(root, cfg, condition, protocol_digest)
            fits.append(fit)
            epochs.extend(es)
            asset_rows.extend(ws)
            metrics.extend(ms)
            initial[condition] = init
        for task in ("long","short"):
            a, b = initial["shared"], initial[task]
            _require(a["backbone_sha256"] == b["backbone_sha256"] and a["head_sha256"][task] == b["head_sha256"][task],
                     "unmatched paired initializations")
            check = verify_paired_predictions(root/cfg/SPLIT/"shared"/"oos", root/cfg/SPLIT/task/"oos", task)
            pairing.append(dict(dib_config=cfg, split=SPLIT, backbone_sha256=b["backbone_sha256"],
                                head_sha256=b["head_sha256"][task], **check))
    _require(len({f["fit_hash"] for f in fits}) == 6 and len({f["manifest_sha256"] for f in fits}) == 1,
             "duplicate fit identity or multiple CPCV manifests")
    groups = _group_totals(fits)
    recovery_path = root / "fixed28k" / SPLIT / "shared" / "recovery.json"
    recovery = _json(recovery_path)
    first = next(e for e in epochs if e["dib_config"] == "fixed28k" and e["condition"] == "shared" and e["epoch"] == 1)
    _require(recovery["epoch"] == 1 and recovery["next_update"] == first["cumulative_updates"] + 1
             and len(recovery["checkpoint_sha256"]) == 64, "missing or inconsistent epoch-boundary recovery marker")
    failures = [dict(path=str(path.relative_to(root)), error=_json(path)["error"]) for cfg in CONFIGS
                for condition in CONDITIONS for path in sorted((root / cfg / SPLIT / condition).glob("failure-*.json"))]
    summary = dict(status="PASS", completed_fits=len(fits), protocol_sha256=protocol_digest,
                   manifest_sha256=fits[0]["manifest_sha256"], configurations=groups, paired_checks=pairing,
                   fits=fits, report_dir="report", recovery=dict(path=str(recovery_path.relative_to(root)),**recovery),
                   recorded_failed_attempts=failures)
    end = root/"report"
    with tempfile.TemporaryDirectory(dir=root, prefix=".report-") as tmp:
        stage = Path(tmp)/"report"
        stage.mkdir()
        for fname, records in (("fits.csv", fits), ("configurations.csv", groups), ("epochs.csv", epochs),
                               ("asset_weights.csv", asset_rows), ("prediction_metrics.csv", metrics)):
            _csv(stage/fname, records)
        (stage/"summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False)+"\n")
        (stage/"REPORT.md").write_text(_render(groups, fits, metrics, asset_rows), encoding="utf8")
        if end.exists():
            expected = {f.name:_sha(f) for f in stage.iterdir()}
            _require({f.name:_sha(f) for f in end.iterdir()} == expected, "existing report differs from validated fits")
        else:
            os.rename(stage, end)
    return summary
