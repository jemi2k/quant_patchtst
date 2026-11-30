"""Primary-matrix training diagnostics. All inputs are development-fold rows.

The observer copies telemetry that the qualified loss has already computed.
The post-fit audit independently normalizes weights on the actual shuffled
batches and reconciles this reconstruction with the device's epoch telemetry.
"""

from contextlib import contextmanager
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data_engine.dib_configs import CONFIGS
from training.engine import epoch_order
from training.report import CONDITIONS, _check_epoch, _json, _sha
from training.weighting import EpochWeightAudit, fold_weights


def _write_json(path, record):
    """Publish a new immutable, complete JSON file. Identical retries are safe."""
    payload = (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        try:
            os.link(handle.name, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"existing audit record differs: {path}")


@contextmanager
def observe_final_batches(directory):
    """Observe a single training process. Retain the final forward's BCE by row."""
    from training import engine

    if engine.EpochWeightAudit is not EpochWeightAudit:
        raise RuntimeError("training audit observer already installed")
    captures = Path(directory) / "final-batches"

    class ObservedAudit(EpochWeightAudit):
        def __init__(self, fold):
            super().__init__(fold)
            self.order_hash = hashlib.sha256()
            self.visits = 0
            self.last_batch = None

        def add(self, indices, coefficients, loss_contributions):
            super().add(indices, coefficients, loss_contributions)
            indices = np.ascontiguousarray(indices, dtype=np.int64)
            self.order_hash.update(indices.tobytes())
            self.visits += len(indices)
            if self.visits == len(self.seen):
                self.last_batch = dict(indices=indices.tolist(),
                                       coefficients=coefficients.tolist(),
                                       weighted_bce=loss_contributions.tolist())

        def finish(self):
            result = super().finish()
            digest = self.order_hash.hexdigest()
            _write_json(captures / (digest + ".json"), dict(
                order_sha256=digest, tasks=list(self.fold.tasks),
                sample_visits=self.visits, batches=self.batches, **self.last_batch))
            return result

    engine.EpochWeightAudit = ObservedAudit
    try:
        yield
    finally:
        engine.EpochWeightAudit = EpochWeightAudit


def _ratio(a, b):
    return float(a / b) if b > 0 else None


def _match(actual, expected, name):
    if actual is None or expected is None:
        good = actual is expected
    else:
        good = np.isclose(actual, expected, rtol=2.1e-6, atol=1e-10)
    if not good:
        raise ValueError(f"{name} disagrees with weight replay: {actual} versus {expected}")


def _condition_rows(union, tasks):
    masks = [union[t + "_valid"] for t in tasks]
    if any(col.null_count or not pa.types.is_boolean(col.type) for col in masks):
        raise ValueError("invalid training task mask")
    eligible = np.logical_or.reduce([col.to_numpy() for col in masks])
    inverse = np.full(len(union), -1, dtype=np.int64)
    inverse[eligible] = np.arange(eligible.sum())
    return union.filter(pa.array(eligible)), inverse


def _audit_epoch(table, fold, order, epoch, batch_size, capture, identity):
    digest = hashlib.sha256(order.tobytes()).hexdigest()
    if digest != epoch["order_sha256"]:
        raise ValueError("training order does not match deterministically replayed sample keys")
    n = len(order)
    offsets = np.arange(0, n, batch_size)
    final = order[offsets[-1]:]
    width = len(final)
    tasks = fold.tasks
    if capture is not None:
        if (capture["tasks"] != list(tasks) or capture["indices"] != final.tolist()
                or capture["order_sha256"] != digest or capture["sample_visits"] != n
                or capture["batches"] != len(offsets)):
            raise ValueError("observed final batch does not match replay")
        observed = np.asarray(capture["coefficients"], dtype=np.float64)
        loss = np.asarray(capture["weighted_bce"], dtype=np.float64)
        if (observed.shape != (width, len(tasks)) or loss.shape != observed.shape
                or not np.isfinite(observed).all() or not np.isfinite(loss).all()
                or np.any(loss < 0) or np.any(loss[fold.weights[final] == 0] != 0)):
            raise ValueError("invalid final-batch loss evidence")
    keys = ["asset", "generation", "decision_bar_index", "decision_time"]
    final_rows = [dict(identity, **r, position=i, local_row=int(final[i]),
                       partial=width < batch_size) for i, r in enumerate(
                           table.select(keys).take(pa.array(final)).to_pylist())]
    codes = fold.asset_codes[order]
    rows = []
    for j, task in enumerate(tasks):
        w = fold.weights[order, j].astype(np.float64)
        totals = np.add.reduceat(w, offsets)
        denominators = np.repeat(totals, batch_size)[:n]
        coefficients = np.divide(w, denominators, out=np.zeros_like(w), where=denominators > 0)
        c = coefficients[offsets[-1]:]
        if capture is not None:
            if not np.allclose(observed[:, j], c, rtol=2e-6, atol=0):
                raise ValueError("observed final coefficients differ from replay")
            final_coeff = observed[:, j]
        else:
            final_coeff = c
        for i, row in enumerate(final_rows):
            row[task + "_valid"] = bool(w[offsets[-1] + i] > 0)
            row[task + "_coefficient"] = float(final_coeff[i])
            row[task + "_weighted_bce"] = float(loss[i, j]) if capture is not None else None

        def by_asset(arr):
            return np.bincount(codes, weights=arr, minlength=len(fold.assets))

        sums, squares = by_asset(coefficients), by_asset(coefficients**2)
        counts = np.bincount(codes[w > 0], minlength=len(fold.assets))
        task_audit = epoch["asset_weight_audit"]["tasks"][task]
        if set(task_audit["assets"]) != set(fold.assets):
            raise ValueError("epoch audit asset set differs from training data")
        _match(task_audit["active_updates"], np.count_nonzero(totals), "active updates")
        _match(task_audit["realized_ess"], _ratio(sums.sum()**2, squares.sum()), "task ESS")
        for a, asset in enumerate(fold.assets):
            record = task_audit["assets"][asset]
            _match(record["valid_visits"], counts[a], "valid visits")
            _match(record["realized_weight_share"], _ratio(sums[a], sums.sum()), "epoch weight share")
            _match(record["realized_coefficient_sum"], sums[a], "epoch coefficient sum")
            _match(record["realized_ess"], _ratio(sums[a]**2, squares[a]), "asset ESS")
            subset = codes[offsets[-1]:] == a
            fc = final_coeff[subset]
            sum_fc = float(fc.sum())
            total_fc = float(final_coeff.sum())
            bce = float(loss[subset, j].sum()) if capture is not None else None
            if bce is not None and bce > record["weighted_bce_sum"] + 1e-8:
                raise ValueError("final batch loss exceeds full epoch loss")
            planned = record["planned_weight_share"]
            realized = record["realized_weight_share"]
            rows.append(dict(identity, task=task, asset=str(asset), **record,
                             epoch_task_active_updates=task_audit["active_updates"],
                             epoch_task_ess=task_audit["realized_ess"],
                             weight_share_minus_plan=realized-planned,
                             final_batch_size=width, partial=width < batch_size,
                             final_asset_rows=int(subset.sum()), final_valid_rows=int(np.count_nonzero(fc)),
                             final_coefficient_sum=sum_fc, final_weight_share=_ratio(sum_fc,total_fc),
                             final_ess=_ratio(sum_fc**2, np.dot(fc,fc)),
                             final_coefficient_fraction_of_asset_epoch=_ratio(sum_fc, record["realized_coefficient_sum"]),
                             final_weighted_bce=bce,
                             final_bce_share=_ratio(bce, loss[:,j].sum()) if bce is not None else None,
                             final_bce_observed=capture is not None))
    return rows, final_rows


def _csv(path, rows):
    if not rows:
        raise ValueError(f"no rows for {path}")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _validate_existing(output, identity, source):
    receipt = _json(output / "receipt.json")
    if receipt["fit"] != identity or receipt["source"] != source:
        raise ValueError("existing audit bound to a different fit")
    for name, digest in receipt["files"].items():
        if _sha(output / name) != digest:
            raise ValueError(f"existing audit checksum mismatch: {name}")
    return receipt


def audit_fit(train_union, directory, output_dir, *, seed=2026, batch_size=256, require_observed=None):
    """Audit one completed primary fit and publish reusable, checksummed sidecars.

    The original six qualification fits retain their genuine epoch-level BCE.
    Their final batches can be reconstructed up to per-row coefficients only.
    """
    directory, output = Path(directory), Path(output_dir)
    fit = _json(directory / "fit.json")
    completion = _json(directory / "completion.json")
    identity = {k:fit[k] for k in ("dib_config", "split", "condition")}
    cfg, split, condition = (identity[k] for k in ("dib_config", "split", "condition"))
    tasks = CONDITIONS[condition]
    supplied = {k:v for k,v in fit.items() if k != "fit_hash"}
    frozen = (json.dumps(supplied, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if (fit["fit_hash"] != hashlib.sha256(frozen).hexdigest() or completion["status"] != "PASS"
            or any(completion.get(k) != v for k,v in fit.items())):
        raise ValueError("invalid fit or completion identity")
    if require_observed is None:
        require_observed = not (cfg in ("fixed5k","fixed28k") and split == "G1-G2")
    epochs = _json(directory / "epochs.json")
    if [e["epoch"] for e in epochs] != list(range(1, 13)):
        raise ValueError("incomplete training epochs")
    source = {"checkpoint_sha256": _sha(directory / "last.pt"),
              "epochs_sha256": _sha(directory / "epochs.json"),
              "initialization_sha256": _sha(directory / "initialization.json")}
    if any(completion[k] != v for k,v in source.items()):
        raise ValueError("training artifact does not match fit completion")
    source["completion_sha256"] = _sha(directory / "completion.json")
    source["observations"] = {}
    for epoch in epochs:
        name = epoch["order_sha256"] + ".json"
        p = directory / "final-batches" / name
        if p.exists():
            source["observations"][name] = _sha(p)
        elif require_observed:
            raise ValueError(f"missing required actual final batch for epoch {epoch['epoch']}")
    if output.exists():
        return _validate_existing(output, fit, source)
    table, inverse = _condition_rows(train_union, tasks)
    if not len(table) or set(table["dib_config"].unique().to_pylist()) != {cfg}:
        raise ValueError("training fold/configuration mismatch")
    fold = fold_weights(table, tasks)
    epoch_rows, asset_rows, final_rows = [], [], []
    for epoch in epochs:
        _check_epoch(epoch, tasks, len(table))
        order = epoch_order(inverse, seed, cfg, split, epoch["epoch"])
        key = dict(identity, epoch=epoch["epoch"])
        name = epoch["order_sha256"] + ".json"
        capture = _json(directory/"final-batches"/name) if name in source["observations"] else None
        a, f = _audit_epoch(table, fold, order, epoch, batch_size, capture, key)
        asset_rows.extend(a)
        final_rows.extend(f)
        row = dict(key, **{k:v for k,v in epoch.items() if k not in
                           ("epoch","asset_weight_audit","loss_by_task","pcgrad")})
        row.update(("pcgrad_"+k,v) for k,v in epoch["pcgrad"].items())
        for task in tasks:
            row.update((task+"_loss_"+k,v) for k,v in epoch["loss_by_task"][task].items())
            data = epoch["asset_weight_audit"]["tasks"][task]
            row.update((task+"_"+k,data[k]) for k in ("valid_visits","planned_ess","realized_ess","active_updates"))
        epoch_rows.append(row)
    if (completion["sample_visits"] != len(table)*len(epochs)
            or completion["training_updates"] != sum(e["optimizer_updates"] for e in epochs)):
        raise ValueError("fit totals disagree with epochs")
    totals = dict(epochs=len(epochs), train_rows=len(table),
                  optimizer_updates=completion["training_updates"], sample_visits=completion["sample_visits"],
                  wall_seconds=sum(e["wall_seconds"] for e in epochs),
                  gpu_seconds=sum(e["gpu_seconds"] for e in epochs),
                  peak_reserved_bytes=max(e["peak_reserved_bytes"] for e in epochs),
                  peak_allocated_bytes=max(e["peak_allocated_bytes"] for e in epochs),
                  gradient_norm_max=max(e["gradient_norm_max"] for e in epochs),
                  gradient_norm_min=min(e["gradient_norm_min"] for e in epochs),
                  pcgrad_dual_updates=sum(e["pcgrad"]["dual_updates"] for e in epochs),
                  pcgrad_conflicts=sum(e["pcgrad"]["conflicts"] for e in epochs),
                  final_batch_size=len(final_rows)//len(epochs), final_bce_observed_epochs=len(source["observations"]))
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as stage:
        tmp = Path(stage) / "audit"
        tmp.mkdir()
        _csv(tmp/"epochs.csv", epoch_rows)
        _csv(tmp/"asset_epochs.csv", asset_rows)
        pq.write_table(pa.Table.from_pylist(final_rows), tmp/"final_rows.parquet", compression="zstd")
        files = {name:_sha(tmp/name) for name in ("epochs.csv","asset_epochs.csv","final_rows.parquet")}
        receipt = dict(schema_version=1, fit=fit, source=source, files=files, totals=totals)
        _write_json(tmp/"receipt.json", receipt)
        tmp.rename(output)
    return receipt


def consolidate_matrix(audit_directories, destination):
    """Publish training-time and weighting evidence only after exact 420-key coverage."""
    destination = Path(destination)
    configs = tuple(CONFIGS)
    pairs = [f"G{i}-G{j}" for i,j in itertools.combinations(range(1,9), 2)]
    expected = set(itertools.product(configs, pairs, CONDITIONS))
    receipts = {}
    for directory in map(Path, audit_directories):
        receipt = _json(directory / "receipt.json")
        fit = receipt["fit"]
        key = tuple(fit[v] for v in ("dib_config", "split", "condition"))
        if key in receipts or key not in expected:
            raise ValueError(f"unexpected or duplicate fit audit: {key}")
        for name in ("epochs.csv","asset_epochs.csv","final_rows.parquet"):
            if _sha(directory/name) != receipt["files"][name]:
                raise ValueError(f"fit audit checksum mismatch: {directory/name}")
        receipts[key] = (receipt, directory)
    if expected != set(receipts):
        raise ValueError(f"incomplete training audit matrix: missing {len(expected-set(receipts))} fits")
    if len({r["fit"]["protocol_sha256"] for r,d in receipts.values()}) != 1:
        raise ValueError("mixed training protocol hashes")
    fit_rows, config_rows, epochs, assets, sources = [], [], [], [], []
    for key in sorted(receipts):
        receipt, directory = receipts[key]
        fit_rows.append(dict(receipt["fit"], **receipt["totals"]))
        for name, container in (("epochs.csv",epochs), ("asset_epochs.csv",assets)):
            with (directory/name).open(newline="") as stream:
                container.extend(csv.DictReader(stream))
        sources.append(dict(fit=list(key), directory=os.path.relpath(directory, destination),
                            receipt_sha256=_sha(directory/"receipt.json"),
                            final_rows_sha256=receipt["files"]["final_rows.parquet"]))
    for config in configs:
        select = [r for r in fit_rows if r["dib_config"] == config]
        row = dict(dib_config=config, fits=len(select))
        for k in ("optimizer_updates","sample_visits","wall_seconds","gpu_seconds","epochs",
                  "pcgrad_dual_updates","pcgrad_conflicts","final_bce_observed_epochs"):
            row[k] = sum(s[k] for s in select)
        for k in ("peak_reserved_bytes","peak_allocated_bytes","gradient_norm_max"):
            row[k] = max(s[k] for s in select)
        row["gradient_norm_min"] = min(s["gradient_norm_min"] for s in select)
        row["samples_per_gpu_second"] = row["sample_visits"]/row["gpu_seconds"]
        config_rows.append(row)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        tmp = Path(stage)/"training_audit"
        tmp.mkdir()
        for name, rows in (("fits",fit_rows), ("configurations",config_rows), ("epochs",epochs), ("asset_epochs",assets)):
            _csv(tmp/(name + ".csv"), rows)
        files = {p.name:_sha(p) for p in tmp.iterdir()}
        summary = dict(schema_version=1, fits=len(fit_rows), files=files, per_fit_audits=sources,
                       timing="Wall/GPU seconds are summed completed-epoch measurements. Attempts recorded separately.",
                       weighting="Epoch realized_weight_share is normalized BCE coefficient mass. realized_bce_share "
                                 "measures actual weighted BCE. PCGrad and AdamW act after these contributions. "
                                 "Missing final-batch BCE means the original training run captured epoch totals only.")
        if destination.exists():
            if (_json(destination/"weights_manifest.json") != summary or
                    any(_sha(destination/f) != h for f,h in files.items())):
                raise ValueError("existing consolidated training report differs")
        else:
            _write_json(tmp/"weights_manifest.json", summary)
            tmp.rename(destination)
    return summary
