"""Publish and verify final-checkpoint predictions for one development CPCV test pair."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data_engine.cpcv_split import SPLITS


KEY = ("asset", "dib_config", "generation", "decision_bar_index")
METRICS = ("average_precision", "prevalence", "log_loss", "brier")
TASK_ORDERS = (("long", "short"), ("long",), ("short",))


def _digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def _json(value):
    return json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"


def _keys(table):
    columns = [table[name].to_pylist() for name in KEY]
    if any(table[name].null_count for name in KEY):
        raise ValueError("null OOS sample key")
    return list(zip(*columns))


def _reference(expected, tasks, identity, assets):
    tasks = tuple(tasks)
    if tasks not in TASK_ORDERS:
        raise ValueError("unexpected task order")
    if not assets or len(assets) != len(set(assets)):
        raise ValueError("asset roster must be nonempty and unique")
    pairs = {f"G{a}-G{b}": (i, a, b) for i, (a, b) in enumerate(SPLITS)}
    split = identity["split"]
    if split not in pairs or not identity["dib_config"] or not identity["condition"]:
        raise ValueError("invalid prediction identity")
    bit, g, h = pairs[split]
    groups = expected["group"].to_numpy()
    if (not np.all(np.isin(groups, [g, h])) or not np.all(expected["complete_window"].to_numpy())
            or not np.all(expected["test_splits"].to_numpy() & (1 << bit))):
        raise ValueError("input includes rows outside requested OOS test membership")
    keys = _keys(expected)
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key in expected OOS membership")
    if any(config != identity["dib_config"] or asset not in assets for asset, config, _, _ in keys):
        raise ValueError("OOS source identity differs from requested config or asset roster")
    if any(expected[name].null_count for name in ("decision_time", "group", "complete_window", "test_splits")):
        raise ValueError("missing OOS membership time/group/window")
    fields = list(KEY) + ["decision_time", "group"]
    active = np.zeros(len(expected), dtype=bool)
    for head in tasks:
        valid, label = (expected[head + suffix] for suffix in ("_valid", "_label"))
        if valid.type != pa.bool_() or valid.null_count:
            raise ValueError("missing or invalid task mask")
        mask = valid.to_numpy()
        if (not np.array_equal(pc.is_valid(label).to_numpy(), mask)
                or not np.all(np.isin(pc.drop_null(label).to_numpy(), (0, 1)))):
            raise ValueError("task mask and effective labels disagree")
        active |= mask
        fields.extend((head + "_valid", head + "_label"))
    if not active.all():
        raise ValueError("OOS selection contains a row without a valid modeled task")
    source = expected.select(fields).replace_schema_metadata(None)
    for name in ("split", "condition"):
        source = source.append_column(name, pa.array([identity[name]] * len(source), type=pa.string()))
    return source, keys


def _probability(logits):
    # Sigmoid without overflow at either extreme. Rank by the raw score to
    # preserve distinctions where finite-precision probabilities saturate.
    exp = np.exp(-np.abs(logits))
    return np.where(logits >= 0, 1.0 / (1.0 + exp), exp / (1.0 + exp))


def _statistics(labels, logits):
    n = len(labels)
    positives = int(labels.sum())
    row = dict(n=n, positive=positives, negative=n - positives,
               class_support="empty" if not n else "no_positives" if not positives else
               "no_negatives" if n == positives else "both_classes")
    if not n:
        return dict(row, **dict.fromkeys(METRICS))
    # Recall changes at the end of a tied-score group. Sum the increments
    # times precision at each threshold (non-interpolated Average Precision).
    ap = None
    if positives:
        order = np.argsort(-logits, kind="stable")
        score = logits[order]
        ends = np.r_[np.flatnonzero(score[:-1] != score[1:]), n - 1]
        tp = np.cumsum(labels[order], dtype=np.int64)[ends]
        ap = float(np.dot(np.diff(np.r_[0, tp]), tp / (ends + 1)) / positives)
    return dict(row, average_precision=ap, prevalence=positives / n,
                log_loss=float(np.logaddexp(0., np.where(labels == 1, -logits, logits)).mean()),
                brier=float(np.mean((_probability(logits) - labels) ** 2)))


def _metrics(table, tasks, assets):
    report = {"metric_definition": {
        "average_precision": "Non-interpolated sum of recall increments times precision at distinct logit thresholds (ties grouped).",
        "macro": "Equal mean over assets on which each metric is defined; no-positive cohorts have undefined AP.",
        "log_loss": "Natural-log binary cross-entropy from raw logits, scored only on effective valid labels.",
        "brier": "Mean squared error of the sigmoid probability on effective valid labels."}, "tasks": {}}
    names = table["asset"].to_numpy()
    for head in tasks:
        valid = table[head + "_valid"].to_numpy()
        labels = pc.fill_null(table[head + "_label"], 0).to_numpy()[valid].astype(np.int64, copy=False)
        logits = table[head + "_logit"].to_numpy()[valid].astype(np.float64)
        observed = names[valid]
        rows = {asset: _statistics(labels[observed == asset], logits[observed == asset]) for asset in assets}
        included = {m: [a for a in assets if rows[a][m] is not None] for m in METRICS}
        macro = {m: float(np.mean([rows[a][m] for a in roster])) if roster else None
                 for m, roster in included.items()}
        report["tasks"][head] = dict(per_asset=rows, pooled=_statistics(labels, logits), macro=macro,
                                     macro_assets=included, macro_denominators={m: len(a) for m, a in included.items()})
    return report


def _receipt(output_dir, identity, tasks, table, metrics):
    return dict(status="PASS", identity=identity, tasks=list(tasks), rows=len(table),
                valid_rows={head: metrics["tasks"][head]["pooled"]["n"] for head in tasks},
                sha256={name: _digest(output_dir / name) for name in ("predictions.parquet", "metrics.json")})


def _saved_table(directory, identity, tasks):
    table = pq.ParquetFile(directory / "predictions.parquet").read()
    metadata = table.schema.metadata or {}
    if (metadata.get(b"identity") != _json(identity).encode() or
            metadata.get(b"tasks") != _json(list(tasks)).encode()):
        raise ValueError("persisted predictions differ from requested fit identity")
    return table


def verify_predictions(output_dir, expected, tasks, *, identity, assets):
    """Check persisted keys, effective labels/masks, logits, probabilities, metrics and checksums."""
    directory = Path(output_dir)
    tasks, assets = tuple(tasks), tuple(assets)
    reference, _ = _reference(expected, tasks, identity, assets)
    table = _saved_table(directory, identity, tasks)
    names = list(reference.column_names)
    for head in tasks:
        names.extend((head + "_logit", head + "_probability"))
    if table.column_names != names or not table.select(reference.column_names).equals(reference, check_metadata=False):
        raise ValueError("published keys, source rows or task labels differ from frozen OOS membership")
    for head in tasks:
        logit = table[head + "_logit"]
        if logit.null_count or logit.type != pa.float32() or not np.isfinite(logit.to_numpy()).all():
            raise ValueError("invalid persisted FP32 logit")
        probability = table[head + "_probability"]
        if (probability.null_count or probability.type != pa.float64() or
                not np.array_equal(_probability(logit.to_numpy().astype(np.float64)), probability.to_numpy())):
            raise ValueError("invalid persisted sigmoid probability")
    metrics = _metrics(table, tasks, assets)
    if json.loads((directory / "metrics.json").read_text()) != metrics:
        raise ValueError("saved evaluation differs from recomputed OOS metrics")
    receipt = _receipt(directory, identity, tasks, table, metrics)
    if json.loads((directory / "prediction_receipt.json").read_text()) != receipt:
        raise ValueError("prediction receipt differs from verified file checksums or counts")
    return receipt


def write_predictions(output_dir, expected, tasks, batches, *, identity, assets):
    """Join model outputs to expected test keys and atomically publish a complete fit.

    batches yields (Arrow metadata, logits) in arbitrary batch/order, taken from
    the actual model input rows; logits columns follow model.tasks. The shared
    model's second head may be unscored on a row. Its raw output is preserved,
    and the effective validity mask governs every metric and paired comparison.
    """
    directory = Path(output_dir)
    tasks, assets = tuple(tasks), tuple(assets)
    reference, keys = _reference(expected, tasks, identity, assets)
    if directory.exists():
        return verify_predictions(directory, expected, tasks, identity=identity, assets=assets)
    target = {key: i for i, key in enumerate(keys)}
    expected_time = reference["decision_time"].to_numpy()
    seen = np.zeros(len(keys), dtype=bool)
    values = np.empty((len(keys), len(tasks)), dtype=np.float32)
    for metadata, logits in batches:
        if hasattr(logits, "detach"):
            logits = logits.detach().cpu().numpy()
        logits = np.asarray(logits)
        if logits.dtype != np.float32 or logits.shape != (len(metadata), len(tasks)) or not np.all(np.isfinite(logits)):
            raise ValueError("non-finite, non-FP32 or mis-shaped OOS logits")
        try:
            dest = np.array([target[key] for key in _keys(metadata)], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"unexpected OOS key {exc}") from exc
        if (len(np.unique(dest)) != len(dest) or np.any(seen[dest]) or
                not np.array_equal(expected_time[dest], metadata["decision_time"].to_numpy())):
            raise ValueError("duplicate OOS key or mismatched decision time")
        values[dest] = logits
        seen[dest] = True
    if not seen.all():
        raise ValueError(f"missing {int((~seen).sum())} expected OOS predictions")
    table = reference
    for column, head in enumerate(tasks):
        logit = values[:, column]
        table = table.append_column(head + "_logit", pa.array(logit))
        table = table.append_column(head + "_probability", pa.array(_probability(logit.astype(np.float64))))
    table = table.replace_schema_metadata({b"identity": _json(identity).encode(), b"tasks": _json(list(tasks)).encode()})
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix=".oos-") as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        pq.write_table(table, stage / "predictions.parquet", compression="zstd", row_group_size=32768)
        metrics = _metrics(table, tasks, assets)
        (stage / "metrics.json").write_text(_json(metrics))
        receipt = _receipt(stage, identity, tasks, table, metrics)
        (stage / "prediction_receipt.json").write_text(_json(receipt))
        verify_predictions(stage, expected, tasks, identity=identity, assets=assets)
        os.rename(stage, directory)
    return receipt


def verify_paired_predictions(shared_dir, independent_dir, task):
    """Verify identical task-valid OOS keys, timestamps and labels across the two fit artifacts."""
    if task not in ("long", "short"):
        raise ValueError("unknown paired head")
    paired = []
    provenance = []
    for directory, tasks in ((Path(shared_dir), ("long", "short")), (Path(independent_dir), (task,))):
        receipt = json.loads((directory / "prediction_receipt.json").read_text())
        if receipt["status"] != "PASS" or receipt["tasks"] != list(tasks):
            raise ValueError("unexpected paired condition or incomplete prediction receipt")
        if _digest(directory / "predictions.parquet") != receipt["sha256"]["predictions.parquet"]:
            raise ValueError("paired prediction file checksum mismatch")
        identity = receipt["identity"]
        provenance.append((identity["dib_config"], identity["split"]))
        table = _saved_table(directory, identity, tasks)
        fields = list(KEY) + ["decision_time", "group", task + "_label"]
        data = table.filter(table[task + "_valid"]).select(fields).replace_schema_metadata(None)
        paired.append(data.sort_by([(k, "ascending") for k in KEY]))
    if (provenance[0] != provenance[1] or len(set(_keys(paired[0]))) != len(paired[0]) or
            not paired[0].equals(paired[1], check_metadata=False)):
        raise ValueError("shared/independent task-valid OOS keys, labels or fold differ")
    return dict(status="PASS", task=task, rows=len(paired[0]))
