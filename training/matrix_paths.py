"""Reconstruct the seven prescribed OOS paths and score all 420 final checkpoints."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data_engine.cpcv import _development, _read_manifest, path_membership
from training.predictions import KEY, METRICS, _digest, _json, _metrics, _probability, _saved_table


HEADS = ("long", "short")
CONDITIONS = {"shared": HEADS, "long": ("long",), "short": ("short",)}
ORDER = [(name, "ascending") for name in ("decision_time", "asset", "decision_bar_index")]
BASE = list(KEY) + ["decision_time", "group"]
CONFIG_ORDER = ("fixed5k", "fixed10k", "fixed20k", "fixed28k", "dynema28k")
CPCV = Path("data/cpcv/approved-v2-holdout-20251001")
PRIMARY = Path("runs/primary-v1")
QUALIFIED_PROTOCOL = "409a2e047fc308c334521de0fd9a486c7f620dab46f8f591f9298eaf487b8f4d"


def _read(path):
    return json.loads(path.read_bytes())


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _fold_inputs(directories, cfg, manifest_sha):
    """Bind every source file to the passing fit that produced it."""
    records = {}
    for (split, condition), directory in directories.items():
        receipt = _read(directory / "completion.json")
        oos = _read(directory / "oos" / "prediction_receipt.json")
        fit = _read(directory / "fit.json")
        identity = oos["identity"]
        match = dict(
            dib_config=cfg,
            split=split,
            condition=condition,
            manifest_sha256=manifest_sha,
            protocol_sha256=QUALIFIED_PROTOCOL,
        )
        match["fit_hash"] = hashlib.sha256(_json(match).encode()).hexdigest()
        _require(
            receipt["status"] == oos["status"] == "PASS"
            and receipt["oos"] == oos
            and oos["tasks"] == list(CONDITIONS[condition])
            and all(fit[k] == identity[k] == receipt[k] == val for k, val in match.items())
            and identity["checkpoint_sha256"]
            == receipt["checkpoint_sha256"]
            == _digest(directory / "last.pt"),
            f"unverified input fit {cfg}/{split}/{condition}",
        )
        for filename, digest in oos["sha256"].items():
            _require(
                filename in ("predictions.parquet", "metrics.json")
                and _digest(directory / "oos" / filename) == digest,
                f"unverified OOS file {directory}/{filename}",
            )
        _require(set(oos["sha256"]) == {"predictions.parquet", "metrics.json"}, "missing OOS digests")
        records[(split, condition)] = oos
    return records


def _fold_table(directory, receipt, condition, assets):
    """Check saved scores against the published logits in the original row order."""
    tasks, identity = CONDITIONS[condition], receipt["identity"]
    table = _saved_table(directory / "oos", identity, tasks)
    _require(
        len(table) == receipt["rows"]
        and all(
            not table[c].null_count and (not len(table) or pc.all(pc.equal(table[c], identity[c])).as_py())
            for c in ("condition", "split", "dib_config")
        ),
        "OOS row identity differs from source fit",
    )
    for head in tasks:
        valid, label, logit, p = (
            table[head + "_" + name] for name in ("valid", "label", "logit", "probability")
        )
        x = logit.to_numpy()
        _require(
            not valid.null_count
            and valid.type == pa.bool_()
            and label.type == pa.int8()
            and np.array_equal(valid.to_numpy(), pc.is_valid(label).to_numpy())
            and np.all(np.isin(pc.drop_null(label).to_numpy(), (0, 1)))
            and not logit.null_count
            and x.dtype == np.float32
            and np.isfinite(x).all()
            and not p.null_count
            and p.type == pa.float64()
            and np.array_equal(p.to_numpy(), _probability(x.astype(np.float64))),
            "invalid fold labels, masks, logits or probabilities",
        )
    metrics = _read(directory / "oos" / "metrics.json")

    # AP uses a BLAS dot product. Thread counts can change the FP64 reduction
    # order by a few ulps; compare support/identity exactly and keep the original
    # checksummed fold scores in the report.
    def same_scores(saved, recomputed):
        if isinstance(recomputed, dict):
            return isinstance(saved, dict) and saved.keys() == recomputed.keys() and all(
                same_scores(saved[k], value) for k, value in recomputed.items()
            )
        if isinstance(recomputed, float):
            return isinstance(saved, float) and math.isclose(saved, recomputed, rel_tol=1e-13, abs_tol=1e-15)
        return saved == recomputed

    _require(
        same_scores(metrics, _metrics(table, tasks, assets))
        and all(receipt["valid_rows"][head] == metrics["tasks"][head]["pooled"]["n"] for head in tasks),
        "published fold metrics differ from scoring the final logits",
    )
    return table.replace_schema_metadata(None), metrics


def _score_rows(cfg, unit, name, condition, metrics):
    rows = []
    for task, data in metrics["tasks"].items():
        common = dict(dib_config=cfg, unit=unit, membership=name, condition=condition, head=task)
        for asset, statistics in data["per_asset"].items():
            rows.append(dict(common, scope="asset", asset=asset, **statistics))
        rows.append(dict(common, scope="pooled", asset="", **data["pooled"]))
        macro = dict(common, scope="macro", asset="", **data["macro"])
        for metric in METRICS:
            macro[metric + "_denominator"] = data["macro_denominators"][metric]
            macro[metric + "_assets"] = "|".join(data["macro_assets"][metric])
        rows.append(macro)
    return rows


def _comparisons(scores):
    """Generate signed paired deltas for each head on identical OOS observations."""
    keys = ("dib_config", "unit", "membership", "head", "scope", "asset")
    groups = {}
    for row in scores:
        pair = groups.setdefault(tuple(row[k] for k in keys), {})
        _require(row["condition"] not in pair, "duplicate metric row")
        pair[row["condition"]] = row
    result = []
    for name, pair in groups.items():
        row = dict(zip(keys, name))
        _require(set(pair) == {"shared", row["head"]}, "missing comparison partner")
        shared, independent = pair["shared"], pair[row["head"]]
        same = ["prevalence"] + (
            ["n", "positive", "negative", "class_support"]
            if row["scope"] != "macro"
            else [m + s for m in METRICS for s in ("_denominator", "_assets")]
        )
        for field in same:
            _require(shared[field] == independent[field], f"paired support differs: {name}/{field}")
            row[field] = shared[field]
        for metric in ("average_precision", "log_loss", "brier"):
            a, b = shared[metric], independent[metric]
            _require((a is None) == (b is None), "comparison metric differs in estimability")
            row["shared_" + metric], row["independent_" + metric] = a, b
            row["delta_" + metric] = a - b if a is not None else None
        result.append(row)
    return result


def _score_view(path, tasks, model):
    table = path.select(["asset"] + [h + "_" + k for h in tasks for k in ("valid", "label")])
    for h in tasks:
        table = table.append_column(h + "_logit", path[f"{model}_{h}_logit"])
    return table


def _route(expected, labels, folds):
    """Reorder the four folds by chronology, then prove the designated fold for every key."""
    shared = pa.concat_tables(folds["shared"]).sort_by(ORDER)
    masks = [h + "_valid" for h in HEADS]
    target_fields = [h + "_label" for h in HEADS]
    _require(
        shared.select(BASE + masks).equals(expected.select(BASE + masks), check_metadata=False)
        and shared["split"].equals(expected["oos_split"])
        and shared.select(BASE + target_fields).equals(
            labels.select(BASE + target_fields), check_metadata=False
        ),
        "shared path differs from the expected keys, designated split, masks or development labels",
    )
    path = expected.select(BASE + ["oos_split"] + masks).replace_schema_metadata(None)
    for h in HEADS:
        path = path.append_column(h + "_label", shared[h + "_label"])
        single = pa.concat_tables(folds[h]).sort_by(ORDER)
        kept = shared[h + "_valid"]
        columns = BASE + ["split", h + "_valid", h + "_label"]
        _require(
            single.select(columns).equals(shared.select(columns).filter(kept), check_metadata=False),
            "independent path differs from the matched shared task, split, keys or effective labels",
        )
        mask = kept.to_numpy()
        for suffix in ("logit", "probability"):
            field = h + "_" + suffix
            path = path.append_column("shared_" + field, shared[field])
            scores = single[field].to_numpy()
            expanded = np.zeros(len(shared), dtype=scores.dtype)
            expanded[mask] = scores
            path = path.append_column(
                "independent_" + field, pa.array(expanded, mask=~mask, type=single[field].type)
            )
    return path


def _files(folder, *exclude):
    return {p.name: _digest(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name not in exclude}


def _published(folder, header):
    if not folder.exists():
        return False
    receipt = _read(folder / "summary.json")
    _require(
        all(receipt[k] == v for k, v in header.items())
        and _files(folder, "summary.json", "summary.sha256") == receipt["files"]
        and _digest(folder / "summary.json") == (folder / "summary.sha256").read_text().strip(),
        f"existing path results differ from their frozen inputs: {folder}",
    )
    return True


def _finish(stage, target, summary):
    summary.update(files=_files(stage))
    (stage / "summary.json").write_text(_json(summary), encoding="utf8")
    (stage / "summary.sha256").write_text(_digest(stage / "summary.json") + "\n", encoding="ascii")
    os.rename(stage, target)


def _configuration(root, cpcv_root, cfg, fit_dir, manifest, manifest_sha):
    splits = [s["id"] for s in manifest["splits"]]
    names = [f"P{n}" for n in range(1, 8)]
    routes = {name: manifest["paths"][name] for name in names}
    _require(
        len(splits) == 28
        and sorted(pair for pairs in routes.values() for pair in pairs) == sorted(splits)
        and all(len(pairs) == 4 for pairs in routes.values()),
        "invalid seven-path pair partition",
    )
    assets = sorted(r["asset"] for r in manifest["sources"] if r["dib_config"] == cfg)
    directories = {(p, cond): Path(fit_dir(cfg, p, cond)) for p in splits for cond in CONDITIONS}
    sources = _fold_inputs(directories, cfg, manifest_sha)
    header = dict(
        status="PASS",
        dib_config=cfg,
        manifest_sha256=manifest_sha,
        protocol_sha256=QUALIFIED_PROTOCOL,
        paths=routes,
        assets=assets,
        fits={
            split + "/" + cond: dict(receipt["identity"], sha256=receipt["sha256"], rows=receipt["rows"])
            for (split, cond), receipt in sources.items()
        },
    )
    destination = root / "paths" / cfg
    destination.parent.mkdir(parents=True, exist_ok=True)
    if _published(destination, header):
        return _read(destination / "summary.json")
    dev = _development(cpcv_root, cfg, HEADS)
    labels = dev.filter(dev["complete_window"]).select(BASE + [h + "_label" for h in HEADS]).sort_by(ORDER)
    del dev
    # For each single-asset stream, decision order breaks equal UTC timestamps.
    for asset in assets:
        ids = labels.filter(pc.equal(labels["asset"], asset))["decision_bar_index"].to_numpy()
        _require(np.all(np.diff(ids) > 0), "duplicate or unordered development decision bar index")
    fold_scores, path_scores, support = [], [], {}
    with TemporaryDirectory(dir=destination.parent, prefix=".paths-") as temp:
        stage = Path(temp) / cfg
        stage.mkdir()
        for number, name in enumerate(names, 1):
            expected = path_membership(cpcv_root, cfg, number, tasks=HEADS)
            tables = {c: [] for c in CONDITIONS}
            for split in routes[name]:
                for cond in CONDITIONS:
                    key = (split, cond)
                    table, metrics = _fold_table(directories[key], sources[key], cond, assets)
                    tables[cond].append(table)
                    fold_scores.extend(_score_rows(cfg, "fold", split, cond, metrics))
            path = _route(expected, labels, tables)
            del tables
            out = stage / (name + ".parquet")
            metadata = {
                b"cpcv_manifest_sha256": manifest_sha.encode(),
                b"path": name.encode(),
                b"dib_config": cfg.encode(),
            }
            path = path.replace_schema_metadata(metadata)
            pq.write_table(path, out, compression="zstd", row_group_size=65536)
            stored = pq.ParquetFile(out).read()
            _require(
                stored.equals(path, check_metadata=True), "persisted path scores differ from routed rows"
            )
            del path
            support[name] = dict(
                rows=len(stored),
                **{h + "_valid": int(pc.sum(stored[h + "_valid"]).as_py() or 0) for h in HEADS},
            )
            for cond, tasks in CONDITIONS.items():
                view = _score_view(stored, tasks, "shared" if cond == "shared" else "independent")
                path_scores.extend(_score_rows(cfg, "path", name, cond, _metrics(view, tasks, assets)))
            del stored, view, table
        _write_csv(stage / "fold_metrics.csv", fold_scores)
        _write_csv(stage / "path_metrics.csv", path_scores)
        _write_csv(stage / "comparisons.csv", _comparisons(fold_scores + path_scores))
        _finish(stage, destination, dict(header, path_support=support))
    return _read(destination / "summary.json")


def _report(root, configs, manifest_sha, receipts):
    folder = root / "paths" / "report"
    header = dict(
        status="PASS",
        manifest_sha256=manifest_sha,
        configuration_reports={cfg: _digest(root / "paths" / cfg / "summary.json") for cfg in configs},
    )
    if _published(folder, header):
        return _read(folder / "summary.json")
    with TemporaryDirectory(dir=folder.parent, prefix=".report-") as temp:
        stage = Path(temp) / "report"
        stage.mkdir()
        for filename in ("fold_metrics.csv", "path_metrics.csv", "comparisons.csv"):
            rows = []
            for cfg in configs:
                with (root / "paths" / cfg / filename).open(encoding="utf8", newline="") as f:
                    rows.extend(csv.DictReader(f))
            _write_csv(stage / filename, rows)
        with (stage / "comparisons.csv").open(encoding="utf8", newline="") as f:
            path_macro = [r for r in csv.DictReader(f) if r["unit"] == "path" and r["scope"] == "macro"]
        summary = []
        for cfg in configs:
            for h in HEADS:
                rows = [r for r in path_macro if r["dib_config"] == cfg and r["head"] == h]
                _require(len(rows) == 7, "incomplete path statistics")
                series = {
                    k: [float(r[k]) for r in rows if r[k] != ""]
                    for k in (
                        "shared_average_precision",
                        "independent_average_precision",
                        "delta_average_precision",
                    )
                }
                stat = dict(
                    dib_config=cfg,
                    head=h,
                    paths=len(rows),
                    defined_paths=len(series["delta_average_precision"]),
                )
                for k, vals in series.items():
                    stat[k + "_median"] = median(vals) if vals else None
                    stat[k + "_min"] = min(vals, default=None)
                    stat[k + "_max"] = max(vals, default=None)
                summary.append(stat)
        _write_csv(stage / "path_ap_summary.csv", summary)
        fit_count = sum(len(r["fits"]) for r in receipts.values())
        lines = [
            "# Primary CPCV predictive results",
            "",
            f"All {fit_count} model fits contributed to the prescribed seven OOS paths in each DIB configuration. "
            "Each eligible development decision gets its final-checkpoint prediction from its designated fold in each path.",
            "",
            "| DIB configuration | Head | Median shared macro AP | Median independent macro AP | Median paired difference | Range of paired differences |",
            "|---|---|---:|---:|---:|",
        ]

        def fmt(x):
            return f"{x:.6f}" if x is not None else "—"

        for r in summary:
            values = [
                r["dib_config"],
                r["head"],
                fmt(r["shared_average_precision_median"]),
                fmt(r["independent_average_precision_median"]),
                fmt(r["delta_average_precision_median"]),
                fmt(r["delta_average_precision_min"]) + " to " + fmt(r["delta_average_precision_max"]),
            ]
            lines.append("| " + " | ".join(values) + " |")
        lines.extend(
            [
                "",
                "AP sums precision times each increase in recall at distinct score thresholds. "
                "Each asset with positive class support contributes equal weight to macro AP. "
                "The CSVs list contributing assets and denominators separately for each metric, as well as prevalence, log loss and Brier score.",
                "",
                "Signed differences are shared minus independent on matched task-valid keys. Higher AP and lower log loss and Brier favor a model. "
                "Paths repeatedly use the same decisions and overlapping fitted models. The path ranges are descriptive.",
                "",
                "[Fold metrics](fold_metrics.csv) · [Path metrics](path_metrics.csv) · "
                "[Paired comparisons](comparisons.csv) · [Seven-path AP summaries](path_ap_summary.csv)",
                "",
            ]
        )
        (stage / "REPORT.md").write_text("\n".join(lines), encoding="utf8")
        _finish(
            stage, folder, dict(header, fits=fit_count, path_files=len(configs) * 7, paired_path_ap=summary)
        )
    return _read(folder / "summary.json")


def write_paths(root, *, cpcv_root=CPCV, fit_dir=None, configs=None):
    """Verify and publish complete configurations. The all-configuration call publishes the combined report."""
    root, cpcv_root = Path(root), Path(cpcv_root)
    manifest = _read_manifest(cpcv_root)
    sha = _digest(cpcv_root / "manifest.json")
    plan = _read(root / "matrix.json")
    _require(
        plan["protocol_sha256"] == QUALIFIED_PROTOCOL and plan["manifest_sha256"] == sha,
        "matrix plan differs from the qualified protocol or supplied CPCV manifest",
    )
    roster = [c for c in CONFIG_ORDER if c in manifest["configs"]]
    _require(len(roster) == len(manifest["configs"]), "unexpected frozen configuration roster")
    selected = roster if configs is None else list(configs)
    _require(
        selected and len(selected) == len(set(selected)) and set(selected) <= set(roster),
        "invalid requested configurations",
    )
    if fit_dir is None:
        fit_dir = lambda cfg, split, condition: root / cfg / split / condition
    receipts = {cfg: _configuration(root, cpcv_root, cfg, fit_dir, manifest, sha) for cfg in selected}
    if set(selected) == set(roster):
        return _report(root, roster, sha, receipts)
    return dict(status="PASS", configurations=selected, path_files=len(selected) * 7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PRIMARY)
    parser.add_argument("--cpcv-root", type=Path, default=CPCV)
    parser.add_argument("--config", action="append", choices=CONFIG_ORDER)
    args = parser.parse_args()
    print(_json(write_paths(args.root, cpcv_root=args.cpcv_root, configs=args.config)))
