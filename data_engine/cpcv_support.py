"""Support accounting for one CPCV configuration at a time. Holdout outcomes stay sealed."""

import csv
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

import numpy as np


TASKS = ("long", "short")
ROLES = ("train", "test")
COHORTS = ("development", "train", "test")


def _count(mask):
    return int(np.count_nonzero(mask))


def _counts_for_head(row, cohort, task, valid, labels):
    key = f"{cohort}_{task}_"
    n = _count(valid)
    positive = _count(valid & (labels == 1))
    negative = _count(valid & (labels == 0))
    if positive + negative != n:
        raise ValueError(f"{cohort} {task} valid mask selects an absent or nonbinary label")
    row.update({key+"valid": n, key+"positive": positive, key+"negative": negative})


def _class_support(positive, negative):
    if positive + negative == 0:
        return "no_valid"
    if positive == 0:
        return "no_positives"
    if negative == 0:
        return "no_negatives"
    return "both_classes"


def _rates(row):
    for cohort in COHORTS:
        for task in TASKS:
            key = f"{cohort}_{task}_"
            n, positive, negative = (row[key+field] for field in ("valid", "positive", "negative"))
            row[key+"prevalence"] = positive / n if n else None
            row[key+"class_support"] = _class_support(positive, negative)


def count_cell(asset, config, split_id, group, role, *, complete, long_label=None,
               short_label=None, long_valid=None, short_valid=None, long_censored=None,
               short_censored=None, purged=None, embargoed=None, train=None, test=None):
    """Count one stream/group. All arrays are aligned and sliced to this cell.

    complete means the 96-close input is available with clean history. source_valid
    counts the published masks; censored marks previously valid heads ending at
    or beyond holdout. Both purge reasons apply independently to eligible training
    candidates. Holdout has one cell per asset/config with only structural counts.
    """
    window = np.asarray(complete, dtype=bool)
    if window.ndim != 1:
        raise ValueError("complete must be one-dimensional")
    if role not in (*ROLES, "holdout"):
        raise ValueError("invalid cell role")
    n = len(window)
    row = dict(dib_config=config, split=split_id, group=group, asset=asset, role=role,
               candidates=n, complete_windows=_count(window),
               incomplete_windows=n-_count(window), holdout_excluded=n if role == "holdout" else 0)
    if role == "holdout":
        return row

    def vector(value, dtype=None):
        a = np.asarray(value, dtype=dtype)
        if a.shape != (n,):
            raise ValueError("support input shape differs from candidate count")
        return a

    train, test, purge, embargo = (vector(a, bool) for a in (train, test, purged, embargoed))
    effective = {}
    source_any = np.zeros(n, dtype=bool)
    for task, source, crossing, labels in ((TASKS[0], long_valid, long_censored, long_label),
                                           (TASKS[1], short_valid, short_censored, short_label)):
        source, crossing, labels = vector(source, bool), vector(crossing, bool), vector(labels)
        if np.any(crossing & ~source):
            raise ValueError("holdout censor requested for an already invalid source head")
        valid = source & ~crossing
        source_any |= source
        effective[task] = valid
        row[task+"_source_valid"] = _count(source)
        row[task+"_holdout_censored"] = _count(crossing)
        _counts_for_head(row, "development", task, valid, labels)
        _counts_for_head(row, "train", task, train & valid, labels)
        _counts_for_head(row, "test", task, test & valid, labels)

    both = effective["long"] & effective["short"]
    any_valid = effective["long"] | effective["short"]
    eligible = window & any_valid
    if role == "train":
        if (np.any(test) or np.any((purge | embargo) & ~eligible)
                or not np.array_equal(train, eligible & ~(purge | embargo))):
            raise ValueError("training cell fails support conservation")
    elif (np.any(train | purge | embargo) or not np.array_equal(test, eligible)):
        raise ValueError("test cell fails support conservation")
    row.update(neither_source_valid=n-_count(source_any),
               fully_censored_at_holdout=_count(source_any & ~any_valid),
               neither_development_valid=n-_count(any_valid), one_development_valid=_count(any_valid ^ both),
               both_development_valid=_count(both), eligible_before_split_filters=_count(eligible),
               eligible_train_before_filters=_count(eligible) if role == "train" else 0,
               eligible_test_before_filters=_count(eligible) if role == "test" else 0,
               label_purged=_count(purge), input_embargoed=_count(embargo),
               both_purged_and_embargoed=_count(purge & embargo), embargo_only=_count(embargo & ~purge),
               excluded_by_either=_count(purge | embargo), final_train=_count(train), final_test=_count(test))
    _rates(row)
    return row


def _write_csv(path, rows):
    # Holdout rows have no outcome fields. Preserve truthful blanks in their columns.
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _cell_ranks(rows):
    """Within the same config/fold/role rank each cell by actual minority support, ties first."""
    for role in ROLES:
        selected = [row for row in rows if row["role"] == role]
        for task in TASKS:
            key = f"{role}_{task}_"
            supported = []
            for row in selected:
                row[task+"_minority_support_rank"] = None
                if row[key+"valid"]:
                    minority = min(row[key+"positive"], row[key+"negative"])
                    supported.append((minority, row))
            previous = None
            for i, (size, row) in enumerate(sorted(supported, key=lambda item: item[0])):
                if size != previous:
                    rank, previous = i + 1, size
                row[task+"_minority_support_rank"] = rank


def _pool(config, split, cells):
    """Summation across disjoint cells, followed by denominator-correct pooled rates."""
    pooled = dict(dib_config=config, split=split)
    for key, value in cells[0].items():
        if key == "group" or key == "split" or key.endswith("_rank"):
            continue
        if isinstance(value, int):
            pooled[key] = sum(cell[key] for cell in cells)
    _rates(pooled)
    pooled["empty_asset_group_cells"] = sum(cell["candidates"] == 0 for cell in cells)
    for role in ROLES:
        selected = [cell for cell in cells if cell["role"] == role]
        pooled[role+"_cells_without_final_samples"] = sum(not cell["final_"+role] for cell in selected)
        for task in TASKS:
            key = f"{role}_{task}_"
            support = [min(cell[key+"positive"], cell[key+"negative"]) for cell in selected if cell[key+"valid"]]
            pooled[key+"minority_cell_min"] = min(support, default=None)
            pooled[key+"minority_cell_median"] = median(support) if support else None
            pooled[key+"single_class_cells"] = sum(v == 0 for v in support)
    return pooled


def _summary(config, folds, holdout):
    # The development set is visited once per fold. Count candidates and head
    # masks only once when describing the configuration.
    row = dict(dib_config=config, splits=len(folds), holdout_excluded=sum(c["candidates"] for c in holdout),
               holdout_complete_windows=sum(c["complete_windows"] for c in holdout))
    once = ("candidates", "complete_windows", "incomplete_windows", "neither_source_valid",
            "long_holdout_censored", "short_holdout_censored", "fully_censored_at_holdout",
            "neither_development_valid", "one_development_valid", "both_development_valid",
            "eligible_before_split_filters", "empty_asset_group_cells")
    once += tuple(f"development_{head}_{stat}" for head in TASKS for stat in
                  ("valid", "positive", "negative", "prevalence"))
    for field in once:
        if any(fold[field] != folds[0][field] for fold in folds):
            raise ValueError(f"{config}: development support varies between partitions: {field}")
        row[field] = folds[0][field]
    for field in ("final_train", "final_test", "label_purged", "input_embargoed",
                  "both_purged_and_embargoed", "excluded_by_either"):
        sizes = [f[field] for f in folds]
        row.update({field+"_min": min(sizes), field+"_median": median(sizes), field+"_max": max(sizes)})
    for task in TASKS:
        for role in ROLES:
            row[f"{role}_{task}_folds_without_both_classes"] = sum(
                f[f"{role}_{task}_class_support"] != "both_classes" for f in folds)
    return row


def _utc(timestamp_ms):
    return (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(milliseconds=int(timestamp_ms))).isoformat(
        timespec="milliseconds").replace("+00:00", "Z")


def _report(summaries, folds, boundaries):
    lines = ["# CPCV support report", ""]
    if boundaries is not None:
        lines.extend([f"The final chronological holdout begins at **{_utc(boundaries[-1])}**.", "",
                      "| Group | UTC start (inclusive) | UTC end (exclusive) |", "|---|---|---|"])
        lines.extend(f"| G{g+1} | {_utc(start)} | {_utc(end)} |"
                     for g, (start, end) in enumerate(zip(boundaries, boundaries[1:])))
    lines.extend(["", "## Development and holdout coverage", "",
                  "| DIB | Development candidates | Clean 96-close windows | Eligible before split filters | "
                  "Holdout decisions | Long / Short censored at cutoff |",
                  "|---|---:|---:|---:|---:|---:|"])
    for row in summaries:
        lines.append(f"| {row['dib_config']} | {row['candidates']:,} | {row['complete_windows']:,} | "
                     f"{row['eligible_before_split_filters']:,} | {row['holdout_excluded']:,} | "
                     f"{row['long_holdout_censored']:,} / {row['short_holdout_censored']:,} |")
    lines.extend(["", "## Pooled support by split", "",
                  "Train and test counts include every retained decision with at least one valid head. Each head's "
                  "class counts use its own mask. The two exclusion columns count independent checks, so the same "
                  "training candidate can appear in both. The overlap column counts these candidates.", "",
                  "| DIB | Split | Train | Test | Event purge | Window embargo | Overlap | "
                  "Train Long + / − | Train Short + / − | Test Long + / − | Test Short + / − |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in folds:
        counts = [f"{row[f'{role}_{head}_positive']:,} / {row[f'{role}_{head}_negative']:,}"
                  for role in ROLES for head in TASKS]
        lines.append(f"| {row['dib_config']} | {row['split']} | {row['final_train']:,} | {row['final_test']:,} | "
                     f"{row['label_purged']:,} | {row['input_embargoed']:,} | {row['both_purged_and_embargoed']:,} | "
                     + " | ".join(counts) + " |")
    lines.extend(["", "## Sparse or non-estimable support", "",
                  "| DIB | Empty development asset/group cells | Training splits lacking both classes (Long / Short) | "
                  "Test splits lacking both classes (Long / Short) |", "|---|---:|---:|---:|"])
    for row in summaries:
        lines.append(f"| {row['dib_config']} | {row['empty_asset_group_cells']} | "
                     f"{row['train_long_folds_without_both_classes']} / {row['train_short_folds_without_both_classes']} | "
                     f"{row['test_long_folds_without_both_classes']} / {row['test_short_folds_without_both_classes']} |")
    lines.extend(["", "For each task a zero-valid training cohort supplies no task gradient. A one-class "
                  "training cohort lacks direct evidence for class discrimination. Zero-valid test cohorts "
                  "have undefined task performance, and AUROC requires both classes. Other metrics can remain "
                  "defined with a single observed class. These support flags retain every scheduled split.",
                  "", "Cell minority-support ranks order the cells with valid task labels by the smaller of their "
                  "positive and negative counts, within each configuration, split and role. Ties receive the same "
                  "rank. The fold table also records the minimum and median minority support. No sample-count "
                  "threshold changes eligibility.", "",
                  "Development head prevalence uses valid pre-holdout outcomes. Holdout rows expose structural "
                  "coverage only. The same development decisions recur across splits and related DIB configurations "
                  "can sample the same market history.", "",
                  "- [Asset and group counts](support_cells.csv)", "- [Pooled fold counts](support_folds.csv)",
                  "- [Configuration summaries](support_by_config.csv)",
                  "- [Split membership, frozen inputs and checksums](manifest.json)"])
    return "\n".join(lines) + "\n"


def write_support(directory, rows, *, boundaries=None):
    """Write deterministic reports within the caller's private publication staging directory."""
    directory = Path(directory)
    by_fold, holdouts = defaultdict(list), defaultdict(list)
    seen = set()
    data = sorted(rows, key=lambda r: (r["dib_config"], r["split"] is None, r["split"] or "",
                                       r["group"], r["asset"]))
    for cell in data:
        key = tuple(cell[k] for k in ("dib_config", "split", "group", "asset"))
        if key in seen:
            raise ValueError(f"duplicate support cell {key}")
        seen.add(key)
        if cell["role"] == "holdout":
            holdouts[cell["dib_config"]].append(cell)
        else:
            by_fold[(cell["dib_config"], cell["split"])].append(cell)
    folds_by_config = defaultdict(list)
    for (config, split), cells in by_fold.items():
        _cell_ranks(cells)
        fold = _pool(config, split, cells)
        fold["holdout_excluded"] = sum(c["candidates"] for c in holdouts.get(config, ()))
        folds_by_config[config].append(fold)
    if not folds_by_config or set(holdouts) != set(folds_by_config):
        raise ValueError("some CPCV configurations lack development or holdout support records")
    folds = [row for rows_in_config in folds_by_config.values() for row in rows_in_config]
    summaries = [_summary(config, rows_in_config, holdouts[config]) for config, rows_in_config in folds_by_config.items()]
    for name, records in (("support_cells.csv", data), ("support_folds.csv", folds),
                          ("support_by_config.csv", summaries)):
        _write_csv(directory/name, records)
    (directory/"REPORT.md").write_text(_report(summaries, folds, boundaries), encoding="utf-8")
    return dict(cells="support_cells.csv", folds="support_folds.csv", configurations="support_by_config.csv",
                report="REPORT.md")
