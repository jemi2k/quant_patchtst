"""Attest the exact completed matrix and publish its research and execution summary."""

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from statistics import median

from data_engine.cpcv_split import SPLITS
from data_engine.label_source import _sha256
from training.matrix_paths import CONFIG_ORDER, QUALIFIED_PROTOCOL
from training.qualify import CONDITIONS, MANIFEST_SHA, _atomic, _bytes


def _read(path):
    return json.loads(path.read_bytes())


def _rows(path):
    with path.open(newline="", encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def _require(value, message):
    if not value:
        raise ValueError(message)


def _key(record):
    return tuple(record[k] for k in ("dib_config", "split", "condition"))


def _verify_files(directory, hashes):
    for name, digest in hashes.items():
        _require(_sha256(directory/name) == digest, f"report input checksum differs: {directory/name}")


def _attempts(records, checkpoints):
    expected = set(checkpoints)
    terminal = {}
    modes = {}
    starts = {}
    failures, successes = [], set()
    times = []
    recovered = set()
    for row in records:
        key = _key(row)
        event, attempt = row["event"], row["attempt"]
        _require(key in expected and event in {"start", "pass", "adopt", "fail", "interrupted"},
                 "unknown fit or event in matrix attempt ledger")
        when = datetime.fromisoformat(row["utc"].replace("Z", "+00:00"))
        _require(when.utcoffset() is not None, "attempt time is missing UTC offset")
        times.append(when)
        if event == "start":
            _require(attempt not in starts and attempt not in terminal, "duplicate attempt start")
            starts[attempt] = key
            modes[attempt] = row.get("mode")
            if modes[attempt] == "resume":
                recovered.add(key)
            continue
        _require(attempt not in terminal and starts.get(attempt) == key and modes[attempt] == row.get("mode"),
                 "conflicting or orphan attempt outcome")
        terminal[attempt] = row
        if event in ("pass", "adopt"):
            _require(row["checkpoint_sha256"] == checkpoints[key], "ledger checkpoint does not match final fit")
            successes.add(key)
        else:
            failures.append(row)
    _require(successes == expected, "one or more fits have no passing ledger record")
    unclosed = {k:starts[k] for k in starts.keys() - terminal.keys()}
    elapsed = sum(float(r["elapsed_seconds"]) for r in terminal.values() if r.get("elapsed_seconds") is not None)
    return dict(events=len(records), starts=len(starts), terminal_events=dict(sorted(
        Counter(r["event"] for r in terminal.values()).items())), resumed_fits=len(recovered),
        fits_recovered_after_failure=len({_key(r) for r in failures} & successes),
        failed_or_interrupted_events=failures, starts_without_terminal_record=unclosed,
        summed_recorded_attempt_seconds=elapsed, first_event_utc=min(times).isoformat(),
        last_event_utc=max(times).isoformat(), calendar_span_seconds=(max(times)-min(times)).total_seconds())


def _distribution(values):
    return dict(min=min(values), median=median(values), max=max(values)) if values else None


def _weight_summary(asset_rows, epoch_rows):
    """Summarize per-asset coefficient deviations and effective sample sizes by task."""
    worst, partial = {}, {}
    ess, ess_fraction = defaultdict(list), defaultdict(list)
    for row in asset_rows:
        if not int(row["valid_visits"]):
            continue
        key = row["dib_config"], row["task"]
        deviation = float(row["weight_share_minus_plan"])
        context = {k:row[k] for k in ("asset", "condition", "split", "epoch")}
        if key not in worst or abs(deviation) > abs(worst[key]["difference"]):
            worst[key] = dict(context, planned=float(row["planned_weight_share"]),
                              realized=float(row["realized_weight_share"]), difference=deviation)
        if str(row["partial"]).lower() != "true" or not int(row["final_valid_rows"]):
            continue
        fraction = float(row["final_coefficient_fraction_of_asset_epoch"])
        if key not in partial or fraction > partial[key]["fraction"]:
            partial[key] = dict(context, fraction=fraction, rows=int(row["final_valid_rows"]),
                                batch_size=int(row["final_batch_size"]), final_share=float(row["final_weight_share"]))
    for row in epoch_rows:
        for head in ("long", "short"):
            if row.get(head+"_realized_ess"):
                key = row["dib_config"], head
                n = int(row[head+"_valid_visits"])
                actual = float(row[head+"_realized_ess"])
                ess[key].append(actual)
                ess_fraction[key].append(actual/n)
    return [dict(dib_config=cfg, head=head, worst_epoch_weight_deviation=worst[cfg,head],
                 largest_partial_fraction_of_asset_epoch=partial.get((cfg,head)),
                 realized_task_ess=_distribution(ess[cfg,head]),
                 realized_task_ess_over_valid_visits=_distribution(ess_fraction[cfg,head]))
            for cfg,head in sorted(worst)]


def _configuration_totals(rows):
    ints = ("fits", "optimizer_updates", "sample_visits", "epochs", "pcgrad_dual_updates", "pcgrad_conflicts",
            "peak_reserved_bytes", "peak_allocated_bytes", "final_bce_observed_epochs")
    return [dict(dib_config=r["dib_config"], **{k:int(r[k]) for k in ints},
                 **{k:float(r[k]) for k in ("wall_seconds", "gpu_seconds", "samples_per_gpu_second",
                                            "gradient_norm_min", "gradient_norm_max")}) for r in rows]


def _path_medians(rows):
    """Summarize matched paths, requiring the identical evaluation cohort in P1–P7."""
    index = defaultdict(dict)
    for row in rows:
        if row["unit"] == "path":
            key = tuple(row[k] for k in ("dib_config", "head", "scope", "asset"))
            slots = index[key]
            _require(row["membership"] not in slots, "duplicate path metric")
            slots[row["membership"]] = row
    results = []
    for key, paths in sorted(index.items()):
        _require(set(paths) == {f"P{i}" for i in range(1,8)}, "incomplete path median")
        out = dict(zip(("dib_config","head","scope","asset"), key), paths=7)
        for field in ("prevalence","n","positive","negative","class_support","average_precision_denominator",
                      "average_precision_assets","prevalence_denominator","prevalence_assets",
                      "log_loss_denominator","log_loss_assets","brier_denominator","brier_assets"):
            values = {r.get(field, "") for r in paths.values()}
            _require(len(values) == 1, "support differs between paths")
            out[field] = values.pop()
        for metric in ("average_precision","log_loss","brier"):
            for prefix in ("shared","independent","delta"):
                name = f"{prefix}_{metric}"
                observed = [float(r[name]) for r in paths.values() if r[name] != ""]
                _require(len(observed) in (0,7), "metric estimability differs between paths")
                out[name+"_median"] = median(observed) if observed else None
                if name == "delta_average_precision":
                    out["ap_defined_paths"] = len(observed)
                    out["shared_ap_wins"] = sum(d > 0 for d in observed)
                    out["ap_ties"] = sum(d == 0 for d in observed)
        results.append(out)
    return results


def _median_csv(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode()


def _fmt(num):
    return f"{num:.5f}" if num is not None else "—"


def _markdown(summary):
    attempts = summary["attempts"]
    lines = ["# Primary PatchTST experimental results", "",
             f"All {summary['fits']} fits passed. The five DIB configurations each have 28 CPCV splits, three model conditions and seven reconstructed OOS paths. The six qualified fits are included. The October 1, 2025 UTC holdout remained isolated.",
             "", "## Long and Short predictive results", "",
             "Each value below is a median across seven paths. AP is non-interpolated average precision. Assets with positives receive equal weight. Paired differences use the same task-valid decisions from each path.",
             "", "| DIB configuration | Head | Shared macro AP | Independent macro AP | Paired difference | Paired range |",
             "|---|---|---:|---:|---:|---:|"]
    for r in summary["paired_path_ap"]:
        lines.append("| " + " | ".join([r["dib_config"],r["head"],_fmt(r["shared_average_precision_median"]),
                     _fmt(r["independent_average_precision_median"]),_fmt(r["delta_average_precision_median"]),
                     f"{_fmt(r['delta_average_precision_min'])} to {_fmt(r['delta_average_precision_max'])}"]) + " |")
    lines.extend(["", "The fold and path CSVs include Long and Short results by asset, pooled results, equal-asset macro AP, prevalence, log loss, Brier score and contributing assets. The seven paths share decisions and training observations. Their ranges are descriptive. Performance after execution costs requires a separate trading evaluation.",
        "", "[Seven-path medians and shared AP win counts by asset, pooled and macro](path_medians.csv) · [Fold results](paths/report/fold_metrics.csv) · [Path results](paths/report/path_metrics.csv) · [Paired differences](paths/report/comparisons.csv) · [Path construction and score interpretation](paths/report/REPORT.md)",
        "", "## Training and execution", "",
        "| DIB configuration | Fits | Updates | Sample visits | GPU hours | Epoch wall hours | Peak reserved GiB | PCGrad conflicts / dual updates |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for r in summary["computing"]:
        lines.append(f"| {r['dib_config']} | {r['fits']} | {r['optimizer_updates']:,} | {r['sample_visits']:,} | "
                     f"{r['gpu_seconds']/3600:.2f} | {r['wall_seconds']/3600:.2f} | {r['peak_reserved_bytes']/2**30:.3f} | "
                     f"{r['pcgrad_conflicts']:,} / {r['pcgrad_dual_updates']:,} |")
    total = summary["totals"]
    lines.extend(["", f"The final checkpoints account for {total['optimizer_updates']:,} updates, {total['sample_visits']:,} visits and {total['gpu_seconds']/3600:.2f} timed GPU hours across {total['epochs']:,} completed epochs. "
                  f"The additional stage took {summary['stage_wall_seconds_through_report']/3600:.2f} wall-clock hours from the first matrix event to report issuance at {summary['report_utc']}. "
                  f"The fit ledger covered {attempts['calendar_span_seconds']/3600:.2f} hours of that interval. Original qualification runtime is included in the completed-epoch totals.",
                  "", f"The ledger contains {len(attempts['failed_or_interrupted_events'])} recorded failures or interruptions, {attempts['resumed_fits']} fits with resume attempts and "
                  f"{len(attempts['starts_without_terminal_record'])} attempt starts without a terminal record. Partial attempts can consume time outside the completed-epoch totals.",
                  "", "[Attempts](attempts.jsonl) · [Worker completion timestamp](progress.json) · [Configuration resource totals](weights/configurations.csv) · [Fit resources and stability](weights/fits.csv) · [Epoch losses and gradients](weights/epochs.csv)",
                  "", "## Realized asset weighting", "",
                  "A final minibatch receives an optimizer update even when it contains few observations. The table gives the largest absolute planned-to-realized epoch weight deviation, the most concentrated partial batch as a fraction of that asset’s epoch coefficient mass, and the median task effective sample size over epoch visits.",
                  "", "| DIB | Head | Largest epoch deviation (pp) | Asset | Largest partial fraction | Asset | Median ESS / valid visits |", "|---|---|---:|---|---:|---|---:|"])
    for r in summary["asset_weighting"]:
        worst = r["worst_epoch_weight_deviation"]
        p = r["largest_partial_fraction_of_asset_epoch"]
        fraction = f"{100*p['fraction']:.2f}%" if p else "—"
        lines.append(f"| {r['dib_config']} | {r['head']} | {100*worst['difference']:+.3f} | {worst['asset']} | "
                     f"{fraction} | {p['asset'] if p else '—'} | {100*r['realized_task_ess_over_valid_visits']['median']:.2f}% |")
    lines.extend(["", "Per-asset epoch rows report planned and realized coefficient shares, weighted BCE contributions and ESS. The original six runs retain measured epoch BCE totals and reconstructed final-batch coefficients. The other 414 have observed final-batch BCE. PCGrad and AdamW apply after the per-task loss coefficients.",
                  "", "[Asset and partial-batch diagnostics](weights/asset_epochs.csv) · [Per-fit audit inventory](weights/weights_manifest.json)",
                  "", "Each fit directory under `<configuration>/<split>/<condition>/` contains the final `last.pt`, `epochs.json`, `completion.json` and `oos/predictions.parquet`. The six original qualification fits are linked in place. Routed OOS predictions are in `paths/<configuration>/P1.parquet` through `P7.parquet`.",
                  "", "[Matrix protocol and source provenance](matrix.json) · [Machine-readable results and integrity digests](summary.json)", ""])
    return "\n".join(lines).encode()


def write_report(root):
    """Cross-bind matrix, path and audit receipts before publishing the completion attestation."""
    root = Path(root)
    files = ["matrix.json", "attempts.jsonl", "weights/weights_manifest.json", "paths/report/summary.json"]
    inputs = {name:_sha256(root/name) for name in files}
    matrix = _read(root/files[0])
    weights = _read(root/files[2])
    paths = _read(root/files[3])
    pairs = [f"G{i}-G{j}" for i,j in SPLITS]
    expected = {(c,p,t) for c in CONFIG_ORDER for p in pairs for t in CONDITIONS}
    _require(matrix["protocol_sha256"] == QUALIFIED_PROTOCOL and matrix["manifest_sha256"] == MANIFEST_SHA
             and paths["status"] == "PASS" and paths["manifest_sha256"] == MANIFEST_SHA
             and paths["fits"] == weights["fits"] == len(expected) == 420 and paths["path_files"] == 35,
             "matrix, path results or training reports refer to an incomplete or different study")
    _require(len(matrix["fits"]) == 420 and {_key(r) for r in matrix["fits"]} == expected and
             sum(r["adopted"] for r in matrix["fits"]) == 6 and
             matrix["holdout_start_utc"] == "2025-10-01T00:00:00.000Z", "unapproved roster or cutoff")
    _verify_files(root/"weights", weights["files"])
    _verify_files(root/"paths"/"report", paths["files"])
    checkpoints = {}
    for ref in weights["per_fit_audits"]:
        key = tuple(ref["fit"])
        _require(key in expected and key not in checkpoints, "duplicate or foreign audited fit")
        checkpoints[key] = None
        adir = root/"weights"/ref["directory"]
        _require(_sha256(adir/"receipt.json") == ref["receipt_sha256"], "fit audit changed")
        audit = _read(adir/"receipt.json")
        folder = root.joinpath(*key)
        _require(_sha256(folder/"completion.json") == audit["source"]["completion_sha256"], "completed fit changed")
        checkpoints[key] = audit["source"]["checkpoint_sha256"]
        _require(_key(audit["fit"]) == key and audit["fit"]["protocol_sha256"] == QUALIFIED_PROTOCOL and
                 audit["fit"]["manifest_sha256"] == MANIFEST_SHA, "foreign training audit")
    _require(set(checkpoints) == expected, "missing fit audit")
    _require(set(paths["configuration_reports"]) == set(CONFIG_ORDER), "missing DIB path report")
    for cfg in CONFIG_ORDER:
        folder = root/"paths"/cfg
        _require(_sha256(folder/"summary.json") == paths["configuration_reports"][cfg], "path report changed")
        config_report = _read(folder/"summary.json")
        _require(config_report["status"] == "PASS" and len(config_report["fits"]) == 84 and
                 set(config_report["fits"]) == {p+"/"+t for p in pairs for t in CONDITIONS} and
                 set(config_report["path_support"]) == {f"P{i}" for i in range(1,8)}, "incomplete path assembly")
        for split in pairs:
            pairing = _read(root/"pairing"/cfg/(split+".json"))
            for condition in CONDITIONS:
                source = config_report["fits"][split+"/"+condition]
                _require(source["checkpoint_sha256"] == checkpoints[cfg,split,condition], "different fit supplied to path and training report")
                if condition in ("long", "short"):
                    _require(pairing[condition] == dict(task=condition,status="PASS",rows=source["rows"]),
                             "incomplete paired OOS membership")
    attempts = _attempts([json.loads(line) for line in (root/"attempts.jsonl").read_text().splitlines()], checkpoints)
    computing = _configuration_totals(_rows(root/"weights"/"configurations.csv"))
    _require({r["dib_config"] for r in computing} == set(CONFIG_ORDER) and len(computing)==5 and
             all(r["fits"] == 84 and r["epochs"] == 84*12 for r in computing), "incomplete resource accounting")
    _require(sum(r["final_bce_observed_epochs"] for r in computing) == 414*12, "incomplete final-batch captures")
    weighting = _weight_summary(_rows(root/"weights"/"asset_epochs.csv"), _rows(root/"weights"/"epochs.csv"))
    result_keys = {(cfg,head) for cfg in CONFIG_ORDER for head in ("long","short")}
    path_scores = paths["paired_path_ap"]
    _require({(r["dib_config"], r["head"]) for r in weighting} == result_keys and
             {(r["dib_config"], r["head"]) for r in path_scores} == result_keys and len(path_scores)==10,
             "missing task-specific weighting or path outcomes")
    summary = dict(status="PASS", fits=len(expected), paths=35, qualification_fits=6, additional_completed_fits=414,
                   protocol_sha256=QUALIFIED_PROTOCOL, cpcv_manifest_sha256=MANIFEST_SHA, input_sha256=inputs,
                   attempts=attempts, computing=computing, paired_path_ap=path_scores, asset_weighting=weighting,
                   totals={k:sum(r[k] for r in computing) for k in ("optimizer_updates", "sample_visits", "epochs",
                                                                    "wall_seconds", "gpu_seconds")})
    table = _path_medians(_rows(root/"paths"/"report"/"comparisons.csv"))
    roster = {cfg:{r["asset"] for r in matrix["inputs"] if r["dib_config"] == cfg} for cfg in CONFIG_ORDER}
    expected_scopes = {(cfg,h,s,a) for cfg,assets in roster.items() for h in ("long","short")
                       for s,a in [("pooled",""),("macro",""),*(("asset",k) for k in assets)]}
    _require(len(expected_scopes)==90 and {tuple(r[k] for k in ("dib_config","head","scope","asset"))
             for r in table} == expected_scopes, "incomplete path-median roster")
    compact = _median_csv(table)
    summary["path_medians_sha256"] = hashlib.sha256(compact).hexdigest()
    previous = _read(root/"summary.json") if (root/"summary.json").exists() else {}
    stamp = previous.get("report_utc") if previous.get("input_sha256") == inputs else None
    stamp = stamp or datetime.now(timezone.utc).isoformat()
    summary["report_utc"] = stamp
    summary["stage_wall_seconds_through_report"] = (datetime.fromisoformat(stamp) -
                    datetime.fromisoformat(attempts["first_event_utc"])).total_seconds()
    _atomic(root/"path_medians.csv", compact)
    markdown = _markdown(summary)
    summary["report_sha256"] = hashlib.sha256(markdown).hexdigest()
    _atomic(root/"REPORT.md", markdown)
    _atomic(root/"summary.json", _bytes(summary))
    return summary
