"""Select a chronological reserve using frozen source coverage and observable follow-up."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow.parquet as pq

from data_engine.labels import APPROVED_CONFIG, INPUT_CLOSES


EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
HORIZON = APPROVED_CONFIG.horizon_bars
MONTH_COUNTS = (6, 9, 12)


def _month(value, delta=0):
    parsed = datetime.strptime(value, "%Y-%m")
    if parsed.strftime("%Y-%m") != value:
        raise ValueError("month must use YYYY-MM")
    year, month = divmod(parsed.year * 12 + parsed.month - 1 + delta, 12)
    return datetime(year, month + 1, 1, tzinfo=timezone.utc)


def _ms(dt):
    return (dt - EPOCH) // timedelta(milliseconds=1)


def _iso(ms):
    return (EPOCH + timedelta(milliseconds=int(ms))).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _edge(values, mask, first):
    indices = np.flatnonzero(mask)
    return int(values[indices[0 if first else -1]]) if len(indices) else None


def _observation_arrays(record):
    # The caller verifies the frozen files. No price, target, reason, or
    # head ending is needed for evaluating calendar coverage.
    cols = pq.ParquetFile(Path(record["bars_path"])).read(columns=["open_time", "close_time", "num_trades"])
    times, ticks = (cols[k].to_numpy() for k in ("close_time", "num_trades"))
    if not len(times) or np.any(times[1:] < times[:-1]) or np.any(ticks <= 0):
        raise ValueError("invalid DIB chronology or lengths for coverage")
    decisions = np.arange(INPUT_CLOSES - 1, len(times), dtype=np.int64)
    labels = pq.ParquetFile(Path(record["label_path"])).read(columns=["long_valid", "short_valid"])
    if len(decisions) != record["candidate_samples"] or len(labels) != len(decisions):
        raise ValueError("candidate count differs from frozen DIBs")
    if any(labels[k].null_count for k in ("long_valid", "short_valid")):
        raise ValueError("incomplete validity masks in frozen label file")
    lv, sv = (labels[k].to_numpy() for k in ("long_valid", "short_valid"))
    last_ord = np.cumsum(ticks, dtype=np.int64) - 1
    dirty = np.zeros(len(times), dtype=np.int64)
    breaks = record["closed_break_ordinals"]
    if any(b < 0 or b > last_ord[-1] for b in breaks):
        raise ValueError("break falls outside frozen completed DIBs")
    dirty[np.searchsorted(last_ord, breaks)] = 1
    prefix = np.concatenate(([0], np.cumsum(dirty)))
    clean = prefix[decisions + 1] == prefix[decisions + 1 - INPUT_CLOSES]
    observed = decisions + HORIZON < len(times)
    deadlines = np.minimum(decisions + HORIZON, len(times) - 1)
    clean_future = prefix[deadlines + 1] == prefix[decisions + 1]
    return dict(first_open=int(cols["open_time"][0].as_py()), first_close=int(times[0]), last_close=int(times[-1]),
                decision=times[decisions], deadline=times[deadlines], clean=clean, observed=observed,
                clean_future=clean_future, long=lv, short=sv)


def _row(rec, data, holdout_ms):
    t = data["decision"]
    full = data["observed"]
    structurally_evaluable = full & data["clean"] & data["clean_future"]
    months = rec["source_months"]
    if not months or len(set(months)) != len(months):
        raise ValueError("missing or duplicated frozen source months")
    result = {k: rec[k] for k in ("asset", "dib_config", "generation")}
    result.update(first_dib_open_ms=data["first_open"], first_dib_close_ms=data["first_close"],
                  last_dib_close_ms=data["last_close"], first_source_month=min(months), last_source_month=max(months),
                  first_candidate_ms=int(t[0]) if len(t) else None, last_candidate_ms=int(t[-1]) if len(t) else None,
                  last_full_horizon_decision_ms=_edge(t, full, False),
                  last_structurally_evaluable_decision_ms=_edge(t, structurally_evaluable, False))
    for name, side in (("development", t < holdout_ms), ("holdout", t >= holdout_ms)):
        # A development eighth bar closing exactly on the cutoff has used holdout information.
        inside = full & ((data["deadline"] < holdout_ms) if name == "development" else True)
        complete = side & inside & data["clean"] & data["clean_future"]
        result[name] = dict(candidates=int(side.sum()), clean_96_windows=int((side & data["clean"]).sum()),
                            first_decision_ms=_edge(t, side, True), last_decision_ms=_edge(t, side, False),
                            full_horizons_within_partition=int((side & inside).sum()),
                            horizons_crossing_holdout=int((side & full & ~inside).sum()),
                            incomplete_eight_bars_at_tape_end=int((side & ~full).sum()),
                            complete_horizons_with_future_break=int((side & inside & ~data["clean_future"]).sum()),
                            structurally_evaluable=int(complete.sum()),
                            first_evaluable_decision_ms=_edge(t, complete, True),
                            last_evaluable_decision_ms=_edge(t, complete, False),
                            last_observed_eighth_close_ms=_edge(data["deadline"], complete, False),
                            long_valid_on_evaluable=int((complete & data["long"]).sum()),
                            short_valid_on_evaluable=int((complete & data["short"]).sum()),
                            both_valid_on_evaluable=int((complete & data["long"] & data["short"]).sum()))
        if name == "holdout":
            for prefix, subset in (("all", side), ("incomplete_right_edge", side & ~full)):
                long, short = data["long"][subset], data["short"][subset]
                stats = dict(candidates=int(subset.sum()), long_valid=int(long.sum()), short_valid=int(short.sum()),
                             long_unresolved=int((~long).sum()), short_unresolved=int((~short).sum()),
                             both_valid=int((long & short).sum()), one_valid=int((long ^ short).sum()),
                             neither_valid=int((~long & ~short).sum()))
                result[name][prefix + "_mask_counts"] = stats
    return result


def coverage_rows(records, holdout_ms):
    """One structural coverage record per frozen stream for an explicit UTC millisecond."""
    return [_row(record, _observation_arrays(record), holdout_ms)
            for record in sorted(records, key=lambda r: (r["dib_config"], r["asset"]))]


def _summary(rows, side):
    sizes = [row[side]["structurally_evaluable"] for row in rows]
    return dict(min=min(sizes), median=median(sizes), max=max(sizes), total=sum(sizes),
                smallest_streams=[row["asset"] + "/" + row["dib_config"] for row in rows
                                  if row[side]["structurally_evaluable"] == min(sizes)])


def select_boundary(records, end_month):
    """Choose the longest fully archived 6/9/12-month reserve with support on both sides.

    Tests of support use only existence of clean 96-close history and all eight
    clean future DIBs; the reported task masks do not enter the selection rule.
    """
    if not records:
        raise ValueError("no verified source records")
    archive_end = _month(end_month, 1)
    prepared = [(r, _observation_arrays(r)) for r in sorted(records, key=lambda r: (r["dib_config"], r["asset"]))]
    for record, data in prepared:
        if data["last_close"] >= _ms(archive_end) or end_month != max(record["source_months"]):
            raise ValueError("requested coverage endpoint differs from the frozen source horizon")
    alternatives = []
    for count in MONTH_COUNTS:
        cut = _ms(_month(end_month, 1-count))
        wanted = {_month(end_month, -j).strftime("%Y-%m") for j in range(count)}
        rows = []
        for record, data in prepared:
            row = _row(record, data, cut)
            row["missing_holdout_source_months"] = sorted(wanted.difference(record["source_months"]))
            rows.append(row)
        sides = {side: _summary(rows, side) for side in ("development", "holdout")}
        eligible = all(not row["missing_holdout_source_months"] for row in rows) and all(s["min"] > 0 for s in sides.values())
        alternatives.append(dict(months=count, holdout_ms=cut, holdout_utc=_iso(cut), eligible=eligible,
                                 summary=sides, streams=rows))
    feasible = [a for a in alternatives if a["eligible"]]
    if not feasible:
        raise ValueError("no candidate holdout has full archive coverage and structural support on both sides in every stream")
    best = max(feasible, key=lambda a: a["months"])
    return dict(selected_holdout_ms=best["holdout_ms"], selected_holdout_utc=best["holdout_utc"],
                selected_months=best["months"], source_end_month=end_month, source_end_exclusive_ms=_ms(archive_end),
                source_end_exclusive_utc=_iso(_ms(archive_end)), alternatives=alternatives,
                selection_rule="Longest of 6, 9 and 12 entire UTC calendar months with frozen archive coverage "
                               "in every stream and at least one structurally evaluable decision per stream "
                               "on each side. A structurally evaluable decision has a complete gap-clean "
                               "96-close window and eight subsequent clean completed DIBs on its side of the cutoff. "
                               "Task validity is reported on this cohort. No target or sign is read.")
