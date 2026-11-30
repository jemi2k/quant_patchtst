"""Replay persisted CPCV membership independently from the split and support writers."""

import csv
import hashlib
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


GROUPS = range(1, 9)
PAIRS = tuple(combinations(GROUPS, 2))
HEADS = ("long", "short")
BITS = ("train", "test", "purged", "embargoed")


def _assert(condition, message):
    if not condition:
        raise ValueError(message)


def _int(table, field, null=-1):
    arr = table[field].combine_chunks()
    return pc.fill_null(arr, null).to_numpy(zero_copy_only=False)


def _values(table, field):
    arr = table[field].combine_chunks()
    _assert(arr.null_count == 0, f"unexpected nulls in {field}")
    return arr.to_numpy(zero_copy_only=False)


def _same(actual, expected, field):
    _assert(np.array_equal(actual, expected), f"persisted CPCV mismatch in {field}")


def _sha(path, expected):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            digest.update(chunk)
    _assert(digest.hexdigest() == expected, f"changed CPCV input: {path}")


def _csv(path, keys):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    mapped = {tuple(row[k] for k in keys): row for row in rows}
    _assert(len(mapped) == len(rows), f"duplicate support cell in {path}")
    return mapped


def _check_fields(row, expected):
    for name, value in expected.items():
        saved = row[name]
        if isinstance(value, str):
            ok = value == saved
        elif value is None:
            ok = saved == ""
        elif isinstance(value, (float, np.floating)):
            ok = saved != "" and np.isclose(float(saved), value, atol=0, rtol=1e-14)
        else:
            ok = saved != "" and int(saved) == value
        _assert(ok, f"support mismatch {row['dib_config']} {row.get('split', '')} "
                f"{row.get('group', '')} {row.get('asset', '')}, {name}: expected {value!r}, got {saved!r}")


def _prefix(table_file, length, columns):
    ngroups = offset = 0
    while offset < length:
        offset += table_file.metadata.row_group(ngroups).num_rows
        ngroups += 1
    return table_file.read_row_groups(list(range(ngroups)), columns=columns).slice(0, length)


def _stream(record, dev, blind, edges):
    bars_path, label_path = record["bars_path"], record["label_path"]
    _sha(bars_path, record["dib_sha256"])
    _sha(label_path, record["label_sha256"])
    source = pq.ParquetFile(label_path)
    bars = pq.ParquetFile(bars_path).read(columns=["close_time", "num_trades"])
    times, ticks = _values(bars, "close_time"), _values(bars, "num_trades")
    _assert(np.all(times[1:] >= times[:-1]) and np.all(ticks > 0), "invalid source DIB chronology or trade counts")
    n = len(times)
    ids = np.arange(95, n, dtype=np.int64)
    _assert(len(ids) == record["candidate_samples"] == source.metadata.num_rows, "source candidate count mismatch")
    ndevelop = int(np.searchsorted(times[ids], edges[-1]))
    _assert(len(dev) == ndevelop and len(blind) == len(ids)-ndevelop, "development/holdout membership count mismatch")
    _assert(not np.any(times[ids] < edges[0]), "decision before earliest development interval")
    ordinals = np.cumsum(ticks, dtype=np.int64) - 1
    gap_bars = np.unique(np.searchsorted(ordinals, record["closed_break_ordinals"]))
    # Any bad bar in [i-95, i] invalidates this input. Search for the next
    # gap index >= i-95 and count how many such boundaries precede i+1.
    clean = np.searchsorted(gap_bars, ids-95) == np.searchsorted(gap_bars, ids+1)
    for table, indexes, valid_input in ((dev, ids[:ndevelop], clean[:ndevelop]),
                                        (blind, ids[ndevelop:], clean[ndevelop:])):
        for key in ("asset", "dib_config", "generation"):
            _assert(not len(table) or pc.unique(table[key]).to_pylist() == [record[key]],
                    f"catalog identity differs: {key}")
        for key, val in (("decision_bar_index", indexes), ("decision_time", times[indexes]),
                         ("decision_ordinal", ordinals[indexes]),
                         ("input_first_bar_index", indexes-95), ("input_last_bar_index", indexes),
                         ("input_first_time", times[indexes-95]), ("input_last_time", times[indexes]),
                         ("complete_window", valid_input)):
            _same(_values(table, key), val, key)
        _assert(table["group"].type == pa.uint8() and table["complete_window"].type == pa.bool_(),
                "incorrect catalog group or window type")
    _assert(np.all(_values(blind, "group") == 0), "holdout row has a CPCV group")
    # Use ordered half-open intervals directly; timestamps equal to a right
    # endpoint advance even when a second asset has no close at that instant.
    decision = ids[:ndevelop]
    observed = times[decision]
    known_deadline = decision + 8 < n
    known_deadline[known_deadline] &= times[decision[known_deadline] + 8] < edges[-1]
    group = np.zeros(ndevelop, dtype=np.uint8)
    for g in GROUPS:
        group[(edges[g-1] <= observed) & (observed < edges[g])] = g
    _same(_values(dev, "group"), group, "group")
    arrays = dict(group=group, time=observed, decision=decision, close_times=times,
                  complete=clean[:ndevelop], holdout_complete=clean[ndevelop:])
    columns = ["decision_ordinal", "entry_time", "entry_ordinal"]
    for task in HEADS:
        columns += [task+"_"+key for key in ("start_time", "start_ordinal", "end_time", "end_ordinal",
                                              "end_bar_index", "valid", "label", "reason")]
    raw = _prefix(source, ndevelop, columns)
    _same(_values(raw, "decision_ordinal"), ordinals[decision], "source decision ordinal")
    entry = _int(raw, "entry_time")
    for key in ("entry_time", "entry_ordinal"):
        expected = np.where(entry >= edges[-1], -1, _int(raw, key))
        _same(_int(dev, key), expected, key)
        _same(pc.is_null(dev[key]).to_numpy(), expected == -1, key+" nulls")
    for task in HEADS:
        key = task + "_"
        original = _values(raw, key+"valid")
        ending = _int(raw, key+"end_time")
        crossing = original & (ending >= edges[-1])
        effective = original & ~crossing
        _same(_values(dev, key+"holdout_censored"), crossing, key+"censor")
        _same(_values(dev, key+"valid"), effective, key+"validity")
        _same(_values(dev, key+"start_time"), observed, key+"start")
        _same(_values(dev, key+"start_ordinal"), ordinals[decision], key+"start ordinal")
        for field in ("label", "end_time", "end_ordinal", "end_bar_index"):
            expected = np.where(effective, _int(raw, key+field), -1)
            _same(_int(dev, key+field), expected, key+field)
            _same(pc.is_null(dev[key+field]).to_numpy(), ~effective, key+field+" nulls")
        cause = _values(raw, key+"reason")
        unknown = (~original & ~known_deadline
                   & np.isin(cause, ["no_entry", "incomplete_future", "invalid_barriers", "data_gap"]))
        expected_cause = np.where(unknown, "unresolved_at_cutoff", np.where(crossing, "holdout_censored", cause))
        _same(_values(dev, key+"reason"), expected_cause, key+"reason")
        arrays[key+"raw"], arrays[key+"cross"] = original, crossing
        arrays[key+"valid"] = effective
        arrays[key+"label"] = _int(dev, key+"label")
        arrays[key+"end"] = ending
    arrays["eligible"] = arrays["complete"] & (arrays["long_valid"] | arrays["short_valid"])
    for role in BITS:
        field = role+"_splits"
        _assert(dev[field].type == pa.uint32(), f"{field} must be uint32")
        bits = _values(dev, field)
        _assert(np.all(bits < 1 << len(PAIRS)), f"out-of-range split bits: {field}")
        arrays[role+"_bits"] = bits
    return arrays


def _path_masks():
    masks = []
    for r in range(7):
        pairs = [tuple(sorted((8, r+1)))]
        pairs.extend(tuple(sorted((((r+k) % 7)+1, ((r-k) % 7)+1))) for k in range(1, 4))
        masks.append(sum(1 << PAIRS.index(pair) for pair in pairs))
        _assert(sorted(g for p in pairs for g in p) == list(GROUPS), "invalid path coverage")
    _assert(sum(masks) == (1 << 28)-1, "invalid path pair partition")
    return masks


def _protection(streams, pair):
    starts, ends = [], []
    for s in streams.values():
        test_group = (s["group"] == pair[0]) | (s["group"] == pair[1])
        for task in HEADS:
            take = s["complete"] & test_group & s[task+"_valid"]
            starts.append(s["time"][take])
            ends.append(s[task+"_end"][take])
    return np.sort(np.concatenate(starts)), np.sort(np.concatenate(ends))


def _overlap(starts, ends, left, right):
    # An interval intersects [left,right] iff more test starts have occurred
    # by right than test ends strictly before left. No interval merger needed.
    return np.searchsorted(starts, right, side="right") > np.searchsorted(ends, left, side="left")


def _replay_flags(s, pair, edges, starts, ends):
    g, h = pair
    assigned_test = (s["group"] == g) | (s["group"] == h)
    eligible = s["eligible"]
    candidate = eligible & ~assigned_test
    hit = np.zeros(len(candidate), dtype=bool)
    for task in HEADS:
        hit |= s[task+"_valid"] & _overlap(starts, ends, s["time"], s[task+"_end"])
    closes = s["close_times"]
    protect = _overlap(starts, ends, closes, closes)
    for group in pair:
        protect |= (closes >= edges[group-1]) & (closes < edges[group])
    positions = np.flatnonzero(protect)
    # A window is hit iff at least one protected *index* lies between its exact endpoints.
    blocked = np.searchsorted(positions, s["decision"]-95) != np.searchsorted(positions, s["decision"]+1)
    return dict(test=assigned_test & eligible, train=candidate & ~(hit | blocked),
                purged=candidate & hit, embargoed=candidate & blocked)


def _rates(row):
    for cohort in ("development", "train", "test"):
        for task in HEADS:
            key = f"{cohort}_{task}_"
            p, n = row[key+"positive"], row[key+"negative"]
            row[key+"valid"] = p+n
            row[key+"prevalence"] = p/(p+n) if p+n else None
            row[key+"class_support"] = ("both_classes" if p and n else "no_negatives" if p
                                        else "no_positives" if n else "no_valid")


def _cell(s, flags, section, role):
    def count(mask):
        return int(np.count_nonzero(mask))
    take = lambda field: s[field][section]
    a, b = take("long_valid"), take("short_valid")
    any_raw = take("long_raw") | take("short_raw")
    complete = take("complete")
    cand = take("eligible")
    n = len(a)
    purge, embargo, train, test = (flags[field][section] for field in ("purged", "embargoed", "train", "test"))
    row = dict(role=role, candidates=n, complete_windows=count(complete), incomplete_windows=n-count(complete),
               holdout_excluded=0, neither_source_valid=count(~any_raw),
               fully_censored_at_holdout=count(any_raw & ~(a | b)),
               neither_development_valid=count(~(a | b)), one_development_valid=count(a ^ b),
               both_development_valid=count(a & b), eligible_before_split_filters=count(cand),
               eligible_train_before_filters=count(cand) if role == "train" else 0,
               eligible_test_before_filters=count(cand) if role == "test" else 0,
               label_purged=count(purge), input_embargoed=count(embargo),
               both_purged_and_embargoed=count(purge & embargo), embargo_only=count(embargo & ~purge),
               excluded_by_either=count(purge | embargo), final_train=count(train), final_test=count(test))
    for task in HEADS:
        row[task+"_source_valid"] = count(take(task+"_raw"))
        row[task+"_holdout_censored"] = count(take(task+"_cross"))
        valid, labels = take(task+"_valid"), take(task+"_label")
        for cohort, mask in (("development", valid), ("train", valid & train), ("test", valid & test)):
            row[f"{cohort}_{task}_positive"] = count(mask & (labels == 1))
            row[f"{cohort}_{task}_negative"] = count(mask & (labels == 0))
    _rates(row)
    return row


def _validate_config(config, records, root, edges, cells, folds, configuration):
    dev = pq.ParquetFile(root/"development"/(config+".parquet")).read()
    blind = pq.ParquetFile(root/"holdout"/(config+".parquet")).read()
    structural = {"asset", "dib_config", "generation", "decision_bar_index", "decision_time",
                  "decision_ordinal", "input_first_bar_index", "input_last_bar_index", "input_first_time",
                  "input_last_time", "complete_window", "group"}
    head_fields = {t+"_"+field for t in HEADS for field in ("label", "end_time", "end_ordinal", "end_bar_index",
                   "valid", "reason", "holdout_censored", "start_time", "start_ordinal")}
    development = structural | head_fields | {"entry_time", "entry_ordinal"} | {flag+"_splits" for flag in BITS}
    _assert(set(blind.column_names) == structural, "incorrect holdout catalog schema")
    _assert(set(dev.column_names) == development, "incorrect development catalog schema")
    assets = {r["asset"] for r in records}
    _assert(len(assets) == len(records) and (set(pc.unique(dev["asset"]).to_pylist())
            | set(pc.unique(blind["asset"]).to_pylist())) <= assets, "unexpected or duplicate source stream")
    streams = {}
    holdout_total = holdout_complete = 0
    for record in records:
        asset = record["asset"]
        s = _stream(record, dev.filter(pc.equal(dev["asset"], asset)), blind.filter(pc.equal(blind["asset"], asset)), edges)
        clean = s["holdout_complete"]
        holdout_total += len(clean)
        holdout_complete += int(np.count_nonzero(clean))
        blind_row = cells.pop((config, "", "0", asset))
        fields = dict(role="holdout", candidates=len(clean), complete_windows=int(clean.sum()),
                      incomplete_windows=len(clean)-int(clean.sum()), holdout_excluded=len(clean))
        _check_fields(blind_row, fields)
        _assert(all(not v for k, v in blind_row.items() if k not in set(fields) | {"asset","dib_config","split","group"}),
                "holdout support row discloses outcomes")
        streams[asset] = s
        for mask in _path_masks():
            bits = s["test_bits"] & np.uint32(mask)
            _same((bits != 0) & ((bits & (bits-np.uint32(1))) == 0), s["eligible"], "path membership coverage")
    pooled_by_pair = []
    for bit, pair in enumerate(PAIRS):
        pair_id = f"G{pair[0]}-G{pair[1]}"
        starts, ends = _protection(streams, pair)
        expected_cells = []
        for asset, s in streams.items():
            flags = _replay_flags(s, pair, edges, starts, ends)
            for role in BITS:
                _same(((s[role+"_bits"] >> bit) & 1).astype(bool), flags[role], f"{config}/{asset}/{pair_id}/{role}")
            slices = np.searchsorted(s["group"], np.arange(1, 10))
            for i, g in enumerate(GROUPS):
                role = "test" if g in pair else "train"
                expected = _cell(s, flags, slice(slices[i], slices[i+1]), role)
                saved = cells.pop((config, pair_id, str(g), asset))
                _check_fields(saved, expected)
                expected_cells.append((expected, saved))
        pooled = {k: sum(row[k] for row, _ in expected_cells) for k, v in expected_cells[0][0].items()
                  if isinstance(v, int)}
        _rates(pooled)
        pooled["holdout_excluded"] = holdout_total
        pooled["empty_asset_group_cells"] = sum(not row["candidates"] for row, _ in expected_cells)
        for role in ("train", "test"):
            subset = [(row, saved) for row, saved in expected_cells if row["role"] == role]
            pooled[role+"_cells_without_final_samples"] = sum(not r["final_"+role] for r, _ in subset)
            for head in HEADS:
                key = role+"_"+head+"_"
                sizes = sorted(min(r[key+"positive"], r[key+"negative"]) for r, _ in subset if r[key+"valid"])
                pooled[key+"minority_cell_min"] = min(sizes, default=None)
                pooled[key+"minority_cell_median"] = median(sizes) if sizes else None
                pooled[key+"single_class_cells"] = sizes.count(0)
                for r, saved in subset:
                    rank = 1+sizes.index(min(r[key+"positive"], r[key+"negative"])) if r[key+"valid"] else None
                    _check_fields(saved, {head+"_minority_support_rank": rank})
        _check_fields(folds.pop((config, pair_id)), pooled)
        pooled_by_pair.append(pooled)
    totals = configuration.pop((config,))
    varied = ("final_train", "final_test", "label_purged", "input_embargoed", "both_purged_and_embargoed",
              "excluded_by_either")
    expected_config = dict(holdout_excluded=holdout_total, holdout_complete_windows=holdout_complete, splits=len(PAIRS))
    for field in varied:
        values = [r[field] for r in pooled_by_pair]
        expected_config.update({field+"_min": min(values), field+"_median": median(values), field+"_max": max(values)})
    for role in ("train", "test"):
        for task in HEADS:
            expected_config[role+"_"+task+"_folds_without_both_classes"] = sum(
                row[f"{role}_{task}_class_support"] != "both_classes" for row in pooled_by_pair)
    for field in totals:
        if field != "dib_config" and field not in expected_config:
            values = [r[field] for r in pooled_by_pair]
            _assert(all(val == values[0] for val in values), "configuration count repeated inconsistently")
            expected_config[field] = values[0]
    _check_fields(totals, expected_config)
    return dict(development=len(dev), holdout=len(blind), splits_verified=len(PAIRS), paths_verified=7,
                supervised_development=sum(int(s["eligible"].sum()) for s in streams.values()),
                source_streams=len(records), support_cells=len(records)*(8*len(PAIRS)+1))


def validate_run_files(root, edges, configs, *, records=None):
    """Reread source decisions and persisted catalogs, replay every membership bit and support count."""
    root = Path(root)
    edges = np.asarray(edges, dtype=np.int64)
    _assert(len(edges) == 9 and np.all(edges[1:] > edges[:-1]), "invalid CPCV calendar")
    _assert(np.ptp(edges[1:]-edges[:-1]) <= 1, "development groups must have equal duration to 1 ms")
    if records is None:
        from data_engine.cpcv_samples import verify_sources
        records, _ = verify_sources()
    configs = tuple(configs)
    _assert(len(set(configs)) == len(configs) and records, "expected unique configurations and nonempty sources")
    anchor = min(record["history_start_ms"] for record in records)
    _same(edges, [anchor + (i*(int(edges[-1])-anchor))//8 for i in range(9)], "frozen calendar boundaries")
    for cohort in ("development", "holdout"):
        _assert({p.name for p in (root/cohort).iterdir()} == {c+".parquet" for c in configs},
                f"unexpected or absent {cohort} catalog")
    cells = _csv(root/"support_cells.csv", ("dib_config", "split", "group", "asset"))
    folds = _csv(root/"support_folds.csv", ("dib_config", "split"))
    configurations = _csv(root/"support_by_config.csv", ("dib_config",))
    _assert(set(configs) == {r["dib_config"] for r in records}, "source and membership configurations differ")
    results = {c: _validate_config(c, [r for r in records if r["dib_config"] == c], root, edges,
                                   cells, folds, configurations) for c in configs}
    _assert(not (cells or folds or configurations), "extra support rows")
    return dict(status="PASS", validation="source-events-and-indexed-close-overlap-v1",
                utc_edges_ms=edges.tolist(),
                configs=results, catalog_rows=sum(r["development"]+r["holdout"] for r in results.values()),
                support_cells=sum(r["support_cells"] for r in results.values()))
