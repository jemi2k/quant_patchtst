"""Read-only verification and single-asset 96-close windows for chronological CPCV."""

import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data_engine.config import SYMBOLS
from data_engine.dib_configs import CONFIGS
from data_engine.label_output import LABEL_VERSION, label_schema
from data_engine.label_source import _sha256
from data_engine.labels import APPROVED_CONFIG, INPUT_CLOSES, TASKS


LABEL_ROOT = Path("data/labels/approved-v2")
BARS_ROOT = Path("data/bars")


def _json(path):
    return json.loads(path.read_bytes())


def _matrix(rows):
    records = {(r["asset"], r["dib_config"]): r for r in rows}
    if len(records) != len(rows) or set(records) != {(a, c) for a in SYMBOLS for c in CONFIGS}:
        raise ValueError("expected exactly one record per approved asset and configuration")
    return records


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _check_digest(path, digest):
    _require(_sha256(path) == digest, f"SHA-256 mismatch: {path}")


def _label_spec(record, schema):
    _require(schema.equals(label_schema(), check_metadata=False), "unexpected published label schema")
    try:
        spec = json.loads(schema.metadata[b"label_spec"])
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("missing or malformed label_spec metadata") from exc
    required = dict(version=LABEL_VERSION, asset=record["asset"], generation=record["generation"],
                    dib_config=record["dib_config"], parameters=asdict(APPROVED_CONFIG),
                    manifest_sha256=record["manifest_sha256"], barriers="log_target_2_stop_1",
                    tape="completed_DIBs_only", expiry="valid_zero", time_unit="UTC epoch milliseconds",
                    max_trade_gap_ms=None, known_gaps=[])
    _require(all(k in spec and spec[k] == v for k, v in required.items()), "label_spec differs from frozen policy")


def verify_sources(label_root=LABEL_ROOT, bars_root=BARS_ROOT):
    """Check the entire frozen matrix before splitting. Paths are explicit generation files."""
    label_root, bars_root = Path(label_root), Path(bars_root)
    freeze, summary, gaps = (_json(label_root / name) for name in ("freeze.json", "summary.json", "gaps.json"))
    digests = {name: _sha256(label_root / name) for name in
               ("freeze.json", "input_manifest.json", "summary.json", "per_stream.csv", "gaps.json", "REPORT.md")}
    _require(summary["status"] == gaps["status"] == summary["gap_inventory"]["status"] == "PASS"
             and summary["expected"] == summary["passed"] == 35 and summary["statuses"] == {"PASS": 35},
             "historical label matrix did not pass")
    _require(summary["freeze_sha256"] == gaps["freeze_sha256"] == digests["freeze.json"]
             and freeze["manifest_sha256"] == gaps["manifest_sha256"] == digests["input_manifest.json"]
             and summary["gap_inventory"]["sha256"] == digests["gaps.json"]
             and freeze["parameters"] == asdict(APPROVED_CONFIG), "inconsistent approved label provenance")
    with (label_root / "per_stream.csv").open(newline="") as handle:
        report_csv = _matrix(list(csv.DictReader(handle)))
    records = []
    frozen, reported = _matrix(freeze["streams"]), _matrix(summary["streams"])
    for asset, cfg in sorted(frozen):
        key = asset, cfg
        f, report, csv_row = frozen[key], reported[key], report_csv[key]
        gen = f["generation"]
        _require(isinstance(gen, str) and gen.startswith("gen-") and Path(gen).name == gen,
                 "invalid frozen generation ID")
        receipt_path = label_root / "reports" / asset / (cfg + ".json")
        receipt = _json(receipt_path)
        audit = receipt["audit"]
        stem = asset + "-" + cfg + "-dib"
        bars_path = bars_root / asset / cfg / gen / (stem + ".parquet")
        suffix = Path("datasets") / asset / cfg / (gen + "-labels.parquet")
        label_path = label_root / suffix
        for r in (report, receipt, csv_row):
            _require(all(r[k] == f[k] for k in ("asset", "dib_config", "generation"))
                     and int(r["candidate_samples"]) == f["candidate_samples"] and r["status"] == "PASS"
                     and Path(r["output"]).parts[-len(suffix.parts):] == suffix.parts
                     and int(r["bytes"]) == label_path.stat().st_size
                     and r["sha256"] == report["sha256"], f"inconsistent published label receipt: {key}")
        gap_info = gaps["assets"][asset]
        _require(audit["status"] == receipt["cross_head_implications"] == "PASS"
                 and report["source_status"] == report["chronology_status"] == report["gap_inventory_status"] == "PASS"
                 and audit["verified_decisions"] == f["candidate_samples"]
                 and audit["verified_closed_trades"] == f["closed_trades"]
                 and audit["break_positions_in_closed_bars"] ==
                 gap_info["unique_break_positions_in_closed_prefix_by_config"][cfg], f"incomplete input audit: {key}")
        artifacts = f["artifacts"]
        _require(set(artifacts) == {stem + ext for ext in ("-meta.json", ".parquet", ".parquet.state.npz",
                                                           ".parquet.tail.json")}, f"incomplete frozen DIB: {key}")
        for name, digest in artifacts.items():
            _check_digest(bars_path.parent / name, digest)
        _check_digest(label_path, report["sha256"])
        # The label writer marks continuity breaks at the current trade's ordinal.
        # Permitted duplicate IDs preserve both rows and do not create a break.
        breaks = set()
        for kind in ("id_jump", "unresolved"):
            _require(gap_info["all_positions_recorded"][kind], f"incomplete source gap positions: {asset}/{kind}")
            breaks.update(event["current"]["ordinal_zero_based"] for event in gap_info["events"][kind])
        closed_breaks = sorted(b for b in breaks if 0 <= b < f["closed_trades"])
        _require(len(closed_breaks) == audit["break_positions_in_closed_bars"], "unreconciled closed-tape gaps")
        bars, labels = pq.ParquetFile(bars_path), pq.ParquetFile(label_path)
        _require(bars.metadata.num_rows == f["bars"] and labels.metadata.num_rows == f["candidate_samples"]
                 and f["candidate_samples"] == max(0, f["bars"] - INPUT_CLOSES + 1), "frozen row counts differ")
        times = bars.read(columns=["open_time", "close_time"])
        record = dict(asset=asset, dib_config=cfg, generation=gen, bars=f["bars"],
                      candidate_samples=f["candidate_samples"], closed_trades=f["closed_trades"],
                      history_start_ms=times["open_time"][0].as_py(), last_close_ms=times["close_time"][-1].as_py(),
                      bars_path=str(bars_path), label_path=str(label_path), dib_sha256=artifacts[bars_path.name],
                      label_sha256=report["sha256"], manifest_sha256=freeze["manifest_sha256"],
                      audit_sha256=_sha256(receipt_path), closed_break_ordinals=closed_breaks,
                      source_months=[name[-15:-8] for name in f["months"]])
        _label_spec(record, labels.schema_arrow)
        records.append(record)
    return records, digests


def _array(table, column, fill=None):
    array = table[column].combine_chunks()
    if fill is None:
        _require(array.null_count == 0, f"missing {column}")
    else:
        array = pc.fill_null(array, fill)
    return array.to_numpy(zero_copy_only=False)


@dataclass(frozen=True)
class SampleStream:
    record: dict
    index: pa.Table
    close_times: np.ndarray
    log_closes: np.ndarray

    def batch(self, decision_indices, effective_valid, *, tasks=TASKS):
        """Gather chosen decisions; the caller supplies the split's Long/Short masks."""
        decisions = np.asarray(decision_indices)
        mask = np.asarray(effective_valid)
        _require(decisions.ndim == 1 and decisions.dtype.kind in "iu", "expected integer decision indices")
        _require(mask.dtype == np.bool_ and mask.shape == (len(decisions), 2), "expected both effective task masks")
        tasks = tuple(tasks)
        _require(tasks in (("long",), ("short",), TASKS), "unsupported model tasks")
        _require(np.all((decisions >= INPUT_CLOSES - 1) & (decisions < len(self.close_times))), "incomplete DIB window")
        decisions = decisions.astype(np.int64, copy=False)
        rows = self.index.take(pa.array(decisions - (INPUT_CLOSES - 1)))
        _require(np.all(_array(rows, "complete_window")), "window crosses a source break")
        available = np.column_stack([_array(rows, task + "_valid") for task in TASKS])
        _require(not np.any(mask & ~available), "effective validity exceeds the audited task mask")
        _require(np.all(mask.any(axis=1)), "unsupervised row requested")
        desired = mask[:, [TASKS.index(task) for task in tasks]].copy()
        y = np.column_stack([_array(rows, task + "_label", -1) for task in tasks]).astype(np.float32)
        y[~desired] = np.nan
        offsets = np.arange(1 - INPUT_CLOSES, 1, dtype=np.int64)
        x = self.log_closes[decisions[:, None] + offsets].astype(np.float32)[:, :, None]
        # Keep audit joins available without exposing original held-out outcomes in metadata.
        metadata = rows.select(["asset", "dib_config", "generation", "decision_bar_index", "decision_time",
                                "input_first_bar_index", "input_first_time", "input_last_bar_index", "input_last_time"])
        import torch
        return dict(x=torch.from_numpy(x), y=torch.from_numpy(y), valid_mask=torch.from_numpy(desired), metadata=metadata)


def load_stream(record):
    """Join verified labels to their original DIBs, never across streams or across a gap."""
    bars_path, label_path = Path(record["bars_path"]), Path(record["label_path"])
    _check_digest(bars_path, record["dib_sha256"])
    _check_digest(label_path, record["label_sha256"])
    label_file = pq.ParquetFile(label_path)
    _label_spec(record, label_file.schema_arrow)
    bars = pq.ParquetFile(bars_path).read(columns=["open_time", "close_time", "close", "num_trades"])
    opens, times, prices, ticks = (_array(bars, k) for k in ("open_time", "close_time", "close", "num_trades"))
    _require(len(times) == record["bars"] and np.all(opens <= times) and np.all(opens[1:] >= times[:-1])
             and np.all(ticks > 0) and np.all(np.isfinite(prices) & (prices > 0)), "invalid frozen bar chronology or prices")
    columns = ["asset", "dib_config", "generation", "decision_bar_index", "decision_time", "decision_ordinal",
               "history_start_bar_index", "history_start_time", "entry_time", "entry_ordinal"]
    for task in TASKS:
        columns.extend(task + "_" + field for field in ("label", "valid", "reason", "start_time", "start_ordinal",
                                                          "end_time", "end_ordinal", "end_bar_index"))
    labels = label_file.read(columns=columns)
    _require(len(labels) == record["candidate_samples"], "label count differs from frozen generation")
    for key in ("asset", "dib_config", "generation"):
        _require(not labels[key].null_count and (not len(labels) or pc.all(pc.equal(labels[key], record[key])).as_py()),
                 f"row-wise frozen identity mismatch: {key}")
    decision = _array(labels, "decision_bar_index")
    _require(np.array_equal(decision, np.arange(INPUT_CLOSES - 1, len(times))), "decision indices differ from DIBs")
    last_ordinal = np.cumsum(ticks, dtype=np.int64) - 1
    _require(last_ordinal[-1] + 1 == record["closed_trades"], "frozen count of closed trades differs")
    _require(np.array_equal(_array(labels, "decision_ordinal"), last_ordinal[decision])
             and np.array_equal(_array(labels, "decision_time"), times[decision]), "label decision differs from DIB close")
    first = decision - INPUT_CLOSES + 1
    breaks = record["closed_break_ordinals"]
    gap_bar = np.zeros(len(times), dtype=np.int64)
    gap_bar[np.searchsorted(last_ordinal, breaks)] = 1
    cumulative = np.concatenate(([0], np.cumsum(gap_bar)))
    complete = cumulative[decision + 1] == cumulative[first]
    _require(np.array_equal(_array(labels, "history_start_bar_index", -1), np.where(complete, first, -1))
             and np.array_equal(_array(labels, "history_start_time", -1), np.where(complete, times[first], -1)),
             "input history differs from frozen gap inventory or bar close time")
    entry = _array(labels, "entry_time", -1)
    entry_ordinal = _array(labels, "entry_ordinal", -1)
    _require(np.array_equal(entry >= 0, entry_ordinal >= 0)
             and np.all((entry < 0) | ((entry >= times[decision]) & (entry_ordinal > last_ordinal[decision]))),
             "invalid entry metadata")
    for task in TASKS:
        prefix = task + "_"
        valid = _array(labels, prefix + "valid")
        y, end, end_bar, end_ordinal = (_array(labels, prefix + k, -1) for k in
                                         ("label", "end_time", "end_bar_index", "end_ordinal"))
        reason = labels[prefix + "reason"]
        _require(not reason.null_count and np.array_equal(_array(labels, prefix + "start_time"), times[decision])
                 and np.array_equal(_array(labels, prefix + "start_ordinal"), last_ordinal[decision]), "invalid event start or reason")
        for name in ("label", "end_time", "end_bar_index", "end_ordinal"):
            _require(np.array_equal(valid, pc.is_valid(labels[prefix + name]).to_numpy()), "task mask and null fields differ")
        _require(np.array_equal(pc.equal(reason, "target").to_numpy(), y == 1)
                 and np.array_equal(pc.is_in(reason, pa.array(["stop", "expiry"])).to_numpy(), y == 0)
                 and np.all((y[valid] == 0) | (y[valid] == 1)) and np.all(complete[valid]) and np.all(entry[valid] >= 0)
                 and np.all(end[valid] >= entry[valid]) and np.all(end_ordinal[valid] > entry_ordinal[valid])
                 and np.all((end_bar[valid] > decision[valid]) & (end_bar[valid] < len(times))
                            & (end_bar[valid] <= decision[valid] + APPROVED_CONFIG.horizon_bars)),
                 "invalid label, task mask or event end")
        end_bars = end_bar[valid]
        _require(np.all((opens[end_bars] <= end[valid]) & (end[valid] <= times[end_bars]))
                 and np.all((last_ordinal[end_bars - 1] < end_ordinal[valid])
                            & (end_ordinal[valid] <= last_ordinal[end_bars])), "event end outside its DIB")
    for name, values in (("input_first_bar_index", first), ("input_last_bar_index", decision),
                         ("input_first_time", times[first]), ("input_last_time", times[decision]),
                         ("complete_window", complete)):
        labels = labels.append_column(name, pa.array(values))
    log_closes = np.log(prices)
    log_closes.setflags(write=False)
    times.setflags(write=False)
    return SampleStream(record, labels, times, log_closes)


def pooled_batch(streams, selection, *, tasks=TASKS):
    """Gather an ordered mini-batch from one configuration's eligible membership rows.

    selection is an Arrow table containing identity, decision_bar_index and the
    effective long_valid and short_valid masks (including holdout censoring).
    """
    if not len(selection):
        raise ValueError("empty batch")
    assets = _array(selection, "asset")
    configs = set(_array(selection, "dib_config"))
    _require(len(configs) == 1, "a batch may contain only one DIB configuration")
    ordered = []
    for asset in sorted(set(assets)):
        positions = np.flatnonzero(assets == asset)
        part = selection.take(pa.array(positions))
        stream = streams[asset]
        _require(stream.record["asset"] == asset and stream.record["dib_config"] in configs
                 and np.all(_array(part, "generation") == stream.record["generation"]), "stream identity mismatch")
        mask = np.column_stack([_array(part, task + "_valid") for task in TASKS])
        batch = stream.batch(_array(part, "decision_bar_index"), mask, tasks=tasks)
        ordered.append((positions, batch))
    import torch
    order = np.argsort(np.concatenate([positions for positions, _ in ordered]))
    batches = [batch for _, batch in ordered]
    result = {key: torch.cat([b[key] for b in batches])[order] for key in ("x", "y", "valid_mask")}
    result["metadata"] = pa.concat_tables([b["metadata"] for b in batches]).take(pa.array(order))
    return result
