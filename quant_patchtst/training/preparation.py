"""Prepare and audit canonical tapes, completed DIBs, labels and window indices."""

from collections import Counter, deque
from itertools import islice
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .common import digest, identity, read, ref, stage, write
from .importer import normalize, validate_spec


def trade_bars(tape, bars, max_bar_trades):
    labels = ref("data_engine.labels")
    batches = iter(
        pq.ParquetFile(tape).iter_batches(
            columns=["price", "event_time_ms", "break_before"], batch_size=65536
        )
    )
    buf = None
    for batch in pq.ParquetFile(bars).iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            n = row["num_trades"]
            if not 0 < n <= max_bar_trades:
                raise ValueError(
                    f"DIB has {n} observations; max_bar_trades={max_bar_trades}; no truncation"
                )
            arrays = [np.empty(n, dtype=dtype) for dtype in (float, np.int64, bool)]
            start = 0
            while start < n:
                if buf is None or not len(buf):
                    buf = next(batches, None)
                    if buf is None:
                        raise ValueError("trade tape ended inside completed DIB")
                k = min(n - start, len(buf))
                for col, arr in zip(buf.columns, arrays):
                    arr[start : start + k] = col.slice(0, k).to_numpy(
                        zero_copy_only=False
                    )
                start += k
                buf = buf.slice(k)
            yield labels.TradeBar(
                *(
                    row[f]
                    for f in ("open_time", "close_time", "open", "high", "low", "close")
                ),
                *arrays,
            )


def replay_labels(tape, folder, key, limit):
    audit = ref("data_engine.label_audit")
    rows = audit._rows(pq.ParquetFile(folder / "labels.parquet"))
    queue = deque()
    history = deque(maxlen=96)
    wt = np.exp2((np.arange(64) - 63) / 16)
    wt /= wt.sum()
    offset = count = 0

    def compare():
        nonlocal count
        bar, sigma, idx, tm = queue.popleft()
        if bar.index < 95:
            return
        expected = audit._expected(bar, [v[0] for v in queue], sigma, idx, tm)
        row = next(rows)
        for k, v in {**key, **expected}.items():
            ok = (
                math.isclose(row[k], v, rel_tol=2e-13)
                if isinstance(v, float) and row[k] is not None
                else row[k] == v
            )
            if not ok:
                raise ValueError(f"label replay mismatch at {bar.index}: {k}")
        count += 1

    for i, b in enumerate(trade_bars(tape, folder / "bars.parquet", limit)):
        pb = audit.PassageBar(b, i, offset)
        offset += len(b.prices)
        if pb.has_gap:
            history.clear()
        else:
            history.append((i, pb.last[0], math.log(b.close)))
        sigma = idx = tm = None
        if len(history) == 96:
            idx, tm, _ = history[0]
            r = np.diff([v[2] for v in history][-65:])
            sigma = math.sqrt(np.dot(wt, r * r))
        queue.append((pb, sigma, idx, tm))
        if len(queue) == 9:
            compare()
    while queue:
        compare()
    if next(rows, None) is not None:
        raise ValueError("extra labels")
    return count


def label_stream(folder, tape, key, limit):
    core = ref("data_engine.labels")
    schema = ref("data_engine.label_output").label_schema()
    rows = core.iter_labels(
        trade_bars(tape, folder / "bars.parquet", limit),
        **key,
        config=core.APPROVED_CONFIG,
    )
    reasons = {t: Counter() for t in core.TASKS}
    counts = Counter()
    with pq.ParquetWriter(folder / "labels.parquet", schema, compression="zstd") as w:
        while chunk := list(islice(rows, 2048)):
            for r in chunk:
                counts["candidates"] += 1
                counts["complete_windows"] += int(
                    r["history_start_bar_index"] is not None
                )
                for t in core.TASKS:
                    reasons[t][r[t + "_reason"]] += 1
            w.write_table(pa.Table.from_pylist(chunk, schema=schema))
    verified = replay_labels(tape, folder, key, limit)
    if verified != counts["candidates"]:
        raise ValueError("label replay count mismatch")
    heads = {}
    for t, rs in reasons.items():
        pos, neg = rs["target"], rs["stop"] + rs["expiry"]
        heads[t] = dict(
            positive=pos,
            negative=neg,
            valid=pos + neg,
            prevalence=pos / (pos + neg) if pos + neg else None,
            reasons=rs,
        )
    return dict(
        candidates=verified,
        complete_windows=counts["complete_windows"],
        heads=heads,
        label_replay="PASS",
    )


def prepare(spec, dib_configs, output, *, worker_python=None, max_bar_trades=5_000_000):
    """Create a new immutable dataset directory. Background work is fully offline."""
    spec = Path(spec).resolve()
    spec_data = read(spec)
    validate_spec(spec_data)
    partitions = set()
    for partition in spec_data["instruments"].values():
        for name in partition["files"]:
            path = (spec.parent / name).resolve(strict=True)
            if path in partitions:
                raise ValueError(f"partition listed more than once: {name}")
            partitions.add(path)
    cfgs = list(dib_configs)
    if (
        not cfgs
        or len(set(cfgs)) != len(cfgs)
        or not set(cfgs) <= set(ref("data_engine.dib_configs").CONFIGS)
    ):
        raise ValueError("select distinct supported DIB configurations")
    worker = worker_python or os.getenv("QUANT_PATCHTST_DIB_PYTHON")
    if not worker:
        raise ValueError(
            "set QUANT_PATCHTST_DIB_PYTHON to the isolated DIB interpreter"
        )
    if type(max_bar_trades) != int or max_bar_trades < 1:
        raise ValueError("invalid max_bar_trades")
    with stage(output) as w:
        sources = {}
        streams = []
        for asset in sorted(spec_data["instruments"]):
            root = w / asset
            root.mkdir()
            tape = root / "trades.parquet"
            sources[asset] = normalize(spec.parent, spec_data, asset, tape)
            subprocess.run(
                [
                    str(worker),
                    "-IB",
                    str(Path(__file__).with_name("dib_worker.py")),
                    str(tape),
                    str(root),
                    *cfgs,
                ],
                check=True,
            )
            for cfg in cfgs:
                folder = root / cfg
                dib = read(folder / "dib.json")
                generation = (
                    "gen-"
                    + identity(
                        [digest(tape), dib["config"], digest(folder / "bars.parquet")]
                    )[:24]
                )
                key = dict(asset=asset, dib_config=cfg, generation=generation)
                stats = label_stream(folder, tape, key, max_bar_trades)
                streams.append(
                    dict(
                        **key,
                        **stats,
                        bars=dib["bars"],
                        tail_trades=dib["tail"]["num_trades"],
                    )
                )
        files = {
            str(p.relative_to(w)): digest(p)
            for p in sorted(w.rglob("*"))
            if p.is_file()
        }
        manifest = dict(
            version=1,
            spec=spec_data,
            sources=sources,
            streams=streams,
            files=files,
            code_sha256={
                **{
                    name: digest(ref("data_engine." + name).__file__)
                    for name in ("labels", "label_audit", "dib_configs", "label_output")
                },
                **{
                    p: digest(Path(__file__).with_name(p))
                    for p in ("preparation.py", "dib_worker.py", "importer.py")
                },
            },
        )
        write(w / "dataset.json", manifest)
        (w / "dataset.sha256").write_text(digest(w / "dataset.json") + "\n")
    return Path(output).resolve()
