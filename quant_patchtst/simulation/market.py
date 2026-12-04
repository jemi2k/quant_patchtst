"""Read-only canonical execution events and Phase 6 completed-bar adapter."""

from collections import deque
import heapq
import json
from pathlib import Path
import math

from quant_patchtst.training.common import digest
from .config import integer, number


def json_events(path):
    with path.open(encoding="utf8") as f:
        for i, line in enumerate(f, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected object")
                yield row
            except ValueError as e:
                raise ValueError(f"{path.name} line {i}: {e}") from e


def key(row):
    return integer(row["ts"]), integer(row["seq"])


def ordered(rows):
    prev = None
    for r in rows:
        k = key(r)
        if prev is not None and k <= prev:
            raise ValueError("duplicate or regressing event key")
        prev = k
        yield r


def parquet_rows(path, names):
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=names):
        yield from batch.to_pylist()


def prepared_tape(asset, cfg, stream, tape, bars):
    trades = parquet_rows(
        tape,
        [
            "instrument",
            "event_time_ms",
            "event_order",
            "price",
            "quantity",
            "break_before",
        ],
    )
    rows = parquet_rows(bars, ["close", "close_time", "num_trades"])
    bar = next(rows, None)
    i = n = tail = 0
    for t in trades:
        if t["instrument"] != asset:
            raise ValueError("wrong instrument in prepared tape")
        e = dict(
            ts=t["event_time_ms"],
            seq=t["event_order"],
            asset=asset,
            kind="trade",
            price=t["price"],
            quantity=t["quantity"],
            gap=t["break_before"],
        )
        if bar is None:
            tail += 1
        else:
            n += 1
            if n == bar["num_trades"]:
                if bar["close_time"] != e["ts"] or bar["close"] != e["price"]:
                    raise ValueError("DIB close differs from completing execution")
                e["bar"] = dict(
                    index=i, generation=stream["generation"], dib_config=cfg
                )
                i += 1
                n = 0
                bar = next(rows, None)
        yield e
    if bar is not None or i != stream["bars"] or tail != stream["tail_trades"]:
        raise ValueError("DIB/tail count differs from prepared tape")


class MarketData:
    """Local source. JSONL has a common capture order; prepared streams have local order."""

    def __init__(self, path, *, prepared_config=None, supplement=None):
        self.path = Path(path).resolve(strict=True)
        self.cfg = prepared_config
        self.supplement = Path(supplement).resolve(strict=True) if supplement else None
        if (
            self.path.is_dir() != (self.cfg is not None)
            or self.supplement
            and not self.cfg
        ):
            raise ValueError(
                "use a JSONL tape or select a prepared directory and configuration"
            )

    def open(self, contracts, cfg):
        hashes = {}

        def verify(name, path, expected=None):
            value = digest(path)
            if expected is not None and value != expected:
                raise ValueError("market source checksum mismatch: " + name)
            hashes[name] = (path, value)

        if self.cfg is None:
            verify("events", self.path)
            return hashes, ordered(json_events(self.path))
        if cfg != self.cfg:
            raise ValueError("model differs from selected DIB configuration")
        manifest = self.path / "dataset.json"
        verify(
            "dataset.json", manifest, (self.path / "dataset.sha256").read_text().strip()
        )
        m = json.loads(manifest.read_bytes())
        streams = []
        for a, c in contracts.items():
            if c.quote_currency != m["spec"]["quote_currency"]:
                raise ValueError("prepared quote currency mismatch")
            match = [
                s for s in m["streams"] if s["asset"] == a and s["dib_config"] == cfg
            ]
            if len(match) != 1:
                raise ValueError(
                    "missing or ambiguous prepared instrument/configuration"
                )
            files = []
            for name in (f"{a}/trades.parquet", f"{a}/{cfg}/bars.parquet"):
                p = (self.path / name).resolve(strict=True)
                if not p.is_relative_to(self.path):
                    raise ValueError("prepared source escapes directory")
                verify(name, p, m["files"][name])
                files.append(p)
            streams.append(ordered(prepared_tape(a, cfg, match[0], *files)))
        return join_streams(hashes, streams, self.supplement)


def join_streams(hashes, streams, supplement):
    if supplement:
        hashes["supplement"] = (supplement, digest(supplement))

        def extra():
            for r in ordered(json_events(supplement)):
                if r["kind"] == "trade":
                    raise ValueError("supplement duplicates trade stream")
                yield r

        streams.append(extra())

    def tagged(it, source):
        for r in it:
            yield (r["ts"], source, r)

    def merged():
        prior = None
        for ts, src, r in heapq.merge(
            *(tagged(it, j) for j, it in enumerate(streams)), key=lambda x: x[:2]
        ):
            if prior and prior[0] == ts and prior[1] != src:
                raise ValueError(
                    "same-ms cross-feed order unknown; supply a source-ordered unified tape"
                )
            prior = (ts, src)
            yield r

    return hashes, merged()


class Windows:
    def __init__(self, model):
        self.model = model
        self.cfg = model.metadata["dib_config"]
        self.closes = deque(maxlen=96)
        self.times = deque(maxlen=96)
        self.index = None
        self.generation = None
        self.dirty = False

    def gap(self):
        self.closes.clear()
        self.times.clear()
        self.dirty = True

    def close(self, e, active):
        b = e["bar"]
        i = integer(b["index"])
        if (
            b["dib_config"] != self.cfg
            or not isinstance(b["generation"], str)
            or not b["generation"]
        ):
            raise ValueError("invalid DIB stream identity")
        if self.index is not None and (
            i != self.index + 1 or b["generation"] != self.generation
        ):
            raise ValueError("DIB sequence or generation changed")
        self.index = i
        self.generation = b["generation"]
        if self.dirty:
            self.dirty = False
            return None
        price = float(number(e["price"]))
        if not math.isfinite(price) or price <= 0:
            raise ValueError("invalid DIB close")
        self.closes.append(price)
        self.times.append(e["ts"])
        if not active or len(self.closes) < 96:
            return None
        meta = dict(
            asset=e["asset"],
            generation=self.generation,
            dib_config=self.cfg,
            decision_bar_index=i,
            decision_time=e["ts"],
            close_times=tuple(self.times),
            bar_indices=tuple(range(i - 95, i + 1)),
        )
        pred = self.model.predict_from_closes(closes=list(self.closes), metadata=meta)
        return {k: float(v[0]) for k, v in pred.scores.items()}
