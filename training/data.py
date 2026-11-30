"""Materialize development-only PatchTST windows for one frozen CPCV fold."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from data_engine.cpcv_split import LOOKBACK
from training.weighting import fold_weights


@dataclass(frozen=True)
class DevelopmentCloses:
    asset: str
    dib_config: str
    generation: str
    holdout_start_ms: int
    close_times: np.ndarray
    log_closes: np.ndarray


def load_development_closes(manifest, config):
    """Verify source bytes, then project only development close timestamps and prices.

    Source paths point to the explicit DIB generation. The Parquet predicate is
    applied at the source reader; no holdout index or historical label file is
    opened. Previously independently verified gap-clean indicators come from
    the checksummed development fold membership.
    """
    cutoff = int(manifest["holdout_start_ms"])
    if config not in manifest["configs"]:
        raise ValueError("unknown DIB configuration")
    sources = {}
    for record in manifest["sources"]:
        if record["dib_config"] != config:
            continue
        asset = record["asset"]
        if asset in sources:
            raise ValueError("duplicate frozen source for asset/configuration")
        path = Path(record["bars_path"])
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(4 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != record["dib_sha256"]:
            raise ValueError(f"DIB checksum mismatch for {asset}/{config}")
        bars = pq.read_table(path, columns=["close_time", "close"], filters=[("close_time", "<", cutoff)])
        if any(bars[name].null_count for name in bars.column_names):
            raise ValueError("null DIB close metadata")
        times = bars["close_time"].to_numpy()
        prices = bars["close"].to_numpy().astype(np.float64, copy=False)
        if (times.dtype.kind not in "iu" or np.any(times >= cutoff) or np.any(times[1:] < times[:-1]) or
                not np.all(np.isfinite(prices) & (prices > 0))):
            raise ValueError("invalid development DIB close or chronological order")
        log_closes = np.log(prices).astype(np.float32)
        times.setflags(write=False)
        log_closes.setflags(write=False)
        sources[asset] = DevelopmentCloses(asset, config, record["generation"], cutoff, times, log_closes)
    if not sources:
        raise ValueError("configuration has no recorded DIB sources")
    return sources


def _required(table, field):
    array = table[field]
    if array.null_count:
        raise ValueError("unexpected missing " + field)
    return array.to_numpy()


class FoldData:
    """A condition-specific view of the same ordered union of supervised fold rows."""

    def __init__(self, trade_sources, union_table, tasks, device, training=True):
        self.tasks = tuple(tasks)
        if self.tasks not in (("long", "short"), ("long",), ("short",)):
            raise ValueError("unexpected model task order")
        self.device = torch.device(device)
        self.union_size = len(union_table)
        valid = np.column_stack([_required(union_table, head + "_valid") for head in self.tasks])
        if valid.dtype != np.bool_:
            raise ValueError("effective head masks must be boolean")
        keep = valid.any(axis=1)
        self.union_positions = np.flatnonzero(keep)
        self.table = union_table.filter(pa.array(keep)) if not keep.all() else union_table
        count = len(self.table)
        if not count and training:
            raise ValueError("empty training fold for the selected tasks")

        asset_values = _required(self.table, "asset")
        configs = _required(self.table, "dib_config")
        generations = _required(self.table, "generation")
        needed = {"decision_bar_index", "input_first_bar_index", "input_last_bar_index", "decision_time",
                  "input_first_time", "input_last_time", "complete_window", "group"}
        data = {k: _required(self.table, k) for k in needed}
        if (data["complete_window"].dtype != np.bool_ or not data["complete_window"].all() or
                np.any((data["group"] < 1) | (data["group"] > 8))):
            raise ValueError("fold contains a holdout row or an incomplete window")
        if len({s.dib_config for s in trade_sources.values()}) != 1:
            raise ValueError("development sources mix DIB configurations")
        x = np.empty((count, LOOKBACK, 1), dtype=np.float32)
        offsets = np.arange(1 - LOOKBACK, 1, dtype=np.int64)
        for asset in np.unique(asset_values):
            positions = np.flatnonzero(asset_values == asset)
            s = trade_sources.get(asset)
            if (s is None or s.asset != asset or np.any(configs[positions] != s.dib_config) or
                    np.any(generations[positions] != s.generation)):
                raise ValueError("fold sample and DIB identity disagree")
            last = data["decision_bar_index"][positions]
            first = last - LOOKBACK + 1
            if (last.dtype.kind not in "iu" or len(np.unique(last)) != len(last) or
                    np.any(last < LOOKBACK - 1) or np.any(last >= len(s.close_times))):
                raise ValueError("duplicate sample or incomplete DIB window")
            for key, values in (("input_first_bar_index", first), ("input_last_bar_index", last),
                                ("input_first_time", s.close_times[first]), ("input_last_time", s.close_times[last]),
                                ("decision_time", s.close_times[last])):
                if not np.array_equal(data[key][positions], values):
                    raise ValueError("fold/DIB mismatch in " + key)
            if np.any(s.close_times[last] >= s.holdout_start_ms):
                raise ValueError("development window reaches holdout")
            # Limit the temporary index matrix even for the densest ETH folds.
            for offset in range(0, len(positions), 8192):
                rows = positions[offset:offset + 8192]
                endings = data["decision_bar_index"][rows]
                x[rows, :, 0] = s.log_closes[endings[:, None] + offsets]

        labels = []
        cutoff, = {s.holdout_start_ms for s in trade_sources.values()}
        for head in self.tasks:
            mask = _required(self.table, head + "_valid")
            target, end = self.table[head + "_label"], self.table[head + "_end_time"]
            start = _required(self.table, head + "_start_time")
            if (not np.array_equal(pc.is_valid(target).to_numpy(), mask) or
                    not np.array_equal(pc.is_valid(end).to_numpy(), mask) or
                    not np.array_equal(start, data["decision_time"])):
                raise ValueError("effective task mask, target or event metadata disagree")
            endings = pc.drop_null(end).to_numpy()
            if np.any(endings < start[mask]) or np.any(endings >= cutoff):
                raise ValueError("invalid development event interval")
            y = pc.cast(target, pa.float32()).to_numpy()
            if not np.all(np.isin(y[mask], (0., 1.))):
                raise ValueError("nonbinary supervised label")
            labels.append(y)
        self.x = torch.from_numpy(x).to(self.device)
        self.weights = fold_weights(self.table, self.tasks) if training else None
        if training:
            self._y = torch.from_numpy(np.column_stack(labels)).to(self.device)
            self._valid = torch.from_numpy(valid[keep]).to(self.device)
            self._w = torch.from_numpy(self.weights.weights).to(self.device)

    def __len__(self):
        return len(self.table)

    def batch(self, indices):
        if self.weights is None:
            raise ValueError("inference views have no training weights")
        rows = torch.as_tensor(indices, dtype=torch.long, device=self.device)
        return tuple(t.index_select(0, rows) for t in (self.x, self._y, self._valid, self._w))
