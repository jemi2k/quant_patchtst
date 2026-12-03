"""Input preparation shared by both user entry points."""
from collections.abc import Mapping
from dataclasses import dataclass, fields
from numbers import Integral

import numpy as np


def windows(values, *, raw):
    if np.ma.isMaskedArray(values) and np.ma.getmaskarray(values).any():
        raise ValueError("masked observations are not complete windows")
    a = np.asarray(values)
    if a.dtype.kind not in "fiu":
        raise ValueError("expected an array of real numbers")
    if a.shape == (96,):
        a = a.reshape(1, 96, 1)
    elif a.ndim == 2 and a.shape[1] == 96:
        a = a[:, :, None]
    elif a.ndim != 3 or a.shape[1:] != (96, 1):
        raise ValueError("expected [96], [B,96] or [B,96,1]")
    if not len(a) or not np.isfinite(a).all():
        raise ValueError("windows must be nonempty and finite")
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        if raw:
            a = a.astype(np.float64, copy=False)
            if not np.all(a > 0):
                raise ValueError("raw closes must be positive in float64")
            a = np.log(a)
        a = np.array(a, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(a).all():
        raise ValueError("input cannot be represented in model precision")
    return a


@dataclass(frozen=True)
class WindowMetadata:
    """One row. Optional bar-level sequences are in the same order as the 96 values."""
    asset: str | None = None
    dib_config: str | None = None
    generation: str | None = None
    decision_bar_index: int | None = None
    decision_time: int | None = None  # UTC epoch milliseconds
    bar_indices: tuple[int, ...] | None = None
    close_times: tuple[int, ...] | None = None
    gap_flags: tuple[bool, ...] | None = None
    completed: tuple[bool, ...] | None = None


def _integer(x):
    return isinstance(x, Integral) and not isinstance(x, (bool, np.bool_)) and x >= 0


def _normalize(item, cfg):
    if isinstance(item, Mapping):
        item = WindowMetadata(**item)
    if not isinstance(item, WindowMetadata):
        raise ValueError("expected WindowMetadata or a mapping per window")
    d = {f.name: getattr(item, f.name) for f in fields(item)}
    for name in ("asset", "generation", "dib_config"):
        ident = d[name]
        if ident is not None and (not isinstance(ident, str) or not ident.strip()):
            raise ValueError(f"{name} must identify a single stream")
    if d["dib_config"] is not None and d["dib_config"] != cfg:
        raise ValueError("window DIB configuration differs from model")
    for name in ("decision_bar_index", "decision_time"):
        if d[name] is not None:
            if not _integer(d[name]):
                raise ValueError(f"invalid {name}")
            d[name] = int(d[name])
    if d["decision_bar_index"] is not None and d["decision_bar_index"] < 95:
        raise ValueError("decision index does not allow a complete window")
    for name in ("bar_indices", "close_times", "gap_flags", "completed"):
        if d[name] is None:
            continue
        seq = tuple(d[name])
        if len(seq) != 96:
            raise ValueError(f"{name} requires 96 values")
        if name in ("bar_indices", "close_times"):
            if not all(_integer(i) for i in seq):
                raise ValueError(f"invalid {name}")
            seq = tuple(map(int, seq))
            index = name == "bar_indices"
            if any((b != a + 1 if index else b < a) for a, b in zip(seq, seq[1:])):
                raise ValueError(f"invalid {name} order or continuity")
            key = "decision_bar_index" if index else "decision_time"
            if d[key] is not None and d[key] != seq[-1]:
                raise ValueError(f"{key} differs from last bar")
            d[key] = seq[-1]
        else:
            if not all(isinstance(v, (bool, np.bool_)) for v in seq):
                raise ValueError(f"{name} requires boolean flags")
            seq = tuple(map(bool, seq))
            if (name == "completed" and not all(seq)) or (name == "gap_flags" and any(seq)):
                raise ValueError("window includes an incomplete bar or known gap")
        d[name] = seq
    return WindowMetadata(**d)


def metadata_rows(metadata, n, cfg):
    if metadata is None:
        return None
    rows = (metadata,) if isinstance(metadata, (Mapping, WindowMetadata)) else tuple(metadata)
    if len(rows) != n:
        raise ValueError("provide exactly one metadata record per input window")
    return tuple(_normalize(row, cfg) for row in rows)
