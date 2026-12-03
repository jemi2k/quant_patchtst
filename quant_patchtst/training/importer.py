"""Normalize explicit per-instrument file partitions; never infer trade direction."""

from pathlib import Path
import re

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .common import digest

SCHEMA = pa.schema(
    [
        ("instrument", pa.string()),
        ("event_time_ms", pa.int64()),
        ("event_order", pa.int64()),
        ("price", pa.float64()),
        ("quantity", pa.float64()),
        ("aggressor", pa.int8()),
        ("break_before", pa.bool_()),
    ]
)
REQUIRED = ("event_time_ms", "event_order", "price", "quantity", "aggressor")


def validate_spec(spec):
    if set(spec) != {
        "provider",
        "quote_currency",
        "granularity",
        "columns",
        "side_format",
        "instruments",
    }:
        raise ValueError("unexpected or missing dataset specification fields")
    if not isinstance(spec["provider"], str) or not spec["provider"].strip():
        raise ValueError("provider is required")
    if spec["quote_currency"] not in ("USD", "USDT", "USDC") or spec[
        "granularity"
    ] not in ("trade", "same_price_same_side_aggregate"):
        raise ValueError("unsupported quote unit or tape granularity")
    cols = spec["columns"]
    if (
        not set(REQUIRED) <= set(cols) <= set(REQUIRED) | {"instrument"}
        or not all(isinstance(v, str) and v for v in cols.values())
        or len(set(cols.values())) != len(cols)
    ):
        raise ValueError("invalid column mapping")
    if spec["side_format"] not in ("signed", "buyer_maker"):
        raise ValueError("declare aggressor mapping")
    if not isinstance(spec["instruments"], dict) or not spec["instruments"]:
        raise ValueError("expected instrument partitions")
    for name, item in spec["instruments"].items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", name):
            raise ValueError("invalid instrument id")
        if (
            not {"files", "sequence"}
            <= set(item)
            <= {"files", "sequence", "base_multiplier", "known_gaps"}
        ):
            raise ValueError(f"{name}: invalid partition specification")
        if (
            not isinstance(item["files"], list)
            or not item["files"]
            or not all(isinstance(p, str) and p for p in item["files"])
        ):
            raise ValueError("ordered list of expected partitions required")
        if item["sequence"] not in ("contiguous", "monotone", "timestamp_tiebreak"):
            raise ValueError("unknown event order policy")
        mult = item.get("base_multiplier", 1)
        if type(mult) not in (int, float) or not np.isfinite(mult) or mult <= 0:
            raise ValueError("invalid linear-contract multiplier")
        for a, b in item.get("known_gaps", []):
            if type(a) != int or type(b) != int or not 0 <= a < b:
                raise ValueError(
                    "known gaps must be UTC half-open millisecond intervals"
                )


def _ints(a, time=False):
    if time and pa.types.is_timestamp(a.type):
        if a.type.tz not in ("UTC", "+00:00"):
            raise ValueError("timestamp needs explicit UTC timezone")
        a = pc.cast(a, pa.timestamp("ms", tz="UTC"), safe=True)
    elif not pa.types.is_integer(a.type):
        raise ValueError("expected integer sequence or UTC milliseconds")
    return pc.cast(a, pa.int64(), safe=True).to_numpy(zero_copy_only=False)


def normalize(root, spec, asset, dest, batch_size=65536):
    item, cols = spec["instruments"][asset], spec["columns"]
    sources = []
    count = breaks = 0
    last_t = last_id = None
    first = None
    seen = set()
    with pq.ParquetWriter(dest, SCHEMA, compression="zstd") as writer:
        for name in item["files"]:
            path = (root / name).resolve(strict=True)
            if path in seen:
                raise ValueError(f"repeated partition: {name}")
            seen.add(path)
            sha = digest(path)
            n = 0
            pf = pq.ParquetFile(path)
            if not set(cols.values()) <= set(pf.schema_arrow.names):
                raise ValueError(f"{name}: missing required columns")
            for batch in pf.iter_batches(
                batch_size=batch_size, columns=list(cols.values())
            ):
                if not len(batch):
                    continue
                a = {k: batch.column(v) for k, v in cols.items()}
                if any(v.null_count for v in a.values()):
                    raise ValueError(f"{name} at row {n}: null trade")
                if (
                    "instrument" in a
                    and not pc.all(pc.equal(a["instrument"], asset)).as_py()
                ):
                    raise ValueError(f"{name}: mixed/wrong instrument")
                t, order = _ints(a["event_time_ms"], True), _ints(a["event_order"])
                pt = np.r_[t[0] if last_t is None else last_t, t[:-1]]
                po = np.r_[
                    int(order[0]) - 1 if last_id is None else last_id, order[:-1]
                ]
                if (
                    (t < 0).any()
                    or (order < 0).any()
                    or (t < pt).any()
                    or ((t == pt) & (order <= po)).any()
                ):
                    raise ValueError(
                        f"{asset}/{name} at batch row {n}: duplicate or regressing event key"
                    )
                if item["sequence"] != "timestamp_tiebreak" and (order <= po).any():
                    raise ValueError(f"{name}: sequence regressed")
                gap = (
                    (order - po > 1)
                    if item["sequence"] == "contiguous"
                    else np.zeros(len(t), bool)
                )
                for lo, hi in item.get("known_gaps", []):
                    gap |= (t >= lo) & (pt < hi)
                values = []
                for field in ("price", "quantity"):
                    col = a[field]
                    if not (
                        pa.types.is_integer(col.type)
                        or pa.types.is_floating(col.type)
                        or pa.types.is_decimal(col.type)
                    ):
                        raise ValueError("price/quantity must be numeric")
                    values.append(
                        pc.cast(col, pa.float64()).to_numpy(zero_copy_only=False)
                    )
                p, q = values
                q = q * item.get("base_multiplier", 1)
                if not (np.isfinite(p * q) & (p > 0) & (q > 0) & (p * q > 0)).all():
                    raise ValueError(f"{name}: invalid price, quantity or notional")
                side = a["aggressor"]
                if spec["side_format"] == "buyer_maker":
                    if side.type != pa.bool_():
                        raise ValueError("buyer_maker must be boolean")
                    side = np.where(side.to_numpy(zero_copy_only=False), -1, 1)
                else:
                    side = _ints(side)
                    if not np.isin(side, [-1, 1]).all():
                        raise ValueError("unknown aggressor side")
                writer.write_table(
                    pa.Table.from_arrays(
                        [
                            pa.repeat(asset, len(t)),
                            t,
                            order,
                            p,
                            q,
                            side.astype("int8"),
                            gap,
                        ],
                        schema=SCHEMA,
                    )
                )
                if first is None:
                    first = int(t[0])
                last_t, last_id = int(t[-1]), int(order[-1])
                n += len(t)
                breaks += int(gap.sum())
            if n == 0 or sha != digest(path):
                raise ValueError(f"{name}: empty or modified source")
            sources.append(dict(file=name, rows=n, sha256=sha))
            count += n
    return dict(
        rows=count,
        first_ms=first,
        last_ms=last_t,
        breaks=breaks,
        files=sources,
        coverage="declared files verified; completeness beyond provider evidence is unknown",
    )
