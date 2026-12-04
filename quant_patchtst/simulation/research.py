"""Slice the frozen Binance research tape by month without rebuilding DIBs."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re

from quant_patchtst.training.common import digest, ref
from .market import MarketData, join_streams, ordered, parquet_rows


def month_bounds(month):
    if not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", month):
        raise ValueError("use YYYY-MM")
    date = datetime.strptime(month, "%Y-%m").replace(tzinfo=timezone.utc)
    following = date.replace(
        year=date.year + int(date.month == 12), month=date.month % 12 + 1
    )
    return int(date.timestamp()) * 1000, int(following.timestamp()) * 1000


def completions(path, first, past):
    """Read count prefixes to locate the slice; project close prices only where needed."""
    import numpy as np
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    offset = index = 0
    for g in range(pf.num_row_groups):
        counts = pf.read_row_group(g, columns=["num_trades"])["num_trades"].to_numpy()
        if not len(counts):
            continue
        if (counts <= 0).any():
            raise ValueError("invalid DIB partition")
        ends = offset + np.cumsum(counts, dtype=np.int64) - 1
        lo, hi = np.searchsorted(ends, [first, past])
        if lo < hi:
            close = pf.read_row_group(g, columns=["close_time", "close"]).slice(
                int(lo), int(hi - lo)
            )
            for j, r in enumerate(close.to_pylist(), int(lo)):
                yield (
                    int(ends[j]),
                    index + j,
                    r["close_time"],
                    r["close"],
                    ends[j] - counts[j] + 1 < first,
                )
        offset = int(ends[-1]) + 1
        index += len(ends)
        if offset >= past:
            return


class ResearchMonth(MarketData):
    """One instrument and one complete development month in the original v2 layout."""

    def __init__(self, data_root, month, *, supplement=None):
        self.path = Path(data_root).resolve(strict=True)
        self.month = month
        self.bounds = month_bounds(month)
        if month >= "2025-10":
            raise ValueError("the research adapter accepts pre-holdout months only")
        self.supplement = Path(supplement).resolve(strict=True) if supplement else None

    def open(self, contracts, cfg):
        if len(contracts) != 1:
            raise ValueError(
                "independent monthly tapes lack a common cross-instrument capture order"
            )
        a, c = next(iter(contracts.items()))
        if c.quote_currency != "USDT" or not re.fullmatch(r"[A-Z0-9]+", a):
            raise ValueError("expected an original USDT instrument")
        hashes = {}

        def source(rel, expected=None):
            p = (self.path / rel).resolve(strict=True)
            if not p.is_relative_to(self.path):
                raise ValueError("research path escapes data root")
            h = digest(p)
            if expected is not None and h != expected:
                raise ValueError("research checksum mismatch: " + rel)
            hashes[rel] = (p, h)
            return p

        prefix = "labels/approved-v2/"
        freeze_path = source(prefix + "freeze.json")
        freeze = json.loads(freeze_path.read_bytes())
        manifest = json.loads(
            source("manifest.json", freeze["manifest_sha256"]).read_bytes()
        )
        gaps = json.loads(source(prefix + "gaps.json").read_bytes())
        if (
            gaps["status"] != "PASS"
            or gaps["freeze_sha256"] != hashes[prefix + "freeze.json"][1]
            or gaps["manifest_sha256"] != freeze["manifest_sha256"]
        ):
            raise ValueError("gap inventory differs from frozen research source")
        (stream,) = [
            s for s in freeze["streams"] if (s["asset"], s["dib_config"]) == (a, cfg)
        ]
        name = f"{a}-aggTrades-{self.month}.parquet"
        idx = stream["months"].index(name)
        first = 0
        for prior in stream["months"][:idx]:
            m = re.fullmatch(re.escape(a) + r"-aggTrades-(\d{4}-\d\d)\.parquet", prior)
            if not m:
                raise ValueError("invalid frozen month")
            entry = manifest[f"{a}/{m[1]}"]
            if entry["status"] != "ok":
                raise ValueError("missing preceding monthly row count")
            first += entry["rows"]
        entry = manifest[f"{a}/{self.month}"]
        tape = source(f"parquet/aggTrades/{a}/{name}")
        import pyarrow.parquet as pq

        if (
            entry["status"] != "ok"
            or pq.ParquetFile(tape).metadata.num_rows != entry["rows"]
            or ref("data_engine.ingest").parquet_content_hash(str(tape))
            != entry["parquet_content_hash"]
        ):
            raise ValueError("monthly trades fail frozen content identity")
        stem = f"{a}-{cfg}-dib.parquet"
        bars = source(
            f"bars/{a}/{cfg}/{stream['generation']}/{stem}", stream["artifacts"][stem]
        )
        inventory = gaps["assets"][a]
        flags = set()
        allowed = set()
        for k in (
            "id_jump",
            "unresolved",
            "allowed_duplicate",
            "time_inversion",
            "invalid_id_order",
        ):
            if not inventory["all_positions_recorded"][k]:
                raise ValueError("incomplete gap inventory")
            points = [
                v["current"]["ordinal_zero_based"]
                for v in inventory["events"][k]
                if v["current"]["file"] == name
            ]
            if points and k in ("time_inversion", "invalid_id_order"):
                raise ValueError("unorderable research tape")
            (allowed if k == "allowed_duplicate" else flags).update(points)

        def events():
            matched = completions(bars, first, first + entry["rows"])
            bar = next(matched, None)
            prev = None
            for ordinal, row in enumerate(
                parquet_rows(
                    tape, ["agg_trade_id", "transact_time", "price", "quantity"]
                ),
                first,
            ):
                trade_id = row["agg_trade_id"]
                t = row["transact_time"]
                if not self.bounds[0] <= t < self.bounds[1]:
                    raise ValueError("execution outside declared UTC month")
                if prev is not None and (
                    trade_id < prev or trade_id == prev and ordinal not in allowed
                ):
                    raise ValueError("unexpected aggregate trade ID order")
                gap = ordinal in flags or prev is not None and trade_id > prev + 1
                prev = trade_id
                e = dict(
                    asset=a,
                    kind="trade",
                    ts=t,
                    seq=ordinal,
                    price=row["price"],
                    quantity=row["quantity"],
                    gap=gap,
                )
                if bar and ordinal == bar[0]:
                    if (t, row["price"]) != bar[2:4]:
                        raise ValueError(
                            "research DIB close mismatches source execution"
                        )
                    if not bar[4]:
                        e["bar"] = dict(
                            index=bar[1],
                            dib_config=cfg,
                            generation=stream["generation"],
                        )
                    bar = next(matched, None)
                yield e
            if bar is not None:
                raise ValueError("monthly tape ended before expected close")

        return join_streams(hashes, [ordered(events())], self.supplement)
