"""Produce a deterministic synthetic trade tape, never labels or bars."""

from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from .common import stage, write


def example(output):
    n = 24000
    spec = dict(
        provider="synthetic-demo",
        quote_currency="USD",
        granularity="trade",
        columns={
            k: k
            for k in (
                "instrument",
                "price",
                "quantity",
                "event_order",
                "aggressor",
                "event_time_ms",
            )
        },
        side_format="signed",
        instruments={},
    )
    with stage(output) as w:
        for j, asset in enumerate(("DEMO_A", "DEMO_B")):
            rng = np.random.default_rng(605 + j)
            i = np.arange(n)
            price = (40 + j * 50) * np.exp(np.cumsum(rng.normal(0, 0.0003, n)))
            # Matched opposite-side trade pairs with varying sizes. Price evolves independently.
            pair = rng.choice([-1, 1], n // 2)
            side = np.column_stack((pair, -pair)).ravel()
            size = np.repeat(rng.lognormal(0, 0.7, n // 2), 2)
            t = 1704067200000 + i // 2 * 100 + j
            tbl = pa.table(
                dict(
                    instrument=pa.repeat(asset, n),
                    event_time_ms=t,
                    event_order=i,
                    price=price,
                    quantity=size / price,
                    aggressor=side.astype("int8"),
                )
            )
            files = []
            for k in range(2):
                name = f"{asset}-{k}.parquet"
                files.append(name)
                pq.write_table(
                    tbl.slice(k * n // 2, n // 2), w / name, row_group_size=8192
                )
            spec["instruments"][asset] = dict(files=files, sequence="contiguous")
        write(w / "spec.json", spec)
    return Path(output) / "spec.json"
