"""Package the first 248,000 contiguous Jan 2020 ETH observations and a verified 96-close preview."""

from pathlib import Path
import json
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from quant_patchtst.training.common import digest


def build(root, dest):
    raw = root / "data/parquet/aggTrades/ETHUSDT/ETHUSDT-aggTrades-2020-01.parquet"
    bars = (root / "data/bars/ETHUSDT/fixed5k/current").resolve(strict=True)
    batch = next(pq.ParquetFile(raw).iter_batches(batch_size=248000))
    ids = batch.column("agg_trade_id").to_numpy()
    ts = batch.column("transact_time").to_numpy()
    assert len(ids) == 248000 and (np.diff(ids) == 1).all() and (np.diff(ts) >= 0).all()
    prefix = next(
        pq.ParquetFile(next(bars.glob("*.parquet"))).iter_batches(batch_size=96)
    ).to_pylist()
    ends = np.cumsum([b["num_trades"] for b in prefix]) - 1
    closes = [b["close"] for b in prefix]
    times = [b["close_time"] for b in prefix]
    np.testing.assert_array_equal(batch.column("price").to_numpy()[ends], closes)
    np.testing.assert_array_equal(ts[ends], times)
    p = dest / "eth-202001.parquet"
    pq.write_table(
        pa.Table.from_batches([batch]), p, compression="zstd", row_group_size=8192
    )
    (dest / "market-example.json").write_text(
        json.dumps(
            dict(
                asset="ETHUSDT",
                cfg="fixed5k",
                generation=bars.name,
                source=raw.name,
                source_sha256=digest(raw),
                recording_sha256=digest(p),
                records=len(ids),
                first_id=int(ids[0]),
                last_id=int(ids[-1]),
                preview_end_id=int(ids[ends[-1]]),
                closes=closes,
                times=times,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    build(root, root / "quant_patchtst/workstation/resources")
