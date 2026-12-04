"""Verified development-period example, with original exchange transaction times."""

import json
from pathlib import Path

from quant_patchtst.training.common import digest
from .store import wire

ROOT = Path(__file__).with_name("resources")
RECEIPT = ROOT / "market-example.json"
RECEIPT_SHA = "8b813e4dd120c558ac515bef8a48a0ba672a4ee265c3dd22482c068465d5bbcf"


def example():
    if digest(RECEIPT) != RECEIPT_SHA:
        raise ValueError("market example receipt hash mismatch")
    return json.loads(RECEIPT.read_bytes())


def events(offset):
    import pyarrow.parquet as pq

    spec = example()
    path = ROOT / "eth-202001.parquet"
    if digest(path) != spec["recording_sha256"]:
        raise ValueError("market recording hash mismatch")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
        if offset >= len(batch):
            offset -= len(batch)
            continue
        batch = batch.slice(offset)
        offset = 0
        yield [
            wire(
                dict(
                    e="aggTrade",
                    s="ETHUSDT",
                    a=r["agg_trade_id"],
                    T=r["transact_time"],
                    p=r["price"],
                    q=r["quantity"],
                    f=r["first_trade_id"],
                    l=r["last_trade_id"],
                    m=r["is_buyer_maker"],
                )
            )
            for r in batch.to_pylist()
        ]
    if offset:
        raise ValueError("archive cursor exceeds recording")


def preview(processor, spec):
    info = example()
    if spec["cfg"] != info["cfg"]:
        raise ValueError("Recorded 96-bar preview uses fixed5k")
    meta = dict(
        asset=info["asset"],
        dib_config=info["cfg"],
        generation=info["generation"],
        bar_indices=range(96),
        close_times=info["times"],
    )
    p = processor.model(spec).predict_from_closes(closes=info["closes"], metadata=meta)
    return dict(
        scores={k: float(v[0]) for k, v in p.scores.items()},
        model_id=p.model_id,
        decision_time=info["times"][-1],
        last_agg_id=info["preview_end_id"],
    )
