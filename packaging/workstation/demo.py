"""Build the shipped, synthetic wire recording with the Phase 6 price/flow generator."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq
from quant_patchtst.training.synthetic import example


def write(path):
    with TemporaryDirectory() as tmp:
        spec = example(Path(tmp) / "input")
        records = json.loads(Path(spec).read_text())
        # A complete two-instrument recording. Preserve the original deterministic
        # quantities and directions; use demo symbol aliases for the public codec.
        streams = []
        for symbol, (name, src) in zip(
            ("ETHUSDT", "SOLUSDT"), records["instruments"].items()
        ):
            events = []
            for f in src["files"]:
                for r in pq.read_table(Path(spec).parent / f).to_pylist():
                    i, t = r["event_order"], r["event_time_ms"]
                    events.append(
                        (
                            t,
                            symbol,
                            i,
                            dict(
                                e="aggTrade",
                                E=t + 2,
                                T=t,
                                s=symbol,
                                a=i,
                                p=str(r["price"]),
                                q=str(r["quantity"]),
                                f=i,
                                l=i,
                                m=r["aggressor"] < 0,
                            ),
                        )
                    )
            streams.extend(events)
        with (
            path.open("wb") as raw,
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out,
        ):
            for _, _, _, e in sorted(streams):
                out.write((json.dumps(e, separators=(",", ":")) + "\n").encode())


if __name__ == "__main__":
    write(
        Path(__file__).resolve().parents[2]
        / "quant_patchtst/workstation/resources/demo.jsonl.gz"
    )
