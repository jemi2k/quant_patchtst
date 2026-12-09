"""Chart replay from the signed-off ETH recording, using the production DIB worker."""

import numpy as np
import pyarrow.parquet as pq

from .. import archive
from ..store import digest


class Recording:
    def __init__(self, worker):
        spec = archive.example()
        path = archive.ROOT / "eth-202001.parquet"
        if digest(path.read_bytes()) != spec["recording_sha256"]:
            raise ValueError("ETH recording checksum differs")
        table = pq.read_table(path)
        ids = table["agg_trade_id"].to_numpy()
        self.times = table["transact_time"].to_numpy()
        self.prices = table["price"].to_numpy()
        if (
            len(ids) != spec["records"]
            or ids[0] != spec["first_id"]
            or ids[-1] != spec["last_id"]
            or np.any(np.diff(ids) != 1)
            or np.any(np.diff(self.times) < 0)
        ):
            raise ValueError("ETH recording sequence differs")
        self.asset = spec["asset"]
        self.first = spec["first_id"]
        self.sid = "eth-replay-" + digest(
            spec["recording_sha256"] + worker.info["kernel"]
        )
        self.bars = {cfg: [] for cfg in worker.info["configs"]}
        worker.call("restore", self.sid, states={}, kernel=worker.info["kernel"])
        quantities = table["quantity"].to_numpy()
        maker = table["is_buyer_maker"].to_numpy()
        try:
            for start in range(0, len(ids), 2048):
                part = slice(start, start + 2048)
                trades = list(
                    zip(
                        self.prices[part].tolist(),
                        quantities[part].tolist(),
                        maker[part].tolist(),
                        self.times[part].tolist(),
                    )
                )
                out = worker.call("apply", self.sid, trades=trades, checkpoint=False)
                for cfg, state in out["output"].items():
                    self.bars[cfg].extend(state["bars"])
        finally:
            worker.call("drop", self.sid)
        prefix = self.bars[spec["cfg"]][:96]
        if (
            [b["close"] for b in prefix] != spec["closes"]
            or [b["close_time"] for b in prefix] != spec["times"]
            or self.first + prefix[-1]["last_ordinal"] != spec["preview_end_id"]
        ):
            raise ValueError("Replay disagrees with verified 96-close example")
        # Open on 96 observed closes. Generate can immediately score the selected window.
        self.cursor = prefix[-1]["last_ordinal"]
        self.boundaries = {}

    def candles(self, seconds, before, after, limit):
        if seconds not in self.boundaries:
            keys = self.times // (seconds * 1000) * seconds
            starts = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
            self.boundaries[seconds] = keys[starts], starts
        keys, starts = self.boundaries[seconds]
        end = int(np.searchsorted(starts, self.cursor, side="right"))
        if before is not None:
            end = min(end, int(np.searchsorted(keys, before)))
        start = max(0, end - limit)
        if after is not None:
            start = int(np.searchsorted(keys[:end], after))
            end = min(end, start + limit)
        result = []
        for i in range(start, end):
            stop = min(
                self.cursor + 1,
                starts[i + 1] if i + 1 < len(starts) else len(self.prices),
            )
            prices = self.prices[starts[i] : stop]
            result.append(
                dict(
                    time=int(keys[i]),
                    utc=int(keys[i]) * 1000,
                    open=float(prices[0]),
                    high=float(prices.max()),
                    low=float(prices.min()),
                    close=float(prices[-1]),
                )
            )
        return result
