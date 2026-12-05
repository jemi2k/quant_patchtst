"""Bounded public-feed qualification for an installed workstation on an eligible network."""

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from quant_patchtst.workstation.feeds import Binance
from quant_patchtst.workstation.store import ASSETS, Store, now


async def check(seconds):
    with TemporaryDirectory(prefix="quant-public-stream-") as temp:
        store = Store(Path(temp) / "capture.sqlite3")
        feed = Binance(store)
        task = asyncio.create_task(feed.run())
        result = dict(
            started_utc=datetime.now(timezone.utc).isoformat(),
            deadline_seconds=seconds,
            market="Binance USD-M perpetuals",
            passed=False,
        )
        loop = asyncio.get_running_loop()
        until = loop.time() + seconds
        try:
            while loop.time() < until:
                if task.done():
                    task.result()
                    break
                statuses = {}
                for asset in ASSETS:
                    s = store.current(asset)
                    mark = feed.marks.get(asset)
                    seen = feed.last_trade.get(asset)
                    book = feed.books.get(asset)
                    statuses[asset] = dict(
                        trade_continuity=s["status"] if s else "waiting",
                        trade_fresh=bool(seen and 0 <= now() - min(seen) < 10000),
                        mark_fresh=bool(mark and abs(now() - mark["event"]) < 5000),
                        l2_verified=bool(book and book.top()),
                    )
                result["instruments"] = statuses
                if all(
                    s["trade_continuity"] == "verified"
                    and s["trade_fresh"]
                    and s["mark_fresh"]
                    and s["l2_verified"]
                    for s in statuses.values()
                ):
                    result["passed"] = True
                    break
                await asyncio.sleep(0.25)
        except Exception as exc:
            result["error"] = str(exc)
            result["http_status"] = getattr(exc, "status", None)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            result["raw_counts"] = dict(
                store.db.execute("select feed,count(*) from raw group by feed")
            )
            store.db.close()
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--seconds", type=int, default=45, choices=range(5, 301), metavar="5..300"
    )
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = asyncio.run(check(args.seconds))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    sys.exit(0 if result["passed"] else 2)
