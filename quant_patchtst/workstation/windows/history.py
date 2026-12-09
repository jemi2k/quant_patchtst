"""Prepend a verified REST prefix to a new, still-unprocessed Windows live tape."""

import asyncio
import json
import sqlite3

import aiohttp

from ..feeds import RetryAfter
from ..store import digest, now, signature, wire


def verified_page(page, symbol, first, right):
    """The inclusive last REST execution must match the known right-hand anchor."""
    rows = [signature(dict(event, e="aggTrade"), rest=True) for event in page]
    if any(event.get("s", symbol) != symbol for event in page):
        raise ValueError("wrong historical instrument")
    if not rows or rows[-1] != right or rows[0][0] != first:
        raise ValueError("missing or conflicting historical overlap")
    for i, (agg, stamp, _) in enumerate(rows):
        if agg != first + i or (i and rows[i - 1][1] > stamp):
            raise ValueError("gap or time inversion in historical executions")
    return rows


def enough_history(path, worker, sid, cfg):
    """Measure completed bars with the qualified worker, including captured live trades."""
    db = sqlite3.connect(path)
    probe = "history-probe"
    try:
        worker.call("restore", probe, states={}, kernel=worker.info["kernel"])
        count = 0
        with db:
            db.execute("BEGIN")
            for table in ("chart_prefix", "tape"):
                cursor = db.execute(
                    f"SELECT signature FROM {table} WHERE stream=? ORDER BY a", (sid,)
                )
                while rows := cursor.fetchmany(2048):
                    trades = []
                    for (sig,) in rows:
                        t, p, q, m, _, _ = json.loads(sig)
                        trades.append([p, q, m, t])
                    out = worker.call("apply", probe, trades=trades, checkpoint=False)
                    count += len(out["output"][cfg]["bars"])
                    if count >= 96:
                        return True
        return False
    finally:
        db.close()
        worker.call("drop", probe)


async def warm_history(service):
    """Live capture continues during REST fetches. The production worker starts after promotion."""
    store, asset = service.s, service.asset
    db = store.db
    db.execute("CREATE TABLE IF NOT EXISTS chart_prefix AS SELECT * FROM tape WHERE 0")
    db.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS chart_prefix_id ON chart_prefix(stream,a)"
    )
    # An interrupted, unpublished prefix never changes the live tape or its worker ordinals.
    with db:
        db.execute("DELETE FROM chart_prefix")
    while service.running:
        row = store.current(asset)
        if row and (row["done"] or row["status"] == "quarantined"):
            return
        if row and row["first"] is not None and row["status"] == "verified":
            break
        await asyncio.sleep(0.1)
    else:
        return
    sid, first = row["id"], row["first"]
    if store.setting("chart_history_sealed") == sid:
        return
    anchor = db.execute(
        "SELECT * FROM tape WHERE stream=? AND a=?", (sid, first)
    ).fetchone()
    if digest(wire(tuple(anchor)[:-1])) != anchor["sha"]:
        raise ValueError("damaged live anchor")
    right = (first, anchor["t"], anchor["signature"])
    next_probe = 8192
    usable = True
    try:
        while service.running and right[0] > 0:
            current = store.current(asset)
            if current["id"] != sid or current["status"] == "quarantined":
                return
            service.history_status = (
                f"Loading verified trade history · {first - right[0]:,} executions"
            )
            start = max(0, right[0] - 999)
            page = await service.feed.rest(
                "aggTrades", symbol=asset, fromId=start, limit=right[0] - start + 1
            )
            if not page:
                raise LookupError("exchange history exhausted")
            raw = wire(dict(e="rest_page", s=asset, fromId=start, data=page))
            store.capture([("rest_page", now(), raw)])
            raw_id = db.execute("SELECT last_insert_rowid()").fetchone()[0]
            rows = verified_page(page, asset, start, right)
            batch = [(sid, a, t, sig, raw_id, "catch-up") for a, t, sig in rows[:-1]]
            with db:
                db.executemany(
                    "INSERT INTO chart_prefix VALUES(?,?,?,?,?,?,?)",
                    ((*r, digest(wire(r))) for r in batch),
                )
            right = rows[0]
            if current["last"] - start + 1 >= next_probe:
                cfg = "fixed5k"  # Stable startup anchor regardless of model selection.
                if await service.background(
                    enough_history, service.path, service.proc.worker, sid, cfg
                ):
                    break
                next_probe = 2 * (current["last"] - start + 1)
            # Respect the public endpoint budget. Retry-After is shared with the depth feed.
            await asyncio.sleep(0.6)
    except (aiohttp.ClientError, asyncio.TimeoutError, RetryAfter, LookupError) as exc:
        service.history_notice = (
            "Historical retrieval unavailable; continuing warm-up from verified trades. "
            + str(exc)
        )
    except (TypeError, ValueError, ArithmeticError) as exc:
        usable = False
        service.history_notice = (
            "Historical overlap rejected; using live warm-up. " + str(exc)
        )
    finally:
        service.history_status = ""
    if not service.running:
        return
    with db:
        db.execute("BEGIN IMMEDIATE")
        current = store.current(asset)
        if current["id"] == sid and current["first"] == first and current["done"] == 0:
            if usable and right[0] < first and current["status"] != "quarantined":
                db.execute(
                    "INSERT INTO tape SELECT * FROM chart_prefix WHERE stream=?", (sid,)
                )
                db.execute("UPDATE stream SET first=? WHERE id=?", (right[0], sid))
            store.put("chart_history_sealed", sid)
        db.execute("DELETE FROM chart_prefix")
