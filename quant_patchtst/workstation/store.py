"""Durable raw capture, verified canonical tape and idempotent derived outputs."""

import hashlib
import json
import math
import sqlite3
import shutil
import time
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

ASSETS = (
    "ETHUSDT",
    "SOLUSDT",
    "AVAXUSDT",
    "NEARUSDT",
    "SUIUSDT",
    "APTUSDT",
    "LINKUSDT",
)
SCHEMA = """
CREATE TABLE IF NOT EXISTS raw(id INTEGER PRIMARY KEY, feed TEXT, received INTEGER, payload TEXT, sha TEXT);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT);
CREATE TABLE IF NOT EXISTS stream(id TEXT PRIMARY KEY,asset TEXT, active INTEGER, first INTEGER,last INTEGER,
 status TEXT,reason TEXT,done INTEGER DEFAULT 0, checkpoint_n INTEGER DEFAULT 0, checkpoint BLOB,
 checkpoint_hash TEXT,kernel TEXT,tail TEXT DEFAULT '{}');
CREATE UNIQUE INDEX IF NOT EXISTS active_asset ON stream(asset) WHERE active=1;
CREATE TABLE IF NOT EXISTS tape(stream TEXT,a INTEGER,t INTEGER,signature TEXT,raw_id INTEGER,origin TEXT,sha TEXT NOT NULL,
 PRIMARY KEY(stream,a)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS pending(stream TEXT,a INTEGER,signature TEXT,raw_id INTEGER,
 PRIMARY KEY(stream,a)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS bar(stream TEXT,cfg TEXT,idx INTEGER,body TEXT,sha TEXT,
 PRIMARY KEY(stream,cfg,idx)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS job(stream TEXT,cfg TEXT,idx INTEGER,model TEXT,selection TEXT,origin TEXT,
 PRIMARY KEY(stream,cfg,idx,model)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS signal(stream TEXT,cfg TEXT,idx INTEGER,model TEXT,body TEXT,
 PRIMARY KEY(stream,cfg,idx,model));
CREATE TABLE IF NOT EXISTS incident(id INTEGER PRIMARY KEY,ts INTEGER,asset TEXT,message TEXT);
"""


def now():
    return time.time_ns() // 1_000_000


def wire(obj):
    return json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
    )


def digest(text):
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


def integer(x):
    if type(x) is not int or not 0 <= x < 2**63:
        raise ValueError("invalid unsigned event field")
    return x


def price_text(x):
    if not isinstance(x, (str, int, float)) or isinstance(x, bool) or len(str(x)) > 64:
        raise ValueError("invalid numeric field")
    d = Decimal(str(x))
    if not d.is_finite() or d <= 0 or not math.isfinite(float(d)) or float(d) <= 0:
        raise ValueError("invalid positive price/quantity")
    # Preserve all significant digits and treat equivalent wire spellings equally.
    return (
        format(d, "f").rstrip("0").rstrip(".")
        if d.as_tuple().exponent < 0
        else format(d, "f")
    )


def signature(e, *, rest=False):
    if (
        e.get("e") != "aggTrade"
        or e.get("st", 1) != 1
        or type(e["m"]) is not bool
        or integer(e["f"]) > integer(e["l"])
    ):
        raise ValueError("malformed USD-M aggregate execution")
    t = integer(e["T"])
    if not rest:
        integer(e["E"])
    return (
        integer(e["a"]),
        t,
        wire([t, price_text(e["p"]), price_text(e["q"]), e["m"], e["f"], e["l"]]),
    )


def unpack(text):
    pay = json.loads(text)
    return pay["data"] if "stream" in pay else pay


class Store:
    def __init__(self, path, assets=ASSETS):
        self.assets = tuple(assets)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.directory = path.parent
        self.space_check = 0.0
        self.db = sqlite3.connect(path, timeout=15)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(SCHEMA)
        if not self.db.execute("PRAGMA user_version").fetchone()[0]:
            self.db.execute("PRAGMA user_version=2")
        if self.db.execute("PRAGMA user_version").fetchone()[0] != 2:
            raise ValueError("unsupported workstation database version")

    def setting(self, k, default=None):
        row = self.db.execute("SELECT value FROM meta WHERE key=?", (k,)).fetchone()
        return default if row is None else json.loads(row[0])

    def put(self, k, v):
        self.db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (k, wire(v)))

    def capture(self, records):
        # Commit raw wire bytes and local UTC receipt *before* changing any cursor.
        if time.monotonic() >= self.space_check:
            if shutil.disk_usage(self.directory).free < 256 * 2**20:
                raise OSError("capture suspended: less than 256 MiB of free disk")
            self.space_check = time.monotonic() + 1
        with self.db:
            self.db.executemany(
                "INSERT INTO raw(feed,received,payload,sha) VALUES(?,?,?,?)",
                ((source, t, data, digest(data)) for source, t, data in records),
            )

    def incident(self, asset, message):
        self.db.execute(
            "INSERT INTO incident(ts,asset,message) VALUES(?,?,?)",
            (now(), asset, message),
        )

    def current(self, asset):
        return self.db.execute(
            "SELECT id,asset,first,last,status,reason,done,tail FROM stream WHERE asset=? AND active=1",
            (asset,),
        ).fetchone()

    def new(self, asset):
        sid = uuid4().hex
        self.db.execute(
            "INSERT INTO stream(id,asset,active,status,reason) VALUES(?,?,1,'new','')",
            (sid, asset),
        )
        return self.current(asset)

    def pause(self, asset, reason, fatal=False):
        r = self.current(asset)
        if (
            r
            and (r["last"] is not None or fatal)
            and r["status"] != "quarantined"
            and (r["status"] != "recovering" or fatal)
        ):
            self.db.execute(
                "UPDATE stream SET status=?,reason=? WHERE id=?",
                ("quarantined" if fatal else "recovering", reason, r["id"]),
            )
            self.incident(asset, reason)

    def restart_generation(self, asset):
        old = self.current(asset)
        if old:
            if old["status"] not in ("quarantined", "recovering"):
                raise ValueError("only a discontinuous generation can be sealed")
            self.db.execute("UPDATE stream SET active=0 WHERE id=?", (old["id"],))
        self.incident(
            asset, "operator started a fresh generation; old incomplete tail sealed"
        )
        self.new(asset)

    def append(self, sid, a, t, sig, raw, origin):
        row = (sid, a, t, sig, raw, origin)
        self.db.execute(
            "INSERT INTO tape VALUES(?,?,?,?,?,?,?)", (*row, digest(wire(row)))
        )
        self.db.execute(
            "UPDATE stream SET first=coalesce(first,?),last=? WHERE id=?", (a, a, sid)
        )

    def accept(self, asset, e, raw, origin):
        a, t, sig = signature(e, rest=origin == "archive")
        r = self.current(asset) or self.new(asset)
        sid, last = r["id"], r["last"]
        if r["status"] == "quarantined":
            return
        if last is not None and a <= last:
            old = self.db.execute(
                "SELECT signature FROM tape WHERE stream=? AND a=?", (sid, a)
            ).fetchone()
            if old is None:
                self.pause(asset, "out-of-order execution before verified anchor", True)
            elif old[0] != sig:
                self.pause(asset, "conflicting duplicate aggregate trade", True)
            return
        if last is not None and a != last + 1:
            self.pause(asset, "missing aggregate trade IDs")
        if r["status"] == "recovering" or (last is not None and a != last + 1):
            dup = self.db.execute(
                "SELECT signature FROM pending WHERE stream=? AND a=?", (sid, a)
            ).fetchone()
            if dup and dup[0] != sig:
                self.pause(asset, "conflicting buffered execution", True)
            else:
                self.db.execute(
                    "INSERT OR IGNORE INTO pending VALUES(?,?,?,?)", (sid, a, sig, raw)
                )
            return
        if last is not None:
            prev = self.db.execute(
                "SELECT t FROM tape WHERE stream=? AND a=?", (sid, last)
            ).fetchone()[0]
            if t < prev:
                self.pause(asset, "regressing transaction time", True)
                return
        self.append(sid, a, t, sig, raw, origin)
        if r["status"] == "new":
            self.db.execute("UPDATE stream SET status='verified' WHERE id=?", (sid,))

    def repair(self, asset, events, raw):
        """Require exact overlap at both ends. A REST page series can span multiple raw records."""
        r = self.current(asset)
        if not r or r["status"] != "recovering" or not events:
            return
        sid = r["id"]
        rows = [signature(e, rest=True) for e in events]
        lo, hi = rows[0][0], rows[-1][0]
        anchor = self.db.execute(
            "SELECT signature FROM tape WHERE stream=? AND a=?", (sid, lo)
        ).fetchone()
        if lo != r["last"] or not anchor:
            return
        if rows[0][2] != anchor[0]:
            self.pause(
                asset, "REST left overlap conflicts with recorded execution", True
            )
            return
        pending = dict(
            self.db.execute(
                "SELECT a,signature FROM pending WHERE stream=? AND a<=?", (sid, hi)
            )
        )
        if hi not in pending or hi <= lo:
            return
        for i, (a, t, s) in enumerate(rows):
            if (
                a != lo + i
                or (i and t < rows[i - 1][1])
                or (a in pending and s != pending[a])
            ):
                self.pause(
                    asset, "REST bridge has a gap, conflict or time regression", True
                )
                return
        for a, t, s in rows[1:]:
            self.append(sid, a, t, s, raw, "catch-up")
        self.db.execute("DELETE FROM pending WHERE stream=? AND a<=?", (sid, hi))
        # Live arrivals beyond the verified overlap may already be buffered.
        while True:
            buffered = self.db.execute(
                "SELECT * FROM pending WHERE stream=? ORDER BY a LIMIT 512", (sid,)
            ).fetchall()
            if not buffered:
                break
            for row in buffered:
                if row["a"] != hi + 1:
                    return
                nt = json.loads(row["signature"])[0]
                if nt < t:
                    self.pause(asset, "buffered time inversion", True)
                    return
                hi, t = row["a"], nt
                self.append(sid, hi, t, row["signature"], row["raw_id"], "catch-up")
                self.db.execute("DELETE FROM pending WHERE stream=? AND a=?", (sid, hi))
        self.db.execute(
            "UPDATE stream SET status='verified', reason='' WHERE id=?", (sid,)
        )
        self.incident(asset, "aggregate continuity restored by two-sided REST overlap")

    def drain(self, limit=2048):
        cursor = self.setting("raw_cursor", 0)
        rows = self.db.execute(
            "SELECT * FROM raw WHERE id>? ORDER BY id LIMIT ?", (cursor, limit)
        ).fetchall()
        with self.db:
            for row in rows:
                if digest(row["payload"]) != row["sha"]:
                    raise ValueError("raw capture checksum mismatch")
                feed = row["feed"]
                if feed in ("public", "snapshot", "rest_page"):
                    continue
                try:
                    e = unpack(row["payload"])
                    kind = e["e"]
                    if feed == "market":
                        envelope = json.loads(row["payload"])
                        suffix = {
                            "aggTrade": "@aggTrade",
                            "markPriceUpdate": "@markPrice@1s",
                        }[kind]
                        if (
                            e["s"] not in self.assets
                            or envelope.get("stream") != e["s"].lower() + suffix
                        ):
                            raise ValueError("unexpected public stream identity")
                    elif (
                        kind
                        not in {
                            "archive": ("aggTrade",),
                            "demo": ("aggTrade",),
                            "recovery": ("repair",),
                            "control": (
                                "incident",
                                "interruption",
                                "invalid_trade",
                                "new_generation",
                            ),
                        }[feed]
                    ):
                        raise ValueError("unexpected capture record type")
                except (KeyError, ValueError, TypeError) as exc:
                    if feed != "market":
                        raise ValueError("invalid local capture record") from exc
                    for a in self.assets:
                        self.pause(a, "unidentified or malformed public frame")
                    self.incident("market", "unidentified or malformed public frame")
                    continue
                if kind in (
                    "aggTrade",
                    "repair",
                    "interruption",
                    "invalid_trade",
                    "new_generation",
                ):
                    asset = e["s"]
                    if asset not in self.assets:
                        raise ValueError("unexpected contract in tape")
                    if kind == "interruption":
                        self.pause(asset, e["reason"])
                    elif kind == "new_generation":
                        self.restart_generation(asset)
                    elif kind == "invalid_trade":
                        self.pause(asset, e["reason"], True)
                    elif kind == "repair":
                        self.repair(asset, e["trades"], row["id"])
                    else:
                        try:
                            self.accept(
                                asset,
                                e,
                                row["id"],
                                {"demo": "replay", "archive": "archive"}.get(
                                    row["feed"], "live"
                                ),
                            )
                        except (
                            ValueError,
                            KeyError,
                            ArithmeticError,
                            TypeError,
                        ) as exc:
                            self.current(asset) or self.new(asset)
                            self.pause(
                                asset, "invalid aggregate trade: " + str(exc), True
                            )
                if kind == "incident":
                    self.incident(e["s"], e["reason"])
            if rows:
                self.put("raw_cursor", rows[-1]["id"])
        return len(rows)
