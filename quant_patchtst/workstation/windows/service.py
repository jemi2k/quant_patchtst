"""Windows chart read models. The inference and DIB kernels stay in their existing processes."""

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import time

import aiohttp
import numpy as np

from .. import archive
from ..backend import Service, serve
from ..feeds import Binance
from ..processing import Processor, selection
from ..store import digest, now, wire
from ..worker import Worker
from .recording import Recording
from .history import warm_history
from quant_patchtst.training.common import ref

INTERVALS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600}
PAGE = 300


def instruments(info):
    result = sorted(
        {
            s["symbol"]
            for s in info["symbols"]
            if s.get("contractType") == "PERPETUAL"
            and s.get("quoteAsset") == "USDT"
            and s.get("status") == "TRADING"
            and isinstance(s.get("symbol"), str)
        }
    )
    if not result:
        raise ValueError("No trading USDT perpetuals in Binance exchange information")
    return result


def public_candles(rows, seconds):
    result = []
    for item in rows:
        stamp = int(item[0])
        o, h, l, c = map(float, item[1:5])
        if (
            stamp % (seconds * 1000)
            or int(item[6]) != stamp + seconds * 1000 - 1
            or not all(math.isfinite(x) and x > 0 for x in (o, h, l, c))
            or not l <= min(o, c) <= max(o, c) <= h
            or (result and stamp <= result[-1]["utc"])
        ):
            raise ValueError("Invalid public kline order, interval or prices")
        result.append(
            dict(time=stamp // 1000, utc=stamp, open=o, high=h, low=l, close=c)
        )
    return result


class ChartService(Service):
    requires_model_on_start = False

    def __init__(self, root, mode, symbol=None):
        self.asset = symbol or archive.example()["asset"]
        super().__init__(Path(root) / digest(self.asset)[:24], mode, [self.asset])
        self.selected = None
        self.enabled = False
        self.recording = None
        self.playing = False
        self.history_status = self.history_notice = ""
        self.level_cache = (None, None)
        self.arm_live = False
        self.roster = []
        self.s.db.execute("""CREATE INDEX IF NOT EXISTS chart_decision_time ON signal
          (stream,cfg,model,json_extract(body,'$.decision_time'))""")
        self.http = None
        self.candle_cache = {}
        self.request_after = 0.0

    def disable(self):
        with self.proc.store.db:
            self.proc.store.put("model", None)
            self.proc.store.db.execute("DELETE FROM job")

    async def initialize(self):
        def setup():
            import torch

            torch.set_num_threads(min(os.cpu_count() or 1, 4))
            self.proc = Processor(self.path, Worker())
            self.disable()
            if self.mode == "archive":
                self.recording = Recording(self.proc.worker)

        await self.background(setup)
        if self.mode == "archive":
            r = self.recording
            self.roster = [r.asset]
            db = self.s.db
            with db:
                db.execute("UPDATE stream SET active=0 WHERE id<>?", (r.sid,))
                db.execute(
                    """INSERT INTO stream(id,asset,active,first,last,status)
                              VALUES(?,?,1,?,?,'verified') ON CONFLICT(id) DO UPDATE SET active=1""",
                    (r.sid, r.asset, r.first, r.first + len(r.times) - 1),
                )
                for cfg, bars in r.bars.items():
                    for b in bars:
                        body = wire(b)
                        db.execute(
                            "INSERT OR IGNORE INTO bar VALUES(?,?,?,?,?)",
                            (r.sid, cfg, b["idx"], body, digest(body)),
                        )
                saved = db.execute(
                    "SELECT cfg,idx,body,sha FROM bar WHERE stream=?", (r.sid,)
                )
                for cfg, idx, body, sha in saved:
                    if body != wire(r.bars[cfg][idx]) or digest(body) != sha:
                        raise ValueError(
                            "Stored replay bar disagrees with verified recording"
                        )
            self.compute = asyncio.create_task(self.replay())
        else:
            self.http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12))
            while self.s.drain():
                pass
            self.interrupt("Awaiting verified trade overlap after restart")
            self.compute = asyncio.create_task(self.processing())

    async def processing(self):
        try:
            generation = None
            while self.running:
                row = self.s.current(self.asset)
                if not row or row["first"] is None:
                    await asyncio.sleep(0.08)
                    continue
                if row["id"] != generation:
                    generation = row["id"]
                    self.history_notice = ""
                    with self.s.db:
                        self.s.put("model", None)
                    self.arm_live = self.enabled
                    await warm_history(self)
                    continue
                n = await self.background(self.proc.advance)
                if self.arm_live and self.enabled and self.selected:
                    cfg = self.selected["cfg"]
                    state = self.state(cfg)
                    if state["ready"]:
                        # Arm synchronously with capture, at the newest completed bar.
                        # There are no new worker advances between selecting and queuing.
                        with self.s.db:
                            self.s.put("model", self.selected)
                        self.job(self.s.current(self.asset), state["bars"] - 1, "live")
                        self.arm_live = False
                scored = await self.background(self.proc.predict)
                await asyncio.sleep(0 if n or scored else 0.08)
        except Exception as exc:
            self.error = f"Processing suspended: {exc}"
            with self.s.db:
                self.s.incident("worker", self.error)

    def levels(self, score):
        sid, cfg, idx = score["generation"], score["cfg"], score["idx"]
        cache_key = (sid, cfg, idx, score["window_sha256"])
        if self.level_cache[0] == cache_key:
            return self.level_cache[1]
        next_id = score["last_agg_id"] + 1
        if self.recording:
            pos = next_id - self.recording.first
            if not 0 <= pos <= self.recording.cursor:
                return None
            entry, stamp = (
                float(self.recording.prices[pos]),
                int(self.recording.times[pos]),
            )
        else:
            r = self.s.db.execute(
                "SELECT * FROM tape WHERE stream=? AND a=?", (sid, next_id)
            ).fetchone()
            if r is None:
                return None
            if digest(wire(tuple(r)[:-1])) != r["sha"]:
                raise ValueError("Damaged entry execution")
            stamp, price, *_ = json.loads(r["signature"])
            entry = float(price)
        if stamp < score["decision_time"]:
            raise ValueError("Entry execution precedes decision")
        rows = self.s.db.execute(
            "SELECT idx,body,sha FROM bar WHERE stream=? AND cfg=? "
            "AND idx BETWEEN ? AND ? ORDER BY idx",
            (sid, cfg, idx - 95, idx),
        ).fetchall()
        if (
            len(rows) != 96
            or digest(wire([r["sha"] for r in rows])) != score["window_sha256"]
        ):
            raise ValueError("Decision window identity mismatch")
        logs = []
        for i, r in enumerate(rows, idx - 95):
            if r["idx"] != i or digest(r["body"]) != r["sha"]:
                raise ValueError("Damaged decision window")
            logs.append(math.log(json.loads(r["body"])["close"]))
        labels = ref("data_engine.labels")
        conf = labels.APPROVED_CONFIG
        # Match iter_labels and _advance, without consuming future outcomes.
        returns = np.diff(logs[-(conf.volatility_window + 1) :])
        weights = np.exp2(
            -np.arange(conf.volatility_window - 1, -1, -1) / conf.volatility_halflife
        )
        weights /= weights.sum()
        sigma = float(np.sqrt(np.dot(weights, returns * returns)))
        try:
            st, ls, ss, lt = (entry * math.exp(k * sigma) for k in (-2, -1, 1, 2))
        except OverflowError:
            return None
        if not (0 < st < ls < entry < ss < lt and math.isfinite(lt)):
            return None
        result = {"long": {"tp": lt, "sl": ls}, "short": {"tp": st, "sl": ss}}
        self.level_cache = (cache_key, result)
        return result

    async def discover(self):
        if self.mode == "archive":
            return self.roster
        self.roster = instruments(await self.public("exchangeInfo", {}))
        return self.roster

    async def public(self, endpoint, params):
        if time.monotonic() < self.request_after:
            raise ValueError(
                "Binance public data rate limited; waiting for Retry-After"
            )
        async with self.http.get(
            Binance.REST + "/fapi/v1/" + endpoint, params=params, allow_redirects=False
        ) as resp:
            if resp.status in (418, 429):
                self.request_after = time.monotonic() + max(
                    1, int(resp.headers.get("Retry-After", "60"))
                )
            resp.raise_for_status()
            return await resp.json()

    def latest_index(self, cfg, row):
        if not row:
            return -1
        if self.recording:
            bars = self.recording.bars[cfg]
            return sum(b["last_ordinal"] <= self.recording.cursor for b in bars) - 1
        v = self.s.db.execute(
            "SELECT max(idx) FROM bar WHERE stream=? AND cfg=?", (row["id"], cfg)
        ).fetchone()[0]
        return -1 if v is None else v

    def job(self, row, idx, origin):
        if idx < 95 or not row or row["status"] != "verified" or not self.selected:
            return
        spec = self.selected
        key = (
            row["id"],
            spec["cfg"],
            idx,
            digest(wire([spec["sha256"], spec["weight"]])),
        )
        with self.s.db:
            self.s.db.execute(
                """INSERT OR IGNORE INTO job SELECT ?,?,?,?,?,?
                WHERE NOT EXISTS(SELECT 1 FROM signal WHERE stream=? AND cfg=? AND idx=? AND model=?)""",
                (*key, wire(spec), origin, *key),
            )

    async def replay(self):
        try:
            r = self.recording
            while self.running:
                if self.playing and r.cursor < len(r.times) - 1:
                    prev = r.cursor
                    r.cursor = min(prev + 512, len(r.times) - 1)
                    if self.enabled:
                        row = self.s.current(self.asset)
                        for b in r.bars[self.selected["cfg"]]:
                            if prev < b["last_ordinal"] <= r.cursor:
                                self.job(row, b["idx"], "archive")
                if self.enabled:
                    await self.background(self.proc.predict)
                await asyncio.sleep(0.24)
        except Exception as exc:
            self.error = "Replay suspended: " + str(exc)

    async def candles(self, interval, before, after):
        seconds = INTERVALS[interval]
        if self.recording:
            return self.recording.candles(seconds, before, after, PAGE)
        if self.asset not in self.roster:
            return []
        params = dict(symbol=self.asset, interval=interval, limit=PAGE)
        if before is not None:
            params["endTime"] = before * 1000 - 1
        if after is not None:
            params["startTime"] = after * 1000
        key = (interval, before, after)
        cached = self.candle_cache.get(key)
        if cached and time.monotonic() - cached[0] < 2:
            return cached[1]
        bars = public_candles(await self.public("klines", params), seconds)
        if len(self.candle_cache) > 32:
            self.candle_cache.clear()
        self.candle_cache[key] = (time.monotonic(), bars)
        return bars

    def state(self, cfg):
        row = self.s.current(self.asset)
        idx = self.latest_index(cfg, row)
        verified = bool(row and row["status"] == "verified" and not self.error)
        socket = self.feed.health.get("market") == "connected"
        seen = self.feed.last_trade.get(self.asset)
        fresh = bool(socket and seen and all(0 <= now() - t < 10000 for t in seen[:2]))
        replay = self.recording is not None
        caught_up = replay or bool(
            row
            and row["last"] is not None
            and row["last"] - row["first"] + 1 == row["done"]
            and self.proc
            and self.proc.offset.get(row["id"]) == row["done"]
        )
        ready = verified and idx >= 95 and (replay or fresh) and caught_up
        error = self.error or self.feed.error
        reason = row["reason"] if row and row["status"] != "verified" else None
        return dict(
            mode=self.mode,
            symbol=self.asset,
            generation=row["id"] if row else None,
            connected=socket,
            fresh=fresh,
            verified=verified,
            sequence=row["status"] if row else "waiting",
            caught_up=caught_up,
            ready=ready,
            bars=idx + 1,
            enabled=self.enabled,
            history=self.history_status,
            history_notice=self.history_notice,
            error=error or reason,
            finished=replay and self.recording.cursor == len(self.recording.times) - 1,
        )

    def marker_page(self, token):
        sid, cfg, key, axis, low, high, cursor, idx_limit = token
        field = "idx" if axis == "dib" else "json_extract(body,'$.decision_time')"
        rows = self.s.db.execute(
            f"""SELECT rowid,body FROM signal WHERE stream=? AND cfg=? AND model=?
                AND {field} BETWEEN ? AND ? AND idx<=? AND rowid>? ORDER BY rowid LIMIT ?""",
            (sid, cfg, key, low, high, idx_limit, cursor, PAGE + 1),
        ).fetchall()
        values = [dict(record=i, **json.loads(body)) for i, body in rows[:PAGE]]
        return dict(
            signals=values,
            more_signals=(
                [sid, cfg, key, axis, low, high, rows[PAGE - 1][0], idx_limit]
                if len(rows) > PAGE
                else None
            ),
        )

    async def command(self, m):
        op = m["op"]
        if op == "discover":
            return await self.discover()
        if op == "connect":
            if self.mode != "live" or self.asset not in self.roster:
                raise ValueError("Instrument must appear in current Binance metadata")
            await self.start()
            return {}
        if op == "marker_page":
            token = m["token"]
            row = self.s.current(self.asset)
            if (
                not row
                or row["status"] != "verified"
                or row["id"] != token[0]
                or not self.selected
            ):
                return dict(signals=[], more_signals=None)
            return self.marker_page(token)
        if op == "configs":
            return self.proc.worker.info["configs"]
        if op == "select":
            self.arm_live = False
            self.enabled = False
            await self.background(self.disable)
            self.selected = None
            spec = await self.background(
                selection, m["path"], m["cfg"], m["condition"], m["device"]
            )
            await self.background(self.proc.model, spec)
            self.selected = spec
            return spec
        if op in ("enable", "disable"):
            self.enabled = False
            await self.background(self.disable)
            if op == "enable":
                if not self.selected or self.error:
                    raise ValueError(self.error or "Select a model")
                cfg = self.selected["cfg"]
                if self.mode == "live":
                    if self.asset not in self.roster:
                        raise ValueError("Awaiting verified instrument metadata")
                    self.arm_live = True
                self.enabled = True
                self.playing = True
                row = self.s.current(self.asset)
                if self.state(cfg)["ready"]:
                    self.job(
                        row,
                        self.latest_index(cfg, row),
                        "archive" if self.recording else "live",
                    )
            return {}
        if op in ("frame", "second_frame"):
            cfg, mode = m["cfg"], m["axis"]
            if cfg not in self.proc.worker.info["configs"] or mode not in (
                "dib",
                "time",
            ):
                raise ValueError("Unknown chart configuration")
            before, after = m.get("before"), m.get("after")
            if before is not None and after is not None:
                raise ValueError("Ambiguous chart cursor")
            state = self.state(cfg)
            sid, last = state["generation"], state["bars"] - 1
            bars = []
            chart_error = None
            if mode == "dib":
                lower = after if after is not None else 0
                upper = min(last, before - 1) if before is not None else last
                ordering = "ASC" if after is not None else "DESC"
                rows = self.s.db.execute(
                    f"""SELECT idx,body,sha FROM bar WHERE stream=? AND cfg=?
                      AND idx BETWEEN ? AND ? ORDER BY idx {ordering} LIMIT ?""",
                    (sid, cfg, lower, upper, PAGE),
                )
                for idx, body, sha in rows:
                    if digest(body) != sha:
                        raise ValueError("Damaged chart bar")
                    b = json.loads(body)
                    bars.append(
                        dict(
                            time=idx,
                            utc=b["close_time"],
                            **{k: b[k] for k in ("open", "high", "low", "close")},
                        )
                    )
                bars.sort(key=lambda x: x["time"])
            else:
                try:
                    bars = await self.candles(m["interval"], before, after)
                except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
                    chart_error = str(exc) or "Public candle request timed out"
            if mode == "time":
                # The network request can yield while a gap or generation change is recorded.
                state = self.state(cfg)
                sid, last = state["generation"], state["bars"] - 1
            # Viewport history and delayed inference completions are separate keyset queries.
            signals = {}
            cursor = m.get("signal_cursor")
            latest = more = None
            if self.selected and self.selected["cfg"] == cfg and state["verified"]:
                key = digest(wire([self.selected["sha256"], self.selected["weight"]]))
                identity = (sid, cfg, key)
                if cursor is None:
                    cursor = self.s.db.execute(
                        "SELECT coalesce(max(rowid),0) FROM signal"
                    ).fetchone()[0]
                if bars:
                    lo, hi = bars[0]["time"], bars[-1]["time"]
                    if mode == "time":
                        lo, hi = lo * 1000, (hi + INTERVALS[m["interval"]]) * 1000 - 1
                    segment = self.marker_page([*identity, mode, lo, hi, 0, last])
                    signals = {s["record"]: s for s in segment["signals"]}
                    more = segment["more_signals"]
                for i, body in self.s.db.execute(
                    """SELECT rowid,body FROM signal WHERE stream=? AND cfg=?
                        AND model=? AND rowid>? AND idx<=? ORDER BY rowid LIMIT ?""",
                    (*identity, cursor, last, PAGE),
                ):
                    signals[i] = dict(record=i, **json.loads(body))
                    cursor = i
                row = self.s.db.execute(
                    """SELECT body FROM signal WHERE stream=? AND cfg=?
                        AND model=? AND idx<=? ORDER BY idx DESC LIMIT 1""",
                    (*identity, last),
                ).fetchone()
                latest = json.loads(row[0]) if row else None
            return dict(
                state=state,
                bars=bars,
                signals=list(signals.values()),
                chart_error=chart_error,
                signal_cursor=cursor,
                last_score=latest,
                levels=self.levels(latest)
                if latest and state["ready"] and op == "frame"
                else None,
                more_signals=more,
            )
        if op == "new_generation":
            row = self.s.current(self.asset)
            if self.mode != "live" or not row or m.get("generation") != row["id"]:
                raise ValueError("Stream generation changed")
            if row["status"] not in ("recovering", "quarantined"):
                raise ValueError("Current stream is healthy")
            return await super().command(dict(op=op, asset=self.asset))
        if op in ("models", "shutdown"):
            return await super().command(m)
        raise ValueError("Unknown chart command")

    async def close(self):
        try:
            await super().close()
        finally:
            if self.http:
                await self.http.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--state", required=True)
    p.add_argument("--mode", choices=["archive", "live"], required=True)
    p.add_argument("--asset")
    a = p.parse_args()
    asyncio.run(
        serve(a.state, a.mode, lambda root, mode: ChartService(root, mode, a.asset))
    )
