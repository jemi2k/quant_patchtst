"""Qt-independent read-only market workstation service on inherited stdio."""

import argparse
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gzip
from itertools import islice
import json
import os
from pathlib import Path
import sys

from . import archive
from .feeds import Binance
from .processing import Processor, selection
from .protocol import LIMIT, decode, frame
from .store import ASSETS, Store, digest, now, wire
from .worker import Worker


def read_report(directory):
    from quant_patchtst.training.common import digest as file_digest

    root = Path(directory).resolve(strict=True)
    files = [
        "summary.json",
        "equity.jsonl",
        "round_trips.jsonl",
        "fills.jsonl",
        "signals.jsonl",
        "orders.jsonl",
        "data_issues.jsonl",
        "funding.jsonl",
    ]
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest["simulator_version"] != "historical-linear-v1" or set(
        manifest["outputs"]
    ) != set(files):
        raise ValueError("unsupported Phase 7 manifest")
    for name in files:
        p = (root / name).resolve(strict=True)
        if p.parent != root or file_digest(p) != manifest["outputs"][name]:
            raise ValueError("changed Phase 7 report: " + name)
    s = json.loads((root / "summary.json").read_bytes())
    curve = []
    count = s["journals"]["equity"]
    with (root / "equity.jsonl").open() as f:
        for i, text in enumerate(f):
            if i % max(1, (count + 511) // 512) == 0 or i == count - 1:
                r = json.loads(text)
                curve.append([r["ts"], float(r["equity"])])
    with (root / "fills.jsonl").open() as f:
        fills = [json.loads(x) for x in deque(f, maxlen=100)]
    return dict(summary=s, curve=curve, fills=fills)


def writer_lock(path):
    """Hold the advisory writer lock until the file handle or process closes."""
    lock = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        lock.close()
        raise
    return lock


class Service:
    requires_model_on_start = True

    def __init__(self, root, mode, assets=ASSETS):
        self.assets = tuple(assets)
        self.mode = mode
        self.root = Path(root).resolve() / mode
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lock = writer_lock(self.root / "writer.lock")
        self.path = self.root / "workstation.sqlite3"
        self.s = Store(self.path, self.assets)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="dib-inference")
        self.proc = None
        self.loop = asyncio.get_running_loop()
        self.feed = Binance(self.s, self.assets)
        self.source = None
        self.compute = None
        self.error = None
        self.running = True
        self.demo_status = "idle"
        self.working = False

    async def background(self, func, *args):
        return await self.loop.run_in_executor(self.pool, func, *args)

    async def initialize(self):
        while self.s.drain():
            pass
        if self.mode == "live":
            self.interrupt("backend restarted; trade overlap required")

        def start():
            import torch

            torch.set_num_threads(min(4, os.cpu_count() or 1))
            return Processor(self.path, Worker())

        self.proc = await self.background(start)
        self.compute = asyncio.create_task(self.processing())

    def interrupt(self, reason):
        self.s.capture(
            [
                ("control", now(), wire(dict(e="interruption", s=a, reason=reason)))
                for a in self.assets
            ]
        )
        while self.s.drain():
            pass

    async def processing(self):
        try:
            while self.running:
                self.working = True
                n = await self.background(self.proc.advance)
                scored = await self.background(self.proc.predict)
                self.working = False
                await asyncio.sleep(0 if n or scored else 0.08)
        except Exception as exc:
            self.error = f"Processing suspended: {exc}"
            with self.s.db:
                self.s.incident("worker", self.error)
        finally:
            self.working = False

    async def demo(self):
        path = Path(__file__).with_name("resources") / "demo.jsonl.gz"
        identity = digest(path.read_bytes())
        if self.s.setting("demo_digest", identity) != identity:
            raise ValueError("demo recording changed")
        with self.s.db:
            self.s.put("demo_digest", identity)
        pos = self.s.db.execute(
            "SELECT count(*) FROM raw WHERE feed='demo'"
        ).fetchone()[0]
        with gzip.open(path, "rt") as f:
            for _ in islice(f, pos):
                pass
            self.demo_status = "playing"
            while True:
                block = list(islice(f, 512))
                if not block:
                    break
                self.s.capture([("demo", now(), text.strip()) for text in block])
                self.s.drain()
                await asyncio.sleep(0.01)
        self.demo_status = "recording complete"

    async def archive_replay(self):
        identity = archive.example()["recording_sha256"]
        if self.s.setting("recording", identity) != identity:
            raise ValueError("archive identity changed")
        with self.s.db:
            self.s.put("recording", identity)
        cursor = self.s.db.execute(
            "SELECT count(*) FROM raw WHERE feed='archive'"
        ).fetchone()[0]
        self.demo_status = "playing"
        for block in archive.events(cursor):
            self.s.capture([("archive", now(), text) for text in block])
            self.s.drain()
            await asyncio.sleep(0.001)
        self.demo_status = "recording complete"

    async def start(self):
        if self.error:
            raise ValueError(self.error)
        if self.source and not self.source.done():
            return
        if self.requires_model_on_start and not self.s.setting("model"):
            raise ValueError("Select a model first")

        async def reader():
            try:
                await {
                    "demo": self.demo,
                    "archive": self.archive_replay,
                    "live": self.feed.run,
                }[self.mode]()
            except Exception as exc:
                self.feed.error = str(exc)
                with self.s.db:
                    self.s.incident("feed", str(exc))
            finally:
                if self.mode == "live":
                    self.interrupt("live connection stopped")

        self.feed.error = None
        self.source = asyncio.create_task(reader())

    async def stop(self):
        if self.source:
            self.source.cancel()
            await asyncio.gather(self.source, return_exceptions=True)
            self.source = None
        if self.mode != "live" and self.demo_status == "playing":
            self.demo_status = "paused"

    def view(self, asset, cfg, before=None):
        model = self.s.setting("model")
        db = self.s.db
        markets = []
        current = None
        for a in self.assets:
            r = self.s.current(a)
            market = dict(
                asset=a,
                trade_sequence=r["status"] if r else "waiting",
                eligible=False,
                feed_fresh=False,
                book_state=self.feed.health.get(a, "waiting"),
            )
            if r and r["last"] is not None:
                last = db.execute(
                    "SELECT t.signature,r.received FROM tape t JOIN raw r ON r.id=t.raw_id WHERE t.stream=? AND t.a=?",
                    (r["id"], r["last"]),
                ).fetchone()
                t, p, *_ = json.loads(last[0])
                market.update(
                    price=p, transaction=t, received=last[1], last_id=r["last"]
                )
                seen = self.feed.last_trade.get(a)
                fresh = bool(
                    seen
                    and self.feed.health.get("market") == "connected"
                    and 0 <= now() - min(seen) < 10000
                    and abs(now() - seen[1]) < 10000
                )
                tail = json.loads(r["tail"]).get(cfg, {})
                market.update(
                    feed_fresh=fresh,
                    exchange_event=seen[2] if seen else None,
                    backlog=r["last"] - r["first"] + 1 - r["done"],
                    trades=r["done"],
                    bars=tail.get("completed", 0),
                    generation=r["id"],
                    reason=r["reason"],
                )
                market["eligible"] = bool(
                    tail.get("completed", 0) >= 96
                    and r["status"] == "verified"
                    and market["backlog"] == 0
                    and self.proc.offset.get(r["id"]) == r["done"]
                    and (fresh or self.mode != "live")
                    and not self.error
                    and model
                    and model["cfg"] == cfg
                )
                if a == asset:
                    current = dict(
                        **tail,
                        generation=r["id"],
                        sequence=r["status"],
                        reason=r["reason"],
                    )
            book = self.feed.books.get(a)
            if book:
                top = book.top()
                market.update(top)
                if book.bridged and not top:
                    market["book_state"] = "stale"
            m = self.feed.marks.get(a)
            if m and now() - m["received"] < 5000 and abs(now() - m["event"]) < 5000:
                market.update({k: val for k, val in m.items() if k != "received"})
            markets.append(market)
        bars = []
        signals = []
        r = self.s.current(asset)
        if r:
            for b in db.execute(
                "SELECT body FROM bar WHERE stream=? AND cfg=? ORDER BY idx DESC LIMIT 120",
                (r["id"], cfg),
            ):
                bars.append(json.loads(b[0]))
        # Pagination cursor is a durable insertion ordinal. Histories span generations.
        for b in db.execute(
            """SELECT x.rowid,x.body,s.status FROM signal x JOIN stream s ON x.stream=s.id
                               WHERE s.asset=? AND x.cfg=? AND x.rowid<? ORDER BY x.rowid DESC LIMIT 100""",
            (asset, cfg, before or 2**63 - 1),
        ):
            item = json.loads(b[1])
            item.update(record=b[0], stream_status=b[2])
            if b[2] == "quarantined":
                item["quality"] = "quarantined"
            signals.append(item)
        alerts = [
            dict(r)
            for r in db.execute(
                "SELECT ts,asset,message FROM incident ORDER BY id DESC LIMIT 80"
            )
        ]
        return dict(
            mode=self.mode,
            clock=now(),
            model=model,
            markets=markets,
            current=current,
            bars=bars,
            signals=signals,
            alerts=alerts,
            feed=self.feed.health,
            last_event=self.feed.last_event,
            retries=self.feed.retries,
            error=self.error or self.feed.error,
            demo=self.demo_status,
            processing=self.working,
            path=str(self.root),
            warmup=self.proc.worker.info["warmup"],
            source_active=bool(self.source and not self.source.done()),
        )

    async def command(self, m):
        op = m["op"]
        if op == "view":
            return self.view(m["asset"], m["cfg"], m.get("before"))
        if op == "models":
            from quant_patchtst.inference import ModelCatalog

            def inspect():
                cat = ModelCatalog.open(m["path"], expected_sha256=m.get("sha256"))
                return [
                    cat.describe(dib_config=c, condition=h)
                    for c, h in cat.list_models()
                ]

            return await self.background(inspect)
        if op == "select":
            spec = await self.background(
                selection,
                m["path"],
                m["cfg"],
                m["condition"],
                m["device"],
                m.get("sha256"),
            )
            await self.background(self.proc.select, spec)
            return spec
        if op == "preview" and self.mode == "archive":
            return await self.background(
                archive.preview, self.proc, self.s.setting("model")
            )
        if op == "start":
            await self.start()
        elif op == "stop":
            await self.stop()
        elif op == "new_generation":
            if self.mode != "live" or m["asset"] not in self.assets:
                raise ValueError("invalid live instrument")
            self.s.capture(
                [("control", now(), wire(dict(e="new_generation", s=m["asset"])))]
            )
            self.s.drain()
        elif op == "report":
            return await asyncio.to_thread(read_report, m["path"])
        elif op == "shutdown":
            self.running = False
        else:
            raise ValueError("unknown command")
        return {}

    async def close(self):
        self.running = False
        await self.stop()
        if self.compute:
            await self.compute
        if self.proc:
            await self.background(self.proc.close)
        self.pool.shutdown(wait=True)
        self.s.db.close()
        self.lock.close()


async def serve(root, mode, factory=Service):
    def send(msg):
        sys.stdout.buffer.write(frame(msg))
        sys.stdout.buffer.flush()

    service = factory(root, mode)
    try:
        await service.initialize()
        send(dict(type="ready", mode=mode, model=service.s.setting("model")))
        # A QProcess on Windows supplies a synchronous anonymous stdin pipe.
        # Bound each read and leave the event loop available for capture.
        while service.running:
            line = await asyncio.to_thread(sys.stdin.buffer.readline, LIMIT + 1)
            if not line:
                break
            m = decode(line)
            try:
                send(dict(id=m["id"], result=await service.command(m)))
            except Exception as exc:
                send(dict(id=m["id"], error=str(exc)))
    finally:
        await service.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--state", required=True)
    p.add_argument("--mode", choices=("archive", "demo", "live"), required=True)
    a = p.parse_args()
    asyncio.run(serve(a.state, a.mode))
