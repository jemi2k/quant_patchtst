"""Public USD-M streams. REST and WebSocket only use market-data endpoints."""

import asyncio
from decimal import Decimal
import time

import aiohttp

from .store import ASSETS, integer, price_text, wire, now, unpack


class Depth:
    def __init__(self):
        self.u = None
        self.bridged = False
        self.sides = [{}, {}]
        self.clock = 0
        self.last_event = None
        self.transaction_time = None

    def levels(self, idx, levels):
        for raw_price, raw_qty in levels:
            p = Decimal(price_text(raw_price))
            q = Decimal(raw_qty)
            if not q.is_finite() or q < 0:
                raise ValueError("invalid depth quantity")
            if q:
                self.sides[idx][p] = q
            else:
                self.sides[idx].pop(p, None)

    def snapshot(self, s):
        self.__init__()
        self.u = integer(s["lastUpdateId"])
        for i, k in enumerate(("bids", "asks")):
            self.levels(i, s[k])

    def apply(self, e):
        first, end, prior = (integer(e[k]) for k in ("U", "u", "pu"))
        if self.u is None or end < first:
            raise ValueError("invalid depth chain")
        if (not self.bridged and end < self.u) or (
            end == self.u and self.bridged and self.last_event == e
        ):
            return
        if self.bridged:
            ok = prior == self.u and end > self.u
        else:
            ok = first <= self.u <= end
        integer(e["E"])
        t = integer(e["T"])
        if not ok or self.transaction_time is not None and t < self.transaction_time:
            raise ValueError("depth chain lost; new snapshot required")
        for i, k in enumerate(("b", "a")):
            self.levels(i, e[k])
        if not all(self.sides) or max(self.sides[0]) >= min(self.sides[1]):
            raise ValueError("crossed or empty book")
        self.bridged = True
        self.u = end
        self.transaction_time = t
        self.last_event = e
        self.clock = time.monotonic()

    def top(self):
        if (
            self.bridged
            and time.monotonic() - self.clock < 5
            and abs(now() - self.transaction_time) < 5000
        ):
            bid, ask = max(self.sides[0]), min(self.sides[1])
            return dict(
                bid=str(bid),
                ask=str(ask),
                bid_qty=str(self.sides[0][bid]),
                ask_qty=str(self.sides[1][ask]),
                update=self.u,
            )
        return {}


class RetryAfter(Exception):
    def __init__(self, seconds, status):
        self.seconds = seconds
        super().__init__(f"public REST {status}; retry after {seconds}s")


class Binance:
    REST = "https://fapi.binance.com"
    WSS = "wss://fstream.binance.com"

    def __init__(self, store, assets=ASSETS):
        self.store = store
        self.assets = tuple(assets)
        self.health = {}
        self.books = {}
        self.marks = {}
        self.retries = {}
        self.last_trade = {}
        self.last_event = {}
        self.error = None
        self.retry_until = 0

    def capture(self, feed, data, received=None):
        text = data if isinstance(data, str) else wire(data)
        self.store.capture([(feed, received if received is not None else now(), text)])
        self.store.drain()

    def event(self, kind, asset, reason):
        self.capture("control", dict(e=kind, s=asset, reason=reason))

    async def rest(self, path, **params):
        if self.retry_until > time.monotonic():
            raise RetryAfter(int(self.retry_until - time.monotonic()) + 1, 429)
        async with self.http.get(
            self.REST + "/fapi/v1/" + path, params=params, allow_redirects=False
        ) as resp:
            if resp.status in (418, 429):
                delay = int(resp.headers.get("Retry-After", "60"))
                self.retry_until = time.monotonic() + max(1, delay)
                raise RetryAfter(max(1, delay), resp.status)
            resp.raise_for_status()
            return await resp.json()

    async def retry(self, key, run):
        delay = 1
        while True:
            since = time.monotonic()
            try:
                await run()
                raise ConnectionError("connection ended")
            except (
                asyncio.TimeoutError,
                aiohttp.ClientError,
                TimeoutError,
                ConnectionError,
                ValueError,
                KeyError,
                ArithmeticError,
                RetryAfter,
            ) as exc:
                self.retries[key] = self.retries.get(key, 0) + 1
                self.health[key] = str(exc)
                self.event("incident", key, str(exc))
                if key == "market":
                    for a in self.assets:
                        self.event("interruption", a, "market stream disconnected")
                    self.marks.clear()
                    self.last_trade.clear()
                self.books.pop(key, None)
                if time.monotonic() - since > 60:
                    delay = 1
                await asyncio.sleep(max(delay, getattr(exc, "seconds", 0)))
                delay = min(delay * 2, 60)

    async def receive(self, ws):
        msg = await asyncio.wait_for(ws.receive(), 30)
        if msg.type != aiohttp.WSMsgType.TEXT:
            raise ConnectionError("WebSocket closed or binary frame")
        return msg.data

    async def market(self):
        names = [
            a.lower() + s for a in self.assets for s in ("@aggTrade", "@markPrice@1s")
        ]
        url = self.WSS + "/market/stream?streams=" + "/".join(names)
        async with self.http.ws_connect(url, heartbeat=20, max_msg_size=1 << 20) as ws:
            self.health["market"] = "connected"
            since = time.monotonic()
            while time.monotonic() - since < 23 * 3600:
                text = await self.receive(ws)
                received = now()
                self.capture("market", text, received)
                e = unpack(text)
                a = e["s"]
                if a not in self.assets or e.get("st", 1) != 1:
                    raise ValueError("unexpected market instrument/type")
                self.last_event["market"] = received
                if e["e"] == "aggTrade":
                    self.last_trade[a] = (received, integer(e["T"]), integer(e["E"]))
                elif e["e"] == "markPriceUpdate":
                    ts = integer(e["E"])
                    if a in self.marks and ts < self.marks[a]["event"]:
                        raise ValueError("regressing mark event")
                    rate = Decimal(e["r"])
                    if not rate.is_finite():
                        raise ValueError("invalid funding rate")
                    self.marks[a] = dict(
                        mark=price_text(e["p"]),
                        rate=str(rate),
                        next=integer(e["T"]),
                        event=ts,
                        received=received,
                    )
                else:
                    raise ValueError("unknown market stream")

    async def depth(self, a):
        url = self.WSS + "/public/stream?streams=" + a.lower() + "@depth@100ms"
        async with self.http.ws_connect(url, heartbeat=20, max_msg_size=2 << 20) as ws:
            self.health[a] = "synchronizing"
            book = Depth()
            self.books[a] = book
            # Open the stream first. Its receive buffer covers the REST snapshot request.
            snap = await self.rest("depth", symbol=a, limit=1000)
            self.capture("snapshot", dict(e="snapshot", s=a, data=snap))
            book.snapshot(snap)
            since = time.monotonic()
            while time.monotonic() - since < 23 * 3600:
                text = await self.receive(ws)
                self.capture("public", text)
                e = unpack(text)
                if e["s"] != a or e["e"] != "depthUpdate" or e.get("st", 1) != 1:
                    raise ValueError("unexpected depth instrument/type")
                book.apply(e)
                self.last_event[a] = now()
                self.health[a] = "connected" if book.bridged else "synchronizing"

    async def recover(self):
        while True:
            await asyncio.sleep(1)
            for a in self.assets:
                r = self.store.current(a)
                if not r or r["status"] != "recovering":
                    continue
                end = self.store.db.execute(
                    "SELECT min(a) FROM pending WHERE stream=?", (r["id"],)
                ).fetchone()[0]
                if end is None:
                    continue
                if end - r["last"] > 20000:
                    self.event(
                        "invalid_trade",
                        a,
                        "repair exceeds bounded REST recovery; start a new generation",
                    )
                    continue
                rows = []
                start = r["last"]
                try:
                    while start <= end:
                        page = await self.rest(
                            "aggTrades",
                            symbol=a,
                            fromId=start,
                            limit=min(1000, end - start + 1),
                        )
                        self.capture(
                            "rest_page",
                            dict(e="rest_page", s=a, fromId=start, data=page),
                        )
                        if not page or page[0]["a"] != start:
                            raise ValueError(
                                "REST history cannot cover missing interval"
                            )
                        # REST provides T, but no dissemination E. Keep this provenance explicit.
                        rows.extend(
                            dict(x, e="aggTrade", s=a) for x in page if x["a"] <= end
                        )
                        if page[-1]["a"] < start:
                            raise ValueError("nonadvancing REST page")
                        start = page[-1]["a"] + 1
                    self.capture("recovery", dict(e="repair", s=a, trades=rows))
                except ValueError as exc:
                    self.event("invalid_trade", a, str(exc))
                except (aiohttp.ClientError, RetryAfter, TimeoutError) as exc:
                    self.event("incident", a, "REST recovery: " + str(exc))
                    await asyncio.sleep(max(3, getattr(exc, "seconds", 0)))

    async def run(self):
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=15)
        ) as self.http:
            self.health["metadata"] = "checking USD-M contracts"
            delay = 1
            while True:
                try:
                    exchange = await self.rest("exchangeInfo")
                    break
                except aiohttp.ClientResponseError as exc:
                    if 400 <= exc.status < 500:
                        raise
                    reason = str(exc)
                except (aiohttp.ClientError, asyncio.TimeoutError, RetryAfter) as exc:
                    reason = str(exc)
                self.health["metadata"] = reason
                self.event("incident", "metadata", reason)
                await asyncio.sleep(max(delay, self.retry_until - time.monotonic()))
                delay = min(60, delay * 2)
            roster = {
                s["symbol"]
                for s in exchange["symbols"]
                if s["contractType"] == "PERPETUAL"
                and s["quoteAsset"] == "USDT"
                and s["status"] == "TRADING"
            }
            if not set(self.assets) <= roster:
                raise ValueError(
                    "unavailable USD-M perpetuals: " + str(set(self.assets) - roster)
                )
            self.health["metadata"] = "verified"
            coros = [self.retry("market", self.market), self.recover()]
            coros.extend(self.retry(a, lambda a=a: self.depth(a)) for a in self.assets)
            tasks = [asyncio.create_task(c) for c in coros]
            try:
                await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                self.books.clear()
                self.marks.clear()
                self.last_trade.clear()
                self.health["market"] = "disconnected"
