"""Production HTTP/WebSocket protocol over loopback with a scripted public-exchange fixture."""

import asyncio
from pathlib import Path
import tempfile
import unittest

from aiohttp import web
from aiohttp.test_utils import TestServer

from quant_patchtst.workstation.feeds import Binance
from quant_patchtst.workstation.store import Store, now


class LoopbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_market_disconnect_rest_bridge_depth_and_mark(self):
        symbol = "ETHUSDT"
        t = now()
        connections = []
        released = asyncio.Event()
        pages = []

        def trade(i):
            return dict(a=i, p="101.25", q="2", f=i, l=i, T=t, m=False)

        async def info(_):
            return web.json_response(
                dict(
                    symbols=[
                        dict(
                            symbol=symbol,
                            contractType="PERPETUAL",
                            quoteAsset="USDT",
                            status="TRADING",
                        )
                    ]
                )
            )

        async def depth(_):
            return web.json_response(
                dict(lastUpdateId=17, bids=[["100", "2"]], asks=[["102", "2"]])
            )

        async def trades(request):
            start = int(request.query["fromId"])
            pages.append(start)
            return web.json_response(
                [
                    trade(i)
                    for i in range(start, min(4, start + int(request.query["limit"])))
                ]
            )

        async def market(request):
            self.assertEqual(
                request.query["streams"], "ethusdt@aggTrade/ethusdt@markPrice@1s"
            )
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            connections.append(1)
            i = 1 if len(connections) == 1 else 3
            await ws.send_json(
                dict(
                    stream="ethusdt@aggTrade",
                    data=dict(**trade(i), e="aggTrade", s=symbol, E=t + 1),
                )
            )
            if i == 3:
                await ws.send_json(
                    dict(
                        stream="ethusdt@markPrice@1s",
                        data=dict(
                            e="markPriceUpdate",
                            s=symbol,
                            E=t + 2,
                            T=t + 3600000,
                            p="101",
                            r="0.0001",
                        ),
                    )
                )
                await released.wait()
            await ws.close()
            return ws

        async def book(request):
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.send_json(
                dict(
                    stream="ethusdt@depth@100ms",
                    data=dict(
                        e="depthUpdate",
                        s=symbol,
                        E=t,
                        T=t,
                        U=16,
                        u=18,
                        pu=15,
                        b=[],
                        a=[],
                    ),
                )
            )
            await released.wait()
            await ws.close()
            return ws

        app = web.Application()
        for path, fn in [
            ("/fapi/v1/exchangeInfo", info),
            ("/fapi/v1/depth", depth),
            ("/fapi/v1/aggTrades", trades),
            ("/market/stream", market),
            ("/public/stream", book),
        ]:
            app.router.add_get(path, fn)
        server = TestServer(app)
        try:
            await server.start_server()
        except PermissionError:
            self.skipTest("loopback socket permission required")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                store = Store(Path(tmp) / "db")
                f = Binance(store, (symbol,))
                f.REST = str(server.make_url("")).rstrip("/")
                f.WSS = f.REST.replace("http://", "ws://")
                task = asyncio.create_task(f.run())
                try:

                    async def achieved():
                        while True:
                            if task.done():
                                task.result()
                            r = store.current(symbol)
                            if r and r["last"] == 3 and r["status"] == "verified":
                                return
                            await asyncio.sleep(0.03)

                    await asyncio.wait_for(achieved(), 10)
                    self.assertEqual(len(connections), 2)
                    self.assertEqual(pages, [1])
                    self.assertEqual(f.books[symbol].top()["update"], 18)
                    self.assertEqual(f.marks[symbol]["mark"], "101")
                    self.assertEqual(
                        store.db.execute("select count(*) from tape").fetchone()[0], 3
                    )
                    self.assertGreaterEqual(
                        store.db.execute("select count(*) from raw").fetchone()[0], 8
                    )
                finally:
                    task.cancel()
                    released.set()
                    await asyncio.gather(task, return_exceptions=True)
                    store.db.close()
        finally:
            await server.close()


if __name__ == "__main__":
    unittest.main()
