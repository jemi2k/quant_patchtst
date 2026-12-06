"""Diagnose official public endpoint responses without credentials, proxies or alternate routes."""

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import ssl


def probe(host, path, websocket=False):
    out = {"url": ("wss://" if websocket else "https://") + host + path}
    conn = http.client.HTTPSConnection(host, timeout=12)
    try:
        conn.connect()
        cert = conn.sock.getpeercert()
        out["tls"] = dict(
            issuer=cert["issuer"], subject=cert["subject"], version=conn.sock.version()
        )
        headers = {"User-Agent": "Quant-PatchTST-public-diagnostics/1"}
        if websocket:
            key = base64.b64encode(os.urandom(16)).decode()
            headers.update(
                {
                    "Connection": "Upgrade",
                    "Upgrade": "websocket",
                    "Sec-WebSocket-Version": "13",
                    "Sec-WebSocket-Key": key,
                }
            )
        conn.request("GET", path, headers=headers)
        r = conn.getresponse()
        out["status"] = r.status
        out["headers"] = {
            k: v
            for k, v in r.getheaders()
            if k.lower()
            in (
                "date",
                "server",
                "via",
                "x-cache",
                "x-amz-cf-pop",
                "content-type",
                "content-length",
                "location",
                "retry-after",
                "upgrade",
                "connection",
                "cf-ray",
                "content-encoding",
            )
        }
        if r.status == 101:
            expected = base64.b64encode(
                hashlib.sha1(
                    (key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode()
                ).digest()
            ).decode()
            out["upgrade_verified"] = r.getheader("Sec-WebSocket-Accept") == expected
        elif r.status >= 400:
            out["response_body"] = r.read().decode("utf-8", errors="replace")
    except (OSError, ValueError, http.client.HTTPException) as exc:
        out["error"] = str(exc)
    finally:
        conn.close()
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report = dict(
        utc=datetime.now(timezone.utc).isoformat(),
        responses=[
            probe("fapi.binance.com", "/fapi/v1/exchangeInfo"),
            probe(
                "fstream.binance.com", "/market/stream?streams=ethusdt@aggTrade", True
            ),
            probe(
                "fstream.binance.com",
                "/public/stream?streams=ethusdt@depth@100ms",
                True,
            ),
        ],
    )
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print([(r.get("status"), r.get("error")) for r in report["responses"]])
