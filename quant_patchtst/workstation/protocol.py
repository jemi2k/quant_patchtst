"""Bounded JSON lines on private inherited pipes. Compatible with both runtimes."""

import json

VERSION = 1
LIMIT = 12 * 1024 * 1024


def frame(message):
    data = (
        json.dumps(
            dict(message, v=VERSION), allow_nan=False, separators=(",", ":")
        ).encode()
        + b"\n"
    )
    if len(data) > LIMIT:
        raise ValueError("IPC message is too large")
    return data


def decode(data):
    if len(data) > LIMIT or not data.endswith(b"\n"):
        raise ValueError("invalid IPC frame length")
    msg = json.loads(data)
    if not isinstance(msg, dict) or msg.get("v") != VERSION:
        raise ValueError("incompatible IPC version")
    return msg
