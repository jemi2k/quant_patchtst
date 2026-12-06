"""Synchronous worker client, owned by the backend processing thread."""

import os
from pathlib import Path
import subprocess
import sys

from .protocol import LIMIT, decode, frame


class Worker:
    def __init__(self, interpreter=None):
        default = (
            Path(sys.prefix).parent
            / "dib"
            / ("python.exe" if os.name == "nt" else "bin/python")
        )
        executable = interpreter or os.getenv("QUANT_PATCHTST_DIB_PYTHON") or default
        if not Path(executable).is_file():
            raise RuntimeError(
                "Isolated DIB runtime missing. Install the standalone workstation bundle."
            )
        self.p = subprocess.Popen(
            [str(executable), "-IB", str(Path(__file__).with_name("worker38.py"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.serial = 0
        try:
            self.info = self.read()
            if self.info.get("type") != "ready":
                raise RuntimeError("DIB worker handshake failed")
        except BaseException:
            self.close()
            raise

    def read(self):
        raw = self.p.stdout.readline(LIMIT + 1)
        if not raw:
            raise RuntimeError("DIB worker stopped; validated progress remains on disk")
        return decode(raw)

    def call(self, op, sid, **fields):
        self.serial += 1
        self.p.stdin.write(frame(dict(op=op, id=self.serial, stream=sid, **fields)))
        self.p.stdin.flush()
        result = self.read()
        if result.get("id") != self.serial:
            raise RuntimeError("DIB worker response mismatch")
        return result

    def close(self):
        self.p.stdin.close()
        try:
            self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.p.stdout.close()
