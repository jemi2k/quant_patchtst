"""Local receipts, atomic publication, and access to the shared research modules."""

import hashlib
import importlib
import importlib.util
import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


def ref(name):
    prefix = (
        "quant_patchtst._research."
        if importlib.util.find_spec("quant_patchtst._research")
        else ""
    )
    return importlib.import_module(prefix + name)


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def identity(obj):
    return hashlib.sha256(encoded(obj)).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, obj):
    with Path(path).open("xb") as f:
        f.write(encoded(obj))


@contextmanager
def stage(destination):
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent, prefix=".custom-") as tmp:
        work = Path(tmp) / "new"
        work.mkdir()
        yield work
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(work, destination)
