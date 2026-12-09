"""Fetch only the versioned, digest-pinned redistributables for Windows chart CI."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
ADDON = "PySide6_Addons-6.8.3-cp39-abi3-win_amd64.whl"
ADDON_URL = (
    "https://files.pythonhosted.org/packages/77/e8/bbe84519355814166bbb7e867dfc8c7ea0044827d64b6b11c29a7b1a7424/"
    + ADDON
)


def fetch(item):
    path, url, expected = item
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "curl",
            "--fail",
            "--silent",
            "--show-error",
            "--location",
            "--retry",
            "3",
            "--max-time",
            "300",
            "--output",
            str(path),
            url,
        ],
        check=True,
    )
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError("Input hash differs for " + path.name)


def main(dest):
    lock = json.loads((ROOT / "packaging/workstation/windows-inputs.json").read_bytes())
    items = [
        (dest / group / name, spec["url"], spec["sha256"])
        for group, entries in lock.items()
        for name, spec in entries.items()
    ]
    items.append(
        (
            dest / ADDON,
            ADDON_URL,
            "67548f6db11f4e1b7e4b6efd9c3fc2e8d275188a7b2feac388961128572a6955",
        )
    )
    public = json.loads(
        (ROOT / "qualification/public-release/downloads.json").read_bytes()
    )
    model = next(
        x
        for x in public["library-v0.3.0"]["assets"]
        if x["name"] == "quant-patchtst-models-final-v1.zip"
    )
    items.append((dest / model["name"], model["url"], model["sha256"]))
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(fetch, items))
    with ZipFile(dest / model["name"]) as z:
        z.extractall(dest)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
