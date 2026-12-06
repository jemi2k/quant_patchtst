"""Verify release archives, the immutable model set and the packaged offline recording."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from zipfile import ZipFile

OFFICIAL = "a07119d1938d83979598bb7ca68031c004ec99bbc01d9ff6193bffaa3624fda4"
RECEIPT = "8b813e4dd120c558ac515bef8a48a0ba672a4ee265c3dd22482c068465d5bbcf"


def verify(names, get):
    names = list(names)
    if len(names) != len(set(names)):
        raise ValueError("duplicate archive member")
    roots = set()
    for name in names:
        p = PurePosixPath(name)
        if not p.parts or p.is_absolute() or ".." in p.parts or "\\" in name:
            raise ValueError("unsafe path")
        roots.add(p.parts[0])
        if {".ssh", ".aws", ".env", ".git", ".git-credentials"}.intersection(p.parts):
            raise ValueError("unexpected private path")
    if len(roots) != 1:
        raise ValueError("expected one application directory")
    root = roots.pop() + "/"

    def fetch(suffix):
        matches = [n for n in names if n.endswith(suffix)]
        if len(matches) != 1:
            raise ValueError(suffix)
        return get(matches[0])

    manifest = get(root + "models/final-v1/manifest.json")
    assert hashlib.sha256(manifest).hexdigest() == OFFICIAL
    rows = json.loads(manifest)["models"]
    assert len(rows) == 15
    roster = {r["file"] for r in rows}
    prefix = root + "models/final-v1/"
    assert {n[len(prefix):] for n in names if n.startswith(prefix)} == roster | {"manifest.json"}
    for row in rows:
        assert hashlib.sha256(get(prefix + row["file"])).hexdigest() == row["export_sha256"]
    receipt = fetch("/quant_patchtst/workstation/resources/market-example.json")
    assert hashlib.sha256(receipt).hexdigest() == RECEIPT
    data = json.loads(receipt)
    assert hashlib.sha256(fetch("/quant_patchtst/workstation/resources/eth-202001.parquet")).hexdigest() == data["recording_sha256"]
    return dict(regular_files=len(names), official_models=len(rows), model_manifest=OFFICIAL,
                archive_demo_records=data["records"], archive_demo_sha256=data["recording_sha256"])


def verify_archive(path):
    if path.suffix == ".zip":
        with ZipFile(path) as z:
            if z.testzip() is not None:
                raise ValueError("ZIP CRC failed")
            return verify((m.filename for m in z.infolist() if not m.is_dir()), z.read)
    # Keep only the few required payloads while scanning the gzip stream once.
    names, payload = [], {}
    with tarfile.open(path, "r|gz") as t:
        for m in t:
            if m.issym() or m.islnk():
                target = PurePosixPath(m.linkname)
                if target.is_absolute() or ".." in target.parts:
                    raise ValueError(f"unexpected link to {target}")
            if m.isfile():
                names.append(m.name)
                if "/models/final-v1/" in m.name or m.name.endswith(("/market-example.json", "/eth-202001.parquet")):
                    payload[m.name] = t.extractfile(m).read()
    return verify(names, payload.__getitem__)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    a = p.parse_args()
    print(json.dumps(verify_archive(a.archive), indent=2))
