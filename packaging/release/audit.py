"""Inspect reachable git blobs and release payloads. Report paths, never secret values."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import zipfile

PATTERNS = {
    "private key": rb"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY(?: BLOCK)?-----",
    "GitHub credential": rb"(?:gh[pousr]_[A-Za-z0-9]{35,}|github_pat_[A-Za-z0-9_]{60,})",
    "cloud access key": rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "embedded credential": rb"https?://[^\s:/@]+:[^\s/@]{8,}@",
    "literal service secret": rb"""(?im)^\s*(?:export\s+)?(?:api[_-]?key|api[_-]?secret|access[_-]?token|client[_-]?secret|password)\s*[:=]\s*["'][\w+./=-]{15,}["']""",
}
FORBIDDEN = {
    "data",
    "runs",
    ".aws",
    ".ssh",
    ".env",
    ".git-credentials",
    ".claude",
    ".codex",
}
RULES = {k: re.compile(v) for k, v in PATTERNS.items()}


def scan(label, payload, findings, depth=0):
    for name, pattern in RULES.items():
        if pattern.search(payload):
            findings.append([label, name])
    if depth >= 3:
        return
    if payload.startswith(b"PK\x03\x04"):
        with zipfile.ZipFile(io.BytesIO(payload)) as z:
            for member in z.infolist():
                path = PurePosixPath(member.filename)
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or FORBIDDEN.intersection(path.parts[:1])
                ):
                    findings.append(
                        [label + "!" + member.filename, "unsafe/unintended path"]
                    )
                if not member.is_dir():
                    scan(
                        label + "!" + member.filename,
                        z.read(member),
                        findings,
                        depth + 1,
                    )
    elif label.endswith(".gz"):
        data = gzip.decompress(payload)
        if label.endswith(".tar.gz"):
            with tarfile.open(fileobj=io.BytesIO(data)) as t:
                for f in t:
                    if f.isfile():
                        scan(
                            label + "!" + f.name,
                            t.extractfile(f).read(),
                            findings,
                            depth + 1,
                        )
        else:
            scan(label + "!content", data, findings, depth + 1)


def audit(files):
    git = lambda *args: subprocess.check_output(["git", *args])
    entries = git("rev-list", "--objects", "--all").decode().splitlines()
    findings = []
    blob_count = 0
    public_head = set(git("rev-list", "--objects", "HEAD").decode().splitlines())
    inventory = []
    for entry in entries:
        oid, _, path = entry.partition(" ")
        if not path or git("cat-file", "-t", oid).strip() != b"blob":
            continue
        blob_count += 1
        if FORBIDDEN.intersection(PurePosixPath(path).parts[:1]):
            findings.append([path, "unexpected git path"])
        if path.endswith(
            (".whl", ".zip", ".docx", ".pdf", ".parquet", ".safetensors", ".gz")
        ):
            inventory.append(
                dict(path=path, oid=oid, reachable_from_head=entry in public_head)
            )
        scan(oid[:12] + ":" + path, git("cat-file", "blob", oid), findings)
    assets = {}
    for f in files:
        payload = f.read_bytes()
        assets[f.name] = hashlib.sha256(payload).hexdigest()
        scan(f.name, payload, findings)
    return dict(
        revision=git("rev-parse", "HEAD").decode().strip(),
        reachable_blobs=blob_count,
        commits=int(git("rev-list", "--count", "--all")),
        asset_sha256=assets,
        identified_binaries=inventory,
        findings=findings,
        scope="Known credential signatures, archive members and path inventory. Manual review required for matches and redistribution.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("files", type=Path, nargs="*")
    a = p.parse_args()
    report = audit(a.files)
    a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        report["commits"],
        "commits",
        report["reachable_blobs"],
        "blobs",
        len(report["findings"]),
        "matches",
    )
    raise SystemExit(bool(report["findings"]))
