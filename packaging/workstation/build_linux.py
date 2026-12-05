"""Build a relocatable Linux CPU application from a wheel and two CPython prefixes.

Build-time only. Neither conda nor pip runs on the end user's computer.
"""

import argparse
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
from zipfile import ZipFile
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def copy_file(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.is_symlink() and not os.path.isabs(os.readlink(src)):
        dest.symlink_to(os.readlink(src))
    else:
        shutil.copy2(src, dest)


def interpreter(prefix, dst, version):
    # Use the actual conda package file lists, never copy a user's site-packages,
    # activation scripts, credentials, caches or local configuration.
    records = {
        r["name"]: r
        for p in (prefix / "conda-meta").glob("*.json")
        for r in [json.loads(p.read_text())]
    }
    needed = ["python"]
    seen = set()
    while needed:
        name = needed.pop()
        if name in seen or name in ("pip", "ld_impl_linux-64") or name.startswith("__"):
            continue
        seen.add(name)
        r = records[name]
        needed.extend(x.split()[0] for x in r["depends"])
        for rel in r["files"]:
            src = prefix / rel
            if (
                "/site-packages/" in rel
                or rel.endswith(".a")
                or "__pycache__" in rel
                or (dst / rel).exists()
                or (dst / rel).is_symlink()
            ):
                continue
            if (
                rel.startswith("lib/python" + version + "/")
                or rel.startswith("ssl/")
                or rel.startswith("lib/ossl-modules/")
                or rel.startswith("share/licenses/")
                or rel in ("bin/python", "bin/python" + version, "bin/python3")
                or (rel.startswith("lib/") and rel.count("/") == 1 and ".so" in rel)
            ):
                if src.is_file() or src.is_symlink():
                    copy_file(src, dst / rel)
        licenses = (
            Path(r.get("extracted_package_dir", "/nonexistent")) / "info" / "licenses"
        )
        if licenses.is_dir():
            shutil.copytree(licenses, dst / "licenses" / name, dirs_exist_ok=True)
    return {n: records[n]["version"] + "-" + records[n]["build"] for n in sorted(seen)}


def wheels(paths, site):
    for p in paths:
        with ZipFile(p) as z:
            for name in z.namelist():
                if name.startswith("/") or ".." in Path(name).parts:
                    raise ValueError("invalid wheel member")
            z.extractall(site)


def installed_dependencies(site, cpu_wheel):
    # CPU torch metadata determines the dependency closure, excluding CUDA extras.
    from email.parser import BytesParser

    with ZipFile(cpu_wheel) as z:
        meta = BytesParser().parsebytes(
            z.read(next(n for n in z.namelist() if n.endswith(".dist-info/METADATA")))
        )
    todo = list(meta.get_all("Requires-Dist", [])) + [
        "numpy",
        "aiohttp",
        "safetensors",
        "packaging",  # imported by safetensors.torch at runtime
        "pyarrow",
        "PySide6-Essentials==6.8.3",
        "certifi",
    ]
    versions = {}
    while todo:
        req = Requirement(todo.pop())
        if req.marker and not req.marker.evaluate({"extra": ""}):
            continue
        key = canonicalize_name(req.name)
        if key in versions:
            continue
        d = md.distribution(req.name)
        if not req.specifier.contains(d.version, prereleases=True):
            raise ValueError(str(req) + " conflicts with " + d.version)
        versions[key] = d.version
        for f in d.files or ():
            if (
                ".." in f.parts
                or f.is_absolute()
                or "__pycache__" in f.parts
                or f.suffix == ".pyc"
            ):
                continue
            src = Path(d.locate_file(f))
            if src.is_file() and not (site / f).exists():
                copy_file(src, site / f)
        todo.extend(d.requires or [])
    versions["torch"] = meta["Version"]
    return versions


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def build(a):
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    modern = a.modern.resolve()
    old = a.legacy.resolve()
    runtime = out / "runtime"
    dib = out / "dib"
    locks = {
        name: interpreter(src, dest, ver)
        for name, src, dest, ver in [
            ("interpreter", modern, runtime, "3.10"),
            ("worker_interpreter", old, dib, "3.8"),
        ]
    }
    site = runtime / "lib/python3.10/site-packages"
    locks["dependencies"] = installed_dependencies(site, a.torch)
    wheels([a.torch, a.wheel], site)
    wheels(sorted(a.legacy_wheels.glob("*.whl")), dib / "lib/python3.8/site-packages")
    if a.bundle:
        from quant_patchtst.inference import ModelCatalog

        cat = ModelCatalog.open(a.bundle)
        dest = out / "models/final-v1"
        dest.mkdir(parents=True)
        shutil.copyfile(a.bundle / "manifest.json", dest / "manifest.json")
        if (
            dest.joinpath("manifest.json").read_bytes()
            != a.bundle.joinpath("manifest.json").read_bytes()
            or len(cat.list_models()) != 15
        ):
            raise ValueError("expected official bundle")
        for cfg, cond in cat.list_models():
            record = cat.describe(dib_config=cfg, condition=cond)
            p = a.bundle / record["file"]
            if hashlib.sha256(p.read_bytes()).hexdigest() != record["export_sha256"]:
                raise ValueError("invalid official weights")
            shutil.copyfile(p, dest / p.name)
        ModelCatalog.open(dest)
    native = out / "native"
    native.mkdir()
    shutil.copyfile(
        a.xcb / "usr/lib/x86_64-linux-gnu/libxcb-cursor.so.0",
        native / "libxcb-cursor.so.0",
    )
    shutil.copy2(
        a.xcb / "usr/share/doc/libxcb-cursor0/copyright",
        native / "libxcb-cursor-copyright",
    )
    locks["xcb_cursor_sha256"] = sha256(native / "libxcb-cursor.so.0")
    launcher = out / "quant-workstation"
    launcher.write_text("""#!/bin/sh
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
export LD_LIBRARY_PATH="$root/native${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export QUANT_PATCHTST_DIB_PYTHON="$root/dib/bin/python"
export QUANT_PATCHTST_OFFICIAL_BUNDLE="$root/models/final-v1"
export SSL_CERT_FILE="$root/runtime/lib/python3.10/site-packages/certifi/cacert.pem"
exec "$root/runtime/bin/python" -IB -m quant_patchtst.workstation.desktop "$@"
""")
    launcher.chmod(0o755)
    shutil.copy2(Path(__file__).with_name("install.sh"), out / "install.sh")
    locks["wheels"] = {
        p.name: sha256(p) for p in [a.wheel, a.torch, *a.legacy_wheels.glob("*.whl")]
    }
    (out / "runtime-lock.json").write_text(
        json.dumps(locks, sort_keys=True, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in (
        "modern",
        "legacy",
        "legacy-wheels",
        "wheel",
        "torch",
        "xcb",
        "output",
        "bundle",
    ):
        p.add_argument("--" + arg, type=Path, required=arg != "bundle")
    build(p.parse_args())
