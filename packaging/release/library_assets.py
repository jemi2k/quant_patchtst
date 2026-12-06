"""Stage the reviewed wheel and frozen model archive without changing either source."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_STORED, ZipFile, ZipInfo

from quant_patchtst.inference import ModelCatalog
from quant_patchtst.inference._release import FINAL_V1_SHA256


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage(wheel, sdist, bundle, out):
    if (
        wheel.name != "quant_patchtst-0.3.0-py3-none-any.whl"
        or sdist.name != "quant_patchtst-0.3.0.tar.gz"
    ):
        raise ValueError("unexpected library artifact")
    out.mkdir(parents=True, exist_ok=False)
    catalog = ModelCatalog.open(bundle, expected_sha256=FINAL_V1_SHA256)
    if len(catalog.list_models()) != 15:
        raise ValueError("incomplete official roster")
    files = [bundle / "manifest.json"]
    for cfg, cond in catalog.list_models():
        info = catalog.describe(dib_config=cfg, condition=cond)
        file = bundle / info["file"]
        if digest(file) != info["export_sha256"]:
            raise ValueError(file.name)
        files.append(file)
    with ZipFile(
        out / "quant-patchtst-models-final-v1.zip", "x", compression=ZIP_STORED
    ) as z:
        for p in sorted(files):
            member = ZipInfo("final-v1/" + p.name, (2026, 1, 1, 0, 0, 0))
            member.external_attr = 0o100644 << 16
            z.writestr(member, p.read_bytes())
    for p in (wheel, sdist):
        shutil.copyfile(p, out / p.name)
    shutil.copyfile(files[0], out / "final-v1-manifest.json")
    checks = "".join(f"{digest(f)}  {f.name}\n" for f in sorted(out.iterdir()))
    (out / "SHA256SUMS").write_text(checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("wheel", "sdist", "bundle", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    stage(args.wheel, args.sdist, args.bundle, args.out)
