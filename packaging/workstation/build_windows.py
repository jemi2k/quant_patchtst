"""Cross-stage the two embedded CPythons and create the Windows CPU installer and ZIP.

Inputs are fetched separately. Each path under --inputs mirrors windows-inputs.json.
Run from the versioned source tree with the inference library installed.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from quant_patchtst.inference import ModelCatalog
from quant_patchtst.inference._release import FINAL_V1_SHA256

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERSION = "0.4.1-rc2"
CHART_VERSION = "0.5.0-rc2"
CHART_ADDON_HASH = "67548f6db11f4e1b7e4b6efd9c3fc2e8d275188a7b2feac388961128572a6955"

def add_webengine(wheel, site):
    """Copy the PySide bindings and the Windows PE dependency closure used by the chart."""
    if sha(wheel) != CHART_ADDON_HASH:
        raise ValueError("Windows Qt Addons wheel checksum differs")
    libs = {"QtWebChannel.pyd", "QtWebEngineCore.pyd", "QtWebEngineWidgets.pyd",
            "QtPositioning.pyd", "Qt6Positioning.dll", "Qt6WebChannel.dll",
            "Qt6WebEngineCore.dll", "Qt6WebEngineWidgets.dll", "QtWebEngineProcess.exe"}
    with ZipFile(wheel) as z:
        files = {"PySide6/" + n for n in libs}
        files.update(n for n in z.namelist() if n.startswith(
            ("PySide6/resources/", "PySide6/translations/qtwebengine_locales/"))
            and not n.endswith(("/", ".debug.bin")))
        for name in sorted(files):
            dst = site / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(name) as src, dst.open("xb") as out:
                shutil.copyfileobj(src, out)



def sha(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def unpack(source, dest):
    with ZipFile(source) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if path.is_absolute() or ".." in path.parts or any(s in member.filename for s in ("\\", ":")):
                raise ValueError(f"Invalid archive member {path}")
            if member.is_dir():
                continue
            # Data files in project/legacy wheels use the normal wheel layout.
            # No console entry point is used by the standalone application.
            parts = path.parts
            if parts[0].endswith(".data"):
                if parts[1] in ("purelib", "platlib"):
                    parts = parts[2:]
                elif parts[1] == "data":
                    parts = ("wheel-data", *parts[2:])
                else:
                    continue
            target = dest.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out)


def include_models(src, dest):
    cat = ModelCatalog.open(src, expected_sha256=FINAL_V1_SHA256)
    if len(cat.list_models()) != 15:
        raise ValueError("incomplete official bundle")
    dest.mkdir(parents=True)
    shutil.copy2(src / "manifest.json", dest)
    for cfg, cond in cat.list_models():
        item = cat.describe(dib_config=cfg, condition=cond)
        weight = src / item["file"]
        if sha(weight) != item["export_sha256"]:
            raise ValueError(weight.name)
        shutil.copy2(weight, dest)


def build(args):
    lock = json.loads((HERE / "windows-inputs.json").read_text())
    for group, items in lock.items():
        for name, spec in items.items():
            if sha(args.inputs / group / name) != spec["sha256"]:
                raise ValueError(f"Input hash differs for {group}/{name}")
    chart = args.chart_addon is not None
    version_name = CHART_VERSION if chart else VERSION
    name_stem = f"quant-workstation-{version_name}-windows-x64"
    wheel_version = version_name.replace("-rc", "rc")
    if args.wheel.name != f"quant_patchtst-{wheel_version}-py3-none-any.whl":
        raise ValueError("expected the workstation candidate wheel")
    args.output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as area:
        stage = Path(area).resolve() / name_stem
        for folder, group, version, abi in [
            ("runtime", "modern", "3.10.11", "310"), ("dib", "worker", "3.8.5", "38")
        ]:
            dest = stage / folder
            unpack(args.inputs / "win" / f"python-{version}-embed-amd64.zip", dest)
            site = dest / "Lib/site-packages"
            for name in sorted(lock[group]):
                unpack(args.inputs / group / name, site)
            # Torch and llvmlite import before the Qt or Arrow package augments
            # its own DLL search path. Put the wheel-supplied C++ redistributables
            # beside each interpreter for native loading in a clean installation.
            crt = site / ("PySide6" if group == "modern" else "pyarrow")
            for pattern in ("msvcp140*.dll", "vcruntime140*.dll", "concrt140.dll"):
                for dll in crt.glob(pattern):
                    shutil.copy2(dll, dest / dll.name)
            if not (dest / "msvcp140.dll").exists():
                raise ValueError(f"App-local C++ runtime missing for {folder}")
            if group == "modern":
                unpack(args.wheel, site)
                if chart:
                    add_webengine(args.chart_addon, site)
            (dest / f"python{abi}._pth").write_text(
                f"python{abi}.zip\n.\nLib/site-packages\nimport site\n", encoding="ascii"
            )
        include_models(args.bundle, stage / "models/final-v1")
        notices = stage / "notices"
        shutil.copytree(ROOT / "docs/licenses", notices)
        shutil.copy2(ROOT / "LICENSE", notices / "PROJECT-LICENSE.txt")
        for path in (args.gpl3, args.lgpl3):
            shutil.copy2(path, notices / path.name)
        for script in (("qualify_live.py",) if chart else ("qualify_linux.py", "qualify_windows.ps1", "qualify_live.py")):
            shutil.copy2(HERE / script, stage / script)
        if chart:
            shutil.copy2(HERE / "qualify_chart.py", stage)
            shutil.copy2(ROOT / "docs/WINDOWS_CHART.md", stage)
            shutil.copy2(ROOT / "docs/licenses/WEBENGINE.md", notices)
            for name in ("NOTICE.txt", "LIGHTWEIGHT-CHARTS-LICENSE.txt"):
                shutil.copy2(ROOT / "quant_patchtst/workstation/windows/assets" / name, notices / name)
            lock["qt_addon"] = {args.chart_addon.name: CHART_ADDON_HASH}
        lock["project_wheel"] = {args.wheel.name: sha(args.wheel)}
        lock["model_manifest"] = FINAL_V1_SHA256
        (stage / "runtime-lock.json").write_text(json.dumps(lock, indent=2) + "\n")
        subprocess.run([args.makensis, "-V2", "-DLAUNCHER=" + str(stage / "QuantWorkstation.exe"),
                        *(["-DENTRY=quant_patchtst.workstation.windows.desktop"] if chart else []),
                        str(HERE / "launcher.nsi")], check=True)
        paths = sorted(stage.rglob("*"))
        owned = Path(area).resolve() / "owned.nsh"
        def windows_relative(path):
            return str(path.relative_to(stage).as_posix()).replace("/", "\\").replace("$", "$$")
        lines = [
            f'Delete "$INSTDIR\\{windows_relative(p)}"' for p in paths if p.is_file()
        ] + [
            f'RMDir "$INSTDIR\\{windows_relative(p)}"' for p in reversed(paths) if p.is_dir()
        ]
        owned.write_text("\n".join(lines) + "\n", encoding="utf-8")
        installer = args.output.resolve() / (name_stem + "-setup.exe")
        subprocess.run([args.makensis, "-V2", "-DVERSION=" + version_name,
                        "-DINSTALLER=" + str(installer), "-DOWNED_FILES=" + str(owned),
                        "-DSTAGE=" + str(stage), str(HERE / "installer.nsi")], check=True)
        with ZipFile(args.output / (name_stem + ".zip"), "x", ZIP_DEFLATED, compresslevel=4) as z:
            for p in paths:
                if p.is_file():
                    z.write(p, f"{name_stem}/{p.relative_to(stage).as_posix()}")
    (args.output / "SHA256SUMS").write_text(
        "".join(f"{sha(p)}  {p.name}\n" for p in sorted(args.output.iterdir()))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "wheel", "bundle", "output", "gpl3", "lgpl3"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--chart-addon", type=Path, help="Pinned Windows Qt Addons wheel for the chart candidate")
    parser.add_argument("--makensis", default="makensis")
    build(parser.parse_args())
