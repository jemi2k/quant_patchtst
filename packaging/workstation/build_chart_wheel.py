"""Build the Windows application wheel in a clean staging tree, without changing library or Linux versions."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Only package sources and the reviewed desktop example belong in the wheel.
        for name in (
            "quant_patchtst",
            "data_engine",
            "layers",
            "models",
            "training",
            "docs",
            "examples",
        ):
            shutil.copytree(
                ROOT / name,
                root / name,
                ignore=shutil.ignore_patterns(
                    "__pycache__", "*.pyc", "research_summary"
                ),
            )
        for name in (
            "setup.py",
            "MANIFEST.in",
            "LICENSE",
            "configs.py",
            "train_step.py",
            "requirements-dib.txt",
        ):
            shutil.copy2(ROOT / name, root / name)
        config = (ROOT / "pyproject.toml").read_text()
        old = 'version = "0.4.1rc2"'
        if config.count(old) != 1:
            raise ValueError(
                "Review the base project version before building the Windows candidate"
            )
        (root / "pyproject.toml").write_text(
            config.replace(old, 'version = "0.5.0rc1"'), encoding="utf-8"
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-deps",
                "--no-index",
                "--no-build-isolation",
                "-w",
                str(output.resolve()),
                str(root),
            ],
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    build(p.parse_args().output)
