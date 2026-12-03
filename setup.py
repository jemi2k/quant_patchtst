"""Include the existing research implementation under a private installed namespace.

Only import paths change. The files listed below remain the sole maintained
sources; the public trainer never imports a generic top-level 'models' package
from an unrelated installation.
"""

from pathlib import Path
import re
from setuptools import setup
from setuptools.command.build_py import build_py

MODULES = """
configs train_step models.PatchTST layers.Embed layers.RevIN
layers.SelfAttention_Family layers.Transformer_EncDec training.engine
training.weighting training.predictions data_engine.config data_engine.dib_configs
data_engine.bars data_engine.dib_replay data_engine.labels data_engine.label_audit
data_engine.label_output data_engine.label_source data_engine.ingest data_engine.cpcv_split
""".split()


class BuildResearch(build_py):
    def run(self):
        super().run()
        root = Path(self.build_lib) / "quant_patchtst" / "_research"
        root.mkdir(exist_ok=True)
        (root / "__init__.py").touch()
        for name in MODULES:
            rel = Path(*name.split(".")).with_suffix(".py")
            output = root / rel
            output.parent.mkdir(exist_ok=True)
            (output.parent / "__init__.py").touch()
            source = rel.read_text(encoding="utf8")
            source = re.sub(
                r"(?m)^(\s*from )(configs|train_step|models|layers|training|data_engine)(?=[. ])",
                r"\1quant_patchtst._research.\2",
                source,
            )
            output.write_text(source, encoding="utf8")


setup(cmdclass={"build_py": BuildResearch})
