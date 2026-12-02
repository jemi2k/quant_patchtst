"""Offline, versioned model selection. Only safetensors are loaded here."""
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load as load_tensors

from ._network.model import LongOnlyPatchTST, SharedDualHeadPatchTST, ShortOnlyPatchTST
from ._release import FINAL_V1_SHA256
from .predictor import Predictor


CONFIGS = ("fixed5k", "fixed10k", "fixed20k", "fixed28k", "dynema28k")
MODELS = {"shared": SharedDualHeadPatchTST, "long": LongOnlyPatchTST, "short": ShortOnlyPatchTST}


class ModelCatalog:
    def __init__(self, root, manifest):
        self._root = root
        self._common = {k: v for k, v in manifest.items() if k != "models"}
        self._models = {(r["dib_config"], r["condition"]): r for r in manifest["models"]}

    @classmethod
    def open(cls, path):
        root = Path(path).resolve(strict=True)
        payload = (root / "manifest.json").read_bytes()
        if hashlib.sha256(payload).hexdigest() != FINAL_V1_SHA256:
            raise ValueError("unrecognized or damaged inference manifest; expected final-v1")
        manifest = json.loads(payload)
        catalog = cls(root, manifest)
        if (manifest["format_version"] != 1 or len(manifest["models"]) != 15 or
                set(catalog._models) != {(cfg, cond) for cfg in CONFIGS for cond in MODELS}):
            raise ValueError("unsupported model roster or release format")
        return catalog

    def list_models(self):
        """List selectors without loading any weights."""
        return tuple((cfg, cond) for cfg in CONFIGS for cond in MODELS)

    def describe(self, *, dib_config, condition):
        try:
            record = self._models[dib_config, condition]
        except KeyError:
            raise ValueError(f"unknown model {(dib_config, condition)}; use list_models()") from None
        return deepcopy({**self._common, **record})

    def load(self, *, dib_config, condition, device="cpu"):
        info = self.describe(dib_config=dib_config, condition=condition)
        target = torch.device(device)
        if target.type not in ("cpu", "cuda"):
            raise ValueError("supported devices: cpu, cuda, cuda:N")
        if target.type == "cuda" and (not torch.cuda.is_available() or
                (target.index is not None and target.index >= torch.cuda.device_count())):
            raise RuntimeError(f"{device} was requested but is unavailable; select cpu explicitly")
        file = (self._root / info["file"]).resolve(strict=True)
        if not file.is_relative_to(self._root):
            raise ValueError("model file is outside the bundle")
        payload = file.read_bytes()
        if hashlib.sha256(payload).hexdigest() != info["export_sha256"]:
            raise ValueError("weight checksum mismatch: " + info["model_id"])
        state = load_tensors(payload)
        # Meta construction avoids initializing random weights or consuming caller RNG.
        with torch.device("meta"):
            module = MODELS[condition](SimpleNamespace(**info["architecture"]))
        if tuple(info["tasks"]) != module.tasks or any(t.dtype != torch.float32 for t in state.values()):
            raise ValueError("invalid task or tensor dtype")
        module.load_state_dict(state, strict=True, assign=True)
        return Predictor(module.to(target).eval(), target, info)
