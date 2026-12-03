"""Export evaluated custom checkpoints without importing foreign Python pickles."""

from pathlib import Path
from shutil import copyfile

import numpy as np
from safetensors.numpy import load_file

from quant_patchtst.inference import ModelCatalog
from quant_patchtst.inference.custom import contract
from quant_patchtst.inference.catalog import MODELS
from .common import digest, identity, read, stage, write


def export(run, output, *, selectors=None):
    """Combine runs or select (dib_config, condition) pairs; refuse ambiguous selectors."""
    if Path(output).resolve().name == "final-v1":
        raise ValueError("final-v1 is reserved for the official release")
    roots = [Path(run)] if isinstance(run, (str, Path)) else list(map(Path, run))
    selected = None if selectors is None else set(map(tuple, selectors))
    with stage(output) as dst:
        entries = {}
        probes = {}
        for root in roots:
            runsha = digest(root / "run.json")
            spec = read(root / "run.json")
            receipt = read(root / "completion.json")
            if receipt["status"] != "PASS" or receipt["run_sha256"] != runsha:
                raise ValueError("incomplete or changed run")
            if [item["condition"] for item in receipt["models"]] != spec["conditions"]:
                raise ValueError("completion roster differs from the run")
            cfg = spec["dib_config"]
            for fit in receipt["models"]:
                cond = fit["condition"]
                key = (cfg, cond)
                if selected is not None and key not in selected:
                    continue
                if (
                    cond not in MODELS
                    or cfg not in contract()["dib_parameters"]
                    or key in entries
                ):
                    raise ValueError("invalid or repeated selector")
                folder = root / cond
                for f in (
                    "last.pt",
                    "final.safetensors",
                    "probe.safetensors",
                    "epochs.json",
                    "initialization.json",
                    "metrics.json",
                    "validation.parquet",
                ):
                    if digest(folder / f) != fit["files"][f]:
                        raise ValueError("fit checksum mismatch: " + f)
                filename = f"{cfg}-{cond}.safetensors"
                copyfile(folder / "final.safetensors", dst / filename)
                entries[key] = dict(
                    dib_config=cfg,
                    condition=cond,
                    dib_parameters=contract()["dib_parameters"][cfg],
                    file=filename,
                    tasks=MODELS[cond].tasks,
                    export_sha256=fit["files"]["final.safetensors"],
                    source_checkpoint_sha256=fit["files"]["last.pt"],
                    parity_probe_sha256=fit["files"]["probe.safetensors"],
                    dataset_sha256=spec["dataset_sha256"],
                    run_sha256=runsha,
                    fit_id=fit["fit_id"],
                    split=spec["split"],
                    split_id=spec["split_id"],
                    training_settings=spec["settings"],
                    training_runtime=spec["runtime"],
                    code_sha256={
                        **spec["code_sha256"],
                        "adapter": spec["adapter_sha256"],
                    },
                    training_assets=fit["training_assets"],
                    source=spec["source"],
                )
                probes[key] = folder / "probe.safetensors"
        if not entries or (selected is not None and set(entries) != selected):
            raise ValueError("missing requested models")
        records = [entries[k] for k in sorted(entries)]
        release = "custom-" + identity(records)[:24]
        for item in records:
            item["model_id"] = f"{release}/{item['dib_config']}/{item['condition']}"
        common = contract()
        del common["dib_parameters"]
        write(
            dst / "manifest.json",
            dict(
                kind="custom",
                release=release,
                format_version=2,
                models=records,
                **common,
            ),
        )
        catalog = ModelCatalog.open(dst)
        errors = {}
        for (cfg, cond), path in probes.items():
            ref = load_file(str(path))
            model = catalog.load(dib_config=cfg, condition=cond)
            out = model.predict(log_closes=ref["input"])
            logits = np.column_stack([out.logits[t] for t in out.tasks])
            np.testing.assert_allclose(logits, ref["logits"], atol=2e-4, rtol=2e-5)
            errors[f"{cfg}/{cond}"] = float(np.abs(logits - ref["logits"]).max())
        write(
            dst / "export_receipt.json",
            dict(
                status="PASS",
                manifest_sha256=digest(dst / "manifest.json"),
                cpu_max_abs_logit_errors=errors,
            ),
        )
    return Path(output).resolve()
