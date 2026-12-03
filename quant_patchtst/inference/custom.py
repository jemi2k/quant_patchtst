"""Version 2 local model manifests. No training stack or executable artifacts."""

import hashlib
import json
import math
import re
from pathlib import Path


def contract():
    return json.loads(Path(__file__).with_name("contract.json").read_bytes())


def require(ok, detail):
    if not ok:
        raise ValueError(f"invalid custom manifest: {detail}")


def _hash(x):
    return isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x)


def _identity(value):
    data = (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    return hashlib.sha256(data).hexdigest()


def validate(manifest, configs, models):
    ref = contract()
    require(
        set(manifest)
        == {
            "format_version",
            "release",
            "kind",
            "models",
            "architecture",
            "input_contract",
            "targets",
            "output",
        },
        "unexpected or missing fields",
    )
    release = manifest["release"]
    require(
        manifest["kind"] == "custom"
        and manifest["format_version"] == 2
        and isinstance(release, str)
        and re.fullmatch(r"custom-[0-9a-f]{24}", release),
        "version or release",
    )
    for k in ("architecture", "input_contract", "targets", "output"):
        require(
            json.dumps(manifest[k], sort_keys=True)
            == json.dumps(ref[k], sort_keys=True),
            k,
        )
    records = manifest["models"]
    require(
        isinstance(records, list) and 1 <= len(records) <= len(configs) * len(models),
        "model count",
    )
    seen = set()
    for r in records:
        require(
            isinstance(r, dict)
            and set(r)
            == {
                "model_id",
                "dib_config",
                "condition",
                "dib_parameters",
                "file",
                "tasks",
                "export_sha256",
                "source_checkpoint_sha256",
                "dataset_sha256",
                "run_sha256",
                "fit_id",
                "training_assets",
                "source",
                "split",
                "split_id",
                "training_settings",
                "training_runtime",
                "code_sha256",
                "parity_probe_sha256",
            },
            "model fields",
        )
        cfg, cond = r["dib_config"], r["condition"]
        require(
            isinstance(cfg, str)
            and isinstance(cond, str)
            and cfg in configs
            and cond in models,
            "selector",
        )
        require((cfg, cond) not in seen, "duplicate selector")
        seen.add((cfg, cond))
        require(
            r["file"] == f"{cfg}-{cond}.safetensors"
            and r["model_id"] == f"{release}/{cfg}/{cond}",
            "paths/identity",
        )
        require(
            r["tasks"] == list(models[cond].tasks)
            and r["dib_parameters"] == ref["dib_parameters"][cfg],
            "tasks or DIB",
        )
        for k in (
            "export_sha256",
            "source_checkpoint_sha256",
            "dataset_sha256",
            "run_sha256",
            "fit_id",
            "split_id",
            "parity_probe_sha256",
        ):
            require(_hash(r[k]), k)
        assets = r["training_assets"]
        src = r["source"]
        require(
            isinstance(assets, list)
            and assets
            and all(isinstance(a, str) and a for a in assets)
            and len(set(assets)) == len(assets),
            "roster",
        )
        require(
            isinstance(src, dict)
            and isinstance(src["provider"], str)
            and src["provider"]
            and src["granularity"] in ("trade", "same_price_same_side_aggregate")
            and src["quote_currency"] in ("USD", "USDT", "USDC")
            and src["side_format"] in ("signed", "buyer_maker")
            and isinstance(src["columns"], dict),
            "source",
        )
        cols = src["columns"]
        required_cols = {
            "event_time_ms",
            "event_order",
            "aggressor",
            "price",
            "quantity",
        }
        require(
            set(src)
            == {
                "provider",
                "granularity",
                "quote_currency",
                "side_format",
                "columns",
                "instruments",
            }
            and required_cols <= set(cols) <= required_cols | {"instrument"}
            and all(isinstance(v, str) and v for v in cols.values())
            and len(set(cols.values())) == len(cols)
            and isinstance(src["instruments"], list)
            and src["instruments"],
            "source schema",
        )
        instruments = set()
        for asset in src["instruments"]:
            require(
                isinstance(asset, dict)
                and set(asset)
                == {"instrument", "sequence", "base_multiplier", "files"},
                "source instrument fields",
            )
            name = asset["instrument"]
            require(
                isinstance(name, str) and name not in instruments, "source identity"
            )
            instruments.add(name)
            require(
                asset["sequence"] in ("contiguous", "monotone", "timestamp_tiebreak")
                and type(asset["base_multiplier"]) in (int, float)
                and 0 < asset["base_multiplier"] < math.inf,
                "source units/order",
            )
            require(
                isinstance(asset["files"], list)
                and asset["files"]
                and all(
                    _hash(f["sha256"])
                    and type(f["rows"]) is int
                    and f["rows"] > 0
                    and isinstance(f["file"], str)
                    for f in asset["files"]
                ),
                "partition identity",
            )
        require(set(assets) <= instruments, "roster absent from dataset")
        split = r["split"]
        require(
            set(split)
            == {
                "method",
                "validation_start_ms",
                "train_union",
                "validation_union",
                "cutoff_censored",
                "endpoint",
            }
            and set(split["cutoff_censored"]) == {"long", "short"}
            and all(
                type(x) is int and x >= 0 for x in split["cutoff_censored"].values()
            )
            and all(type(split[k]) is int for k in ("train_union", "validation_union"))
            and split["endpoint"] == "strictly before cutoff per task"
            and r["split_id"] == _identity([r["dataset_sha256"], cfg, split])
            and split["method"] == "chronological"
            and type(split["validation_start_ms"]) is int
            and split["train_union"] > 0
            and split["validation_union"] > 0,
            "chronological membership",
        )
        settings = r["training_settings"]
        require(
            set(settings)
            == {
                "epochs",
                "batch_size",
                "seed",
                "peak_lr",
                "end_lr",
                "weight_decay",
                "eps",
                "warmup_fraction",
                "betas",
            }
            and all(
                type(settings[k]) is int and settings[k] > 0
                for k in ("epochs", "batch_size")
            )
            and type(settings["seed"]) is int
            and settings["seed"] >= 0
            and settings["betas"] == [0.9, 0.999]
            and settings["peak_lr"] == 3e-4
            and settings["end_lr"] == 3e-5
            and settings["weight_decay"] == 0.01
            and settings["eps"] == 1e-8
            and settings["warmup_fraction"] == 0.05,
            "training recipe",
        )
        require(
            isinstance(r["training_runtime"], dict)
            and "torch" in r["training_runtime"]
            and isinstance(r["code_sha256"], dict)
            and r["code_sha256"]
            and all(_hash(v) for v in r["code_sha256"].values()),
            "runtime/source",
        )
    unsigned = [{k: v for k, v in r.items() if k != "model_id"} for r in records]
    require("custom-" + _identity(unsigned)[:24] == release, "release content identity")
