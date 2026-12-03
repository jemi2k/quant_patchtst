"""Chronological, task-masked training on indexed custom DIB closes."""

from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
import platform

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from safetensors.numpy import save_file
from safetensors.torch import save_file as save_weights

from .common import digest, identity, read, ref

HEADS = ("long", "short")


def boundary(value):
    if (
        not isinstance(value, (str, int))
        or isinstance(value, bool)
        or isinstance(value, int)
        and value < 0
    ):
        raise ValueError(
            "use a UTC millisecond boundary or a timezone-qualified timestamp"
        )
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    d = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if d.utcoffset() is None or d.microsecond % 1000:
        raise ValueError(
            "validation_start requires an explicit timezone and ms precision"
        )
    delta = d - datetime(1970, 1, 1, tzinfo=timezone.utc)
    return (delta.days * 86400 + delta.seconds) * 1000 + delta.microseconds // 1000


def cohorts(table, cut):
    before = pc.less(table["decision_time"], cut)
    dev, valid = table.filter(before), table.filter(pc.invert(before))
    censored = {}
    for h in HEADS:
        active = pc.and_(
            dev[h + "_valid"], pc.fill_null(pc.less(dev[h + "_end_time"], cut), False)
        )
        censored[h] = sum(dev[h + "_valid"].to_pylist()) - sum(active.to_pylist())
        dev = dev.set_column(
            dev.schema.get_field_index(h + "_valid"), h + "_valid", active
        )
        for suffix in ("_label", "_end_ordinal", "_end_time", "_end_bar_index"):
            k = h + suffix
            dev = dev.set_column(
                dev.schema.get_field_index(k),
                k,
                pc.if_else(active, dev[k], pa.scalar(None, dev[k].type)),
            )

    def eligible(t):
        return t.filter(
            pc.and_(
                pc.is_valid(t["history_start_bar_index"]),
                pc.or_(t["long_valid"], t["short_valid"]),
            )
        )

    return eligible(dev), eligible(valid), censored


class Indexed:
    def __init__(self, union, closes, tasks, training):
        self.tasks = tasks
        self.closes = closes
        self.union_size = len(union)
        mask = np.column_stack([union[h + "_valid"].to_numpy() for h in tasks])
        self.union_positions = np.flatnonzero(mask.any(axis=1))
        self.table = union.take(pa.array(self.union_positions))
        self.mask = mask[self.union_positions]
        self.y = np.column_stack(
            [self.table[h + "_label"].to_numpy().astype("float32") for h in tasks]
        )
        self.last = self.table["decision_bar_index"].to_numpy()
        self.assets, self.codes = np.unique(
            self.table["asset"].to_numpy(), return_inverse=True
        )
        self.codes = self.codes.reshape(-1)
        self.weights = (
            ref("training.weighting").fold_weights(self.table, tasks)
            if training
            else None
        )

    def __len__(self):
        return len(self.table)

    def inputs(self, indices):
        result = np.empty((len(indices), 96, 1), np.float32)
        codes = self.codes[indices]
        last = self.last[indices]
        for code in np.unique(codes):
            at = codes == code
            result[at, :, 0] = self.closes[self.assets[code]][
                last[at, None] + np.arange(-95, 1)
            ]
        return torch.from_numpy(result)

    def batch(self, indices):
        return (
            self.inputs(indices),
            *(
                torch.from_numpy(a[indices])
                for a in (self.y, self.mask, self.weights.weights)
            ),
        )


def load_dataset(path, cfg):
    path = Path(path)
    key = digest(path / "dataset.json")
    if key != (path / "dataset.sha256").read_text().strip():
        raise ValueError("dataset manifest checksum mismatch")
    manifest = read(path / "dataset.json")
    closes = {}
    tables = []
    for s in manifest["streams"]:
        if s["dib_config"] != cfg:
            continue
        asset = s["asset"]
        if asset in closes:
            raise ValueError("multiple generations in stream")
        prefix = Path(asset) / cfg

        def artifact(name):
            rel = prefix / name
            f = (path / rel).resolve(strict=True)
            if (
                not f.is_relative_to(path.resolve())
                or digest(f) != manifest["files"][str(rel)]
            ):
                raise ValueError("prepared artifact mismatch")
            return f

        bars = pq.ParquetFile(artifact("bars.parquet")).read(
            columns=["close_time", "close"]
        )
        t = pq.ParquetFile(artifact("labels.parquet")).read()
        indices = t["decision_bar_index"].to_numpy()
        times = bars["close_time"].to_numpy()
        beginnings = t["history_start_bar_index"].to_numpy()
        clean = np.isfinite(beginnings)
        if not (
            np.array_equal(indices, np.arange(95, len(bars)))
            and np.array_equal(times[indices], t["decision_time"].to_numpy())
            and np.array_equal(beginnings[clean], indices[clean] - 95)
            and np.array_equal(
                times[indices[clean] - 95], t["history_start_time"].to_numpy()[clean]
            )
            and all(
                set(t[k].unique().to_pylist()) <= {s[k]}
                for k in ("asset", "dib_config", "generation")
            )
        ):
            raise ValueError("sample index or stream identity mismatch")
        closes[asset] = np.log(bars["close"].to_numpy().astype(np.float64)).astype(
            np.float32
        )
        tables.append(t)
    if not tables:
        raise ValueError("DIB configuration absent from prepared dataset")
    return manifest, key, closes, pa.concat_tables(tables)


def fit_and_score(
    eng,
    folder,
    cond,
    cfg,
    split_id,
    trainset,
    testset,
    fit_id,
    device,
    settings,
    assets,
):
    tasks = eng.MODELS[cond].tasks
    dev = torch.device(device)
    model, logs = eng.run_fit(
        folder,
        cond,
        cfg,
        split_id,
        trainset,
        identity=fit_id,
        device=device,
        settings=settings,
    )
    model.eval()
    with torch.inference_mode():
        pred = np.concatenate(
            [
                model(testset.inputs(np.arange(i, min(i + 256, len(testset)))).to(dev))
                .cpu()
                .numpy()
                for i in range(0, len(testset), 256)
            ]
        )
    if not np.isfinite(pred).all():
        raise ValueError("nonfinite validation logits")
    view = testset.table.select(
        [
            "asset",
            "generation",
            "dib_config",
            "decision_bar_index",
            "decision_time",
            *[h + s for h in tasks for s in ("_label", "_valid", "_end_time")],
        ]
    )
    for j, h in enumerate(tasks):
        view = view.append_column(h + "_logit", pa.array(pred[:, j]))
    pq.write_table(view, folder / "validation.parquet")
    metrics = ref("training.predictions")._metrics(view, tasks, assets)
    eng._save_json(folder / "metrics.json", metrics)
    return model


def _train(
    dataset,
    dib_config,
    conditions,
    validation_start,
    output,
    *,
    device="cpu",
    epochs=12,
    batch_size=256,
    seed=2026,
):
    """Fit the named conditions; rerun the identical command to recover at an epoch boundary."""
    eng = ref("training.engine")
    cfg = dib_config
    conditions = tuple(conditions)
    if (
        not conditions
        or len(set(conditions)) != len(conditions)
        or not set(conditions) <= set(eng.MODELS)
    ):
        raise ValueError("unsupported or repeated training condition")
    if (
        any(type(v) != int or v < 1 for v in (epochs, batch_size))
        or type(seed) != int
        or not 0 <= seed < 2**63
    ):
        raise ValueError("invalid training settings")
    dev = torch.device(device)
    if dev.type not in ("cpu", "cuda") or (
        dev.type == "cuda"
        and (
            not torch.cuda.is_available()
            or (dev.index is not None and dev.index >= torch.cuda.device_count())
        )
    ):
        raise ValueError("unavailable training device")
    settings = replace(eng.Settings(), epochs=epochs, batch_size=batch_size, seed=seed)
    cut = boundary(validation_start)
    m, key, closes, t = load_dataset(dataset, cfg)
    before, after, censored = cohorts(t, cut)
    if not len(before) or not len(after):
        raise ValueError(
            f"no eligible train or validation decisions: {len(before)}/{len(after)}"
        )
    split = dict(
        method="chronological",
        validation_start_ms=cut,
        train_union=len(before),
        validation_union=len(after),
        cutoff_censored=censored,
        endpoint="strictly before cutoff per task",
    )
    root = Path(output).resolve()
    sources = [
        dict(
            instrument=a,
            files=v["files"],
            sequence=m["spec"]["instruments"][a]["sequence"],
            base_multiplier=m["spec"]["instruments"][a].get("base_multiplier", 1),
        )
        for a, v in sorted(m["sources"].items())
    ]
    spec = dict(
        dataset_sha256=key,
        dib_config=cfg,
        conditions=list(conditions),
        split=split,
        split_id=identity([key, cfg, split]),
        settings=asdict(settings),
        device=str(dev),
        runtime=dict(
            torch=str(torch.__version__),
            numpy=np.__version__,
            python=platform.python_version(),
            cuda=torch.version.cuda,
            device_name=torch.cuda.get_device_name(dev)
            if dev.type == "cuda"
            else "cpu",
            pyarrow=pa.__version__,
            threads=torch.get_num_threads(),
        ),
        source=dict(
            columns=m["spec"]["columns"],
            side_format=m["spec"]["side_format"],
            provider=m["spec"]["provider"],
            quote_currency=m["spec"]["quote_currency"],
            granularity=m["spec"]["granularity"],
            instruments=sources,
        ),
    )
    # Bind resume to the numerical engine, data adapter, architecture and objective.
    spec["code_sha256"] = {
        name: digest(ref(name).__file__)
        for name in (
            "training.engine",
            "training.weighting",
            "models.PatchTST",
            "configs",
            "train_step",
            "layers.Embed",
            "layers.RevIN",
            "layers.SelfAttention_Family",
            "layers.Transformer_EncDec",
        )
    }
    spec["adapter_sha256"] = digest(__file__)
    root.mkdir(parents=True, exist_ok=True)
    if (root / "run.json").exists():
        if identity(read(root / "run.json")) != identity(spec):
            raise ValueError("run identity differs; use a new directory")
    elif any(p.name != ".lock" for p in root.iterdir()):
        raise FileExistsError("refusing unrelated or incomplete output directory")
    else:
        eng._save_json(root / "run.json", spec)
    if (root / "completion.json").exists():
        done = read(root / "completion.json")
        if (
            done["status"] != "PASS"
            or done["run_sha256"] != digest(root / "run.json")
            or [r["condition"] for r in done["models"]] != list(conditions)
        ):
            raise ValueError("invalid run completion receipt")
        for record in done["models"]:
            for name, sha in record["files"].items():
                if digest(root / record["condition"] / name) != sha:
                    raise ValueError("completed run artifact mismatch: " + name)
        return root
    records = []
    for cond in conditions:
        tasks = eng.MODELS[cond].tasks
        trainset = Indexed(before, closes, tasks, True)
        testset = Indexed(after, closes, tasks, False)
        if not np.all(trainset.mask.any(axis=0)):
            raise ValueError(f"missing training events for a requested task in {cond}")
        if not len(testset):
            raise ValueError(f"no validation decisions for {cond}")
        folder = root / cond
        fit_id = identity([spec, cond])
        model = fit_and_score(
            eng,
            folder,
            cond,
            cfg,
            spec["split_id"],
            trainset,
            testset,
            fit_id,
            device,
            settings,
            sorted(closes),
        )
        # Numeric parity reference on training windows, evaluated on CPU for portable export.
        selected = []
        for code in range(len(trainset.assets)):
            rows = np.flatnonzero(trainset.codes == code)
            selected.extend(
                rows[np.linspace(0, len(rows) - 1, min(4, len(rows)), dtype=int)]
            )
        probe = trainset.inputs(np.asarray(selected))
        device_probe = probe.to(dev)
        with torch.inference_mode():
            training_logits = model(device_probe).cpu().numpy()
        # Only the trusted local trainer handles its optimizer/RNG pickle. External
        # catalog consumers and the exporter read tensor-only files.
        checkpoint = torch.load(
            folder / "last.pt", weights_only=False, map_location="cpu"
        )
        if checkpoint["epoch"] != epochs or checkpoint["spec"]["identity"] != fit_id:
            raise ValueError("final checkpoint does not match the retained epoch")
        restored = eng.MODELS[cond](eng.Config()).float().to(dev).eval()
        restored.load_state_dict(checkpoint["model"], strict=True)
        if eng._tensor_digest(model) != eng._tensor_digest(restored):
            raise ValueError("final checkpoint does not reproduce trained tensors")
        with torch.inference_mode():
            np.testing.assert_array_equal(
                restored(device_probe).cpu().numpy(), training_logits
            )
            z = restored.cpu()(probe).numpy()
            np.testing.assert_allclose(z, training_logits, atol=2e-4, rtol=2e-5)
        save_weights(restored.state_dict(), str(folder / "final.safetensors"))
        save_file(
            {"input": probe.numpy(), "logits": z}, str(folder / "probe.safetensors")
        )
        records.append(
            dict(
                condition=cond,
                fit_id=fit_id,
                train_rows=len(trainset),
                validation_rows=len(testset),
                training_assets=list(trainset.weights.assets),
                files={
                    f: digest(folder / f)
                    for f in (
                        "last.pt",
                        "epochs.json",
                        "initialization.json",
                        "metrics.json",
                        "validation.parquet",
                        "probe.safetensors",
                        "final.safetensors",
                    )
                },
            )
        )
    eng._save_json(
        root / "completion.json",
        dict(status="PASS", run_sha256=digest(root / "run.json"), models=records),
    )
    return root


def train(
    dataset,
    dib_config,
    conditions,
    validation_start,
    output,
    *,
    device="cpu",
    epochs=12,
    batch_size=256,
    seed=2026,
):
    """Train on pre-cutoff decisions. Repeat identical arguments to resume a local run."""
    root = Path(output).resolve()
    if (
        root.exists()
        and not (root / "run.json").exists()
        and any(p.name != ".lock" for p in root.iterdir())
    ):
        raise FileExistsError("choose a new custom training directory")
    with ref("training.engine")._fit_lock(root):
        return _train(
            dataset,
            dib_config,
            conditions,
            validation_start,
            root,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            seed=seed,
        )
