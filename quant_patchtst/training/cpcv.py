"""Optional development-only CPCV on custom indexed samples."""

from dataclasses import asdict, replace
from pathlib import Path
import platform

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from .common import digest, identity, read, ref
from .fit import Indexed, boundary, cohorts, fit_and_score, load_dataset


def cross_validate(
    dataset,
    dib_config,
    condition,
    development_end,
    output,
    *,
    device="cpu",
    epochs=12,
    batch_size=256,
    seed=2026,
):
    """Evaluate one condition on 28 purged fold pairs before an exclusive UTC cutoff."""
    engine, design = ref("training.engine"), ref("data_engine.cpcv_split")
    design.validate_design()
    if condition not in engine.MODELS:
        raise ValueError("unknown model condition")
    dev = torch.device(device)
    if (
        dev.type not in ("cpu", "cuda")
        or dev.type == "cuda"
        and (
            not torch.cuda.is_available()
            or dev.index is not None
            and dev.index >= torch.cuda.device_count()
        )
    ):
        raise ValueError("unavailable training device")
    if (
        any(type(v) != int or v < 1 for v in (epochs, batch_size))
        or type(seed) != int
        or not 0 <= seed < 2**63
    ):
        raise ValueError("invalid training settings")
    tasks = engine.MODELS[condition].tasks
    manifest, key, closes, all_rows = load_dataset(dataset, dib_config)
    cut = boundary(development_end)
    rows, _, censored = cohorts(all_rows, cut)
    start = min(s["first_ms"] for s in manifest["sources"].values())
    edges = design.calendar_edges(start, cut)
    tables = {}
    streams = {}
    for asset in closes:
        t = rows.filter(pc.equal(rows["asset"], asset))
        tables[asset] = t
        times = pq.ParquetFile(
            Path(dataset) / asset / dib_config / "bars.parquet"
        ).read(columns=["close_time"])
        streams[asset] = design.prepare_stream(
            times["close_time"].to_numpy(),
            t["decision_bar_index"].to_numpy(),
            *(t[h + "_valid"].to_numpy() for h in ("long", "short")),
            *(
                pc.fill_null(t[h + "_end_time"], 0).to_numpy()
                for h in ("long", "short")
            ),
            edges,
            dib_config=dib_config,
        )
    settings = replace(
        engine.Settings(), epochs=epochs, batch_size=batch_size, seed=seed
    )
    root = Path(output).resolve()
    if (
        root.exists()
        and not (root / "protocol.json").exists()
        and any(p.name != ".lock" for p in root.iterdir())
    ):
        raise FileExistsError("choose a new CPCV directory")
    with engine._fit_lock(root):
        protocol = dict(
            dataset_sha256=key,
            config=dib_config,
            condition=condition,
            edges_ms=edges.tolist(),
            paths=design.PATHS,
            cutoff_censored=censored,
            settings=asdict(settings),
            device=str(dev),
            torch_version=str(torch.__version__),
            python=platform.python_version(),
            threads=torch.get_num_threads(),
            code={
                n: digest(ref(n).__file__)
                for n in (
                    "data_engine.cpcv_split",
                    "training.engine",
                    "training.weighting",
                    "training.predictions",
                    "train_step",
                    "models.PatchTST",
                    "configs",
                    "layers.Embed",
                    "layers.RevIN",
                    "layers.Transformer_EncDec",
                    "layers.SelfAttention_Family",
                )
            },
            adapter=digest(__file__),
            index_code=digest(Path(__file__).with_name("fit.py")),
        )
        protocol_id = identity(protocol)
        if (root / "protocol.json").exists() and identity(
            read(root / "protocol.json")
        ) != protocol_id:
            raise ValueError("CPCV settings differ; use a new directory")
        engine._save_json(root / "protocol.json", protocol)
        folds = {}
        files = {}
        for pair in design.SPLITS:
            name = "G%d-G%d" % pair
            masks = design.split_masks(streams, pair)

            def select(field):
                return pa.concat_tables(
                    [t.filter(getattr(masks[a], field)) for a, t in tables.items()]
                )

            before, after = select("train"), select("test")
            report = dict(
                train_union=len(before),
                test_union=len(after),
                purged=sum(int(m.purged.sum()) for m in masks.values()),
                embargoed=sum(int(m.embargoed.sum()) for m in masks.values()),
            )
            folds[name] = report
            if not any(pc.any(after[h + "_valid"]).as_py() for h in tasks):
                report["status"] = "empty_test"
                continue
            if not all(pc.any(before[h + "_valid"]).as_py() for h in tasks):
                report["status"] = "insufficient_training"
                continue
            trainset = Indexed(before, closes, tasks, True)
            testset = Indexed(after, closes, tasks, False)
            split_id = identity([key, dib_config, edges.tolist(), pair])
            fit_and_score(
                engine,
                root / name,
                condition,
                dib_config,
                split_id,
                trainset,
                testset,
                identity([protocol_id, pair]),
                device,
                settings,
                sorted(closes),
            )
            files[pair] = root / name / "validation.parquet"
            report.update(
                status="PASS",
                train_rows=len(trainset),
                test_rows=len(testset),
                prediction_sha256=digest(files[pair]),
            )
        wanted = Indexed(rows, closes, tasks, False).table.select(
            ["asset", "decision_bar_index"]
        )
        order = [("asset", "ascending"), ("decision_bar_index", "ascending")]
        wanted = wanted.sort_by(order)
        paths = {}
        for i, pairs in enumerate(design.PATHS, 1):
            path_name = f"P{i}"
            parts = [pq.ParquetFile(files[p]).read() for p in pairs if p in files]
            if not parts or any(
                folds["G%d-G%d" % p]["status"] == "insufficient_training" for p in pairs
            ):
                paths[path_name] = {"status": "non_estimable"}
                continue
            path = pa.concat_tables(parts).sort_by(
                [("decision_time", "ascending"), *order]
            )
            if not path.select(wanted.column_names).sort_by(order).equals(wanted):
                raise ValueError(
                    "path does not contain every expected sample exactly once"
                )
            metrics = ref("training.predictions")._metrics(path, tasks, sorted(closes))
            target = root / (path_name + ".parquet")
            pq.write_table(path, target)
            paths[path_name] = dict(
                status="PASS", rows=len(path), metrics=metrics, sha256=digest(target)
            )
        engine._save_json(
            root / "cv.json",
            dict(protocol_sha256=protocol_id, folds=folds, paths=paths),
        )
    return root
