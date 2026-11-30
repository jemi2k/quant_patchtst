"""Execute and validate a frozen primary fit using approved development memberships."""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import torch

from configs import Config
from data_engine.cpcv_split import SPLITS
from data_engine.label_source import _sha256
from training.data import FoldData
from training.engine import MODELS, run_fit
from training.predictions import verify_predictions, write_predictions
from training.qualify import MANIFEST_SHA, SETTINGS, _bytes, _freeze, _predict
from training.replay import _verify_epochs
from training.report import _check_epoch


def _identity(config, pair, condition, protocol_sha):
    if tuple(pair) not in SPLITS or condition not in MODELS:
        raise ValueError("unknown fit condition or split")
    fit = dict(dib_config=config, split=f"G{pair[0]}-G{pair[1]}", condition=condition,
               protocol_sha256=protocol_sha, manifest_sha256=MANIFEST_SHA)
    return dict(fit, fit_hash=hashlib.sha256(_bytes(fit)).hexdigest())


def _check_memberships(train, test, config, pair):
    bit = np.uint32(1 << SPLITS.index(tuple(pair)))
    for role, table in (("train", train), ("test", test)):
        if not len(table):
            raise ValueError(f"empty {role} membership")
        for field in ("group", "dib_config", "complete_window", role + "_splits", "long_valid", "short_valid"):
            if table[field].null_count:
                raise ValueError(f"missing {role} membership field: {field}")
        in_test_group = np.isin(table["group"].to_numpy(), pair)
        if (not np.all(in_test_group == (role == "test")) or
                not np.all((table[role + "_splits"].to_numpy() & bit) != 0) or
                not pc.all(pc.equal(table["dib_config"], config)).as_py() or
                not pc.all(table["complete_window"]).as_py() or
                not pc.all(pc.or_(table["long_valid"], table["short_valid"])).as_py()):
            raise ValueError(f"{role} membership differs from the requested split/configuration")


def _task_rows(table, tasks):
    return table if len(tasks) == 2 else table.filter(table[tasks[0] + "_valid"])


def _read(path):
    return json.loads(path.read_bytes())


def _completion(directory, fit, train_union, test_union, assets):
    if _read(directory / "fit.json") != fit:
        raise ValueError("fit identity differs from frozen protocol/sources")
    tasks = MODELS[fit["condition"]].tasks
    n = len(_task_rows(train_union, tasks))
    checkpoint_path = directory / "last.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    spec = dict(identity=fit["fit_hash"], condition=fit["condition"], config=fit["dib_config"],
                split=fit["split"], architecture=asdict(Config()), settings=asdict(SETTINGS),
                device="cuda", train_rows=n, union_rows=len(train_union))
    if checkpoint["spec"] != spec or checkpoint["initialization"] != _read(directory / "initialization.json"):
        raise ValueError("checkpoint configuration, training membership or initialization differs")
    logs = _read(directory / "epochs.json")
    visits, updates = _verify_epochs(checkpoint, logs, train_union, tasks, fit, asdict(SETTINGS))
    if checkpoint["scheduler"] != dict(total=updates, warm=max(1, math.ceil(updates * SETTINGS.warmup_fraction)),
                                       completed=updates):
        raise ValueError("checkpoint scheduler differs from the approved update schedule")
    for epoch in logs:
        _check_epoch(epoch, tasks, n)
    if not checkpoint["optimizer"]["state"] or not checkpoint["rng"]:
        raise ValueError("checkpoint lacks optimizer or deterministic recovery state")
    if not checkpoint["model"] or any(not torch.isfinite(value).all() for value in checkpoint["model"].values()):
        raise ValueError("checkpoint has missing or nonfinite model state")
    identity = dict(fit, checkpoint_sha256=_sha256(checkpoint_path))
    receipt = verify_predictions(directory / "oos", _task_rows(test_union, tasks), tasks,
                                 identity=identity, assets=sorted(assets))
    return dict(identity, status="PASS", training_updates=updates, sample_visits=visits,
                epochs_sha256=_sha256(directory / "epochs.json"),
                initialization_sha256=_sha256(directory / "initialization.json"), oos=receipt)


def verify_fit(directory, config, pair, condition, train_union, test_union, protocol_sha, *, assets):
    """Read-only revalidation, including original qualification fits in their original locations."""
    directory = Path(directory)
    fit = _identity(config, pair, condition, protocol_sha)
    _check_memberships(train_union, test_union, config, pair)
    complete = _completion(directory, fit, train_union, test_union, assets)
    if _read(directory / "completion.json") != complete:
        raise ValueError(f"completion receipt differs from verified artifacts: {directory}")
    return complete


def _train_and_predict(directory, fit, sources, train_union, test_union, on_train_data):
    from training.matrix_audit import observe_final_batches

    tasks = MODELS[fit["condition"]].tasks
    data = FoldData(sources, train_union, tasks, "cuda")
    if on_train_data is not None:
        on_train_data(data)
    with observe_final_batches(directory):
        model, _ = run_fit(directory, fit["condition"], fit["dib_config"], fit["split"], data, identity=fit["fit_hash"])
    del data
    test = FoldData(sources, test_union, tasks, "cuda", training=False)
    identity = dict(fit, checkpoint_sha256=_sha256(directory / "last.pt"))
    write_predictions(directory / "oos", _task_rows(test_union, tasks), tasks, _predict(model, test),
                      identity=identity, assets=sorted(sources))


def execute_fit(directory, config, pair, condition, sources, train_union, test_union, protocol_sha, *, on_train_data=None):
    """Resume via the qualified trainer and publish completion only after artifact verification.

    The matrix dispatcher serializes writers. on_train_data is an optional observational
    callback. It must leave FoldData, RNG state and the underlying training operations intact.
    """
    directory = Path(directory)
    if (directory / "completion.json").exists():
        return verify_fit(directory, config, pair, condition, train_union, test_union, protocol_sha, assets=sources)
    fit = _identity(config, pair, condition, protocol_sha)
    _check_memberships(train_union, test_union, config, pair)
    _freeze(directory / "fit.json", _bytes(fit))
    try:
        _train_and_predict(directory, fit, sources, train_union, test_union, on_train_data)
        complete = _completion(directory, fit, train_union, test_union, sources)
        _freeze(directory / "completion.json", _bytes(complete))
        return complete
    finally:
        torch.cuda.empty_cache()
