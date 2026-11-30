"""Deterministic epoch runner for the three binary PatchTST research conditions."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
from time import perf_counter

import numpy as np
import torch

from configs import Config
from models.PatchTST import LongOnlyPatchTST, SharedDualHeadPatchTST, ShortOnlyPatchTST
from train_step import train_step
from training.weighting import EpochWeightAudit


MODELS = {"shared": SharedDualHeadPatchTST, "long": LongOnlyPatchTST, "short": ShortOnlyPatchTST}


@dataclass(frozen=True)
class Settings:
    epochs: int = 12
    batch_size: int = 256
    peak_lr: float = 3e-4
    end_lr: float = 3e-5
    warmup_fraction: float = 0.05
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    eps: float = 1e-8
    seed: int = 2026


def derived_seed(seed, *parts):
    value = json.dumps([int(seed), *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big") % (2**63 - 1)


def deterministic_runtime():
    # cuBLAS reads this when its CUDA handle is first created.
    workspace = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if workspace not in (":4096:8", ":16:8"):
        raise ValueError("CUBLAS_WORKSPACE_CONFIG must specify a deterministic CUDA workspace")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def _tensor_digest(module):
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        data = tensor.detach().cpu().contiguous().numpy()
        digest.update(json.dumps((name, data.dtype.str, data.shape)).encode())
        digest.update(data.tobytes())
    return digest.hexdigest()


def initialize_model(condition, config_name, split_id, architecture=None, *, seed=2026):
    """Build a fresh CPU model with paired, named backbone and head initializations."""
    model_seed = derived_seed(seed, config_name, split_id, "backbone")
    _seed_all(model_seed)
    model = MODELS[condition](architecture or Config()).float()
    head_seeds = {}
    for task, head in model.heads.items():
        head_seeds[task] = derived_seed(seed, config_name, split_id, "head", task)
        _seed_all(head_seeds[task])
        head.reset_parameters()
    runtime_seed = derived_seed(seed, config_name, split_id, "dropout")
    _seed_all(runtime_seed)
    provenance = dict(backbone_seed=model_seed, head_seeds=head_seeds, dropout_seed=runtime_seed,
                      backbone_sha256=_tensor_digest(model.backbone),
                      head_sha256={task: _tensor_digest(head) for task, head in model.heads.items()})
    return model, provenance


def _optimizer(model, settings):
    decay = {id(module.weight) for module in model.modules()
             if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d))}
    matrices = [p for p in model.parameters() if id(p) in decay]
    others = [p for p in model.parameters() if id(p) not in decay]
    return torch.optim.AdamW([dict(params=matrices, weight_decay=settings.weight_decay),
                              dict(params=others, weight_decay=0.)],
                             lr=settings.peak_lr, betas=settings.betas, eps=settings.eps,
                             foreach=True)


class UpdateSchedule:
    """LR for the 1-indexed update being applied; final update reaches end_lr."""

    def __init__(self, optimizer, total, settings):
        self.optimizer = optimizer
        self.total = int(total)
        self.settings = settings
        self.warm = max(1, math.ceil(self.total * settings.warmup_fraction))
        self.completed = 0

    def next_lr(self):
        n = self.completed + 1
        if n > self.total:
            raise ValueError("schedule exhausted")
        if n <= self.warm:
            lr = self.settings.peak_lr * n / self.warm
        else:
            progress = (n - self.warm) / (self.total - self.warm)
            lr = self.settings.end_lr + 0.5 * (self.settings.peak_lr - self.settings.end_lr) * (
                1.0 + math.cos(math.pi * progress))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def state_dict(self):
        return dict(total=self.total, warm=self.warm, completed=self.completed)

    def load_state_dict(self, state):
        if (state["total"] != self.total or state["warm"] != self.warm
                or not 0 <= state["completed"] <= self.total):
            raise ValueError("checkpoint scheduler differs from run")
        self.completed = state["completed"]


def epoch_order(inverse, seed, config_name, split_id, epoch):
    """Shuffle once over union keys and take the subsequence for this condition."""
    generator = np.random.Generator(np.random.PCG64(derived_seed(seed, config_name, split_id, "shuffle", epoch)))
    mapped = inverse[generator.permutation(len(inverse))]
    return mapped[mapped >= 0]


def _inverse_union(data):
    positions = np.asarray(data.union_positions)
    if (positions.ndim != 1 or positions.dtype.kind not in "iu" or len(positions) != len(data)
            or np.any(positions < 0) or np.any(positions >= data.union_size)):
        raise ValueError("invalid fold union positions")
    result = np.full(data.union_size, -1, dtype=np.int64)
    result[positions] = np.arange(len(data), dtype=np.int64)
    if np.count_nonzero(result >= 0) != len(data):
        raise ValueError("duplicate fold union position")
    return result


def _rng_state(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if device.type == "cuda" else None)


def _restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def _atomic(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name, delete=False) as f:
        pending = Path(f.name)
        try:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            pending.unlink(missing_ok=True)
            raise
    try:
        os.replace(pending, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        pending.unlink(missing_ok=True)


def _save_json(path, obj):
    _atomic(path, lambda f: f.write((json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()))


@contextmanager
def _fit_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a+b") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another process has this fit open: {directory}") from exc
        yield


def _epoch(model, data, optimizer, schedule, order, device, settings, epoch):
    model.train()
    audit = EpochWeightAudit(data.weights)
    losses = {task: [] for task in model.tasks}
    gradient_norms, cosines = [], []
    conflict_count = zero_norm_pairs = 0
    first_lr = None
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start_event = torch.cuda.Event(enable_timing=True)
        stop_event = torch.cuda.Event(enable_timing=True)
        start_event.record(torch.cuda.current_stream(device))
    start = perf_counter()
    for offset in range(0, len(order), settings.batch_size):
        indices = order[offset:offset + settings.batch_size]
        x, y, valid, weight = data.batch(indices)
        x, y, valid, weight = (t.to(device) for t in (x, y, valid, weight))
        if (x.dtype != torch.float32 or weight.dtype != torch.float32 or y.dtype != torch.float32
                or valid.dtype != torch.bool):
            raise TypeError("expected FP32 model inputs, weights and targets, and boolean effective masks")
        lr = schedule.next_lr()
        if first_lr is None:
            first_lr = lr
        telemetry = {}
        values = train_step(model, optimizer, x, y, weight, valid_mask=valid, telemetry=telemetry)
        if values["total"] is None:
            raise ValueError("eligible training batch produced no optimizer update")
        schedule.completed += 1
        audit.add(indices, telemetry["coefficients"].cpu().numpy(), telemetry["loss_contributions"].cpu().numpy())
        gradient_norms.append(telemetry["gradient_norm"])
        for task in model.tasks:
            if values[task] is not None:
                losses[task].append(values[task])
        if "pcgrad_dots" in telemetry:
            dot, first_sq, second_sq = telemetry["pcgrad_dots"].tolist()
            if dot < 0:
                conflict_count += 1
            if first_sq > 0 and second_sq > 0:
                cosines.append(dot / (math.sqrt(first_sq) * math.sqrt(second_sq)))
            else:
                zero_norm_pairs += 1
    if cuda:
        stop_event.record(torch.cuda.current_stream(device))
        stop_event.synchronize()
    duration = perf_counter() - start
    with torch.no_grad():
        if not torch.isfinite(torch.cat([p.reshape(-1) for p in model.parameters()])).all():
            raise FloatingPointError("nonfinite parameters at epoch end")
    return dict(epoch=epoch, optimizer_updates=len(gradient_norms), cumulative_updates=schedule.completed,
                sample_visits=len(order), wall_seconds=duration,
                gpu_seconds=start_event.elapsed_time(stop_event)/1000 if cuda else None,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if cuda else None,
                samples_per_second=len(order)/duration, lr_first=first_lr, lr_last=lr,
                loss_by_task={t: {"updates": len(v), "mean": float(np.mean(v)) if v else None,
                                  "min": min(v, default=None), "max": max(v, default=None)}
                              for t, v in losses.items()},
                gradient_norm_mean=float(np.mean(gradient_norms)), gradient_norm_min=min(gradient_norms),
                gradient_norm_max=max(gradient_norms),
                pcgrad=dict(dual_updates=len(cosines)+zero_norm_pairs, conflicts=conflict_count,
                            zero_norm_pairs=zero_norm_pairs, mean_cosine=float(np.mean(cosines)) if cosines else None,
                            min_cosine=min(cosines, default=None), max_cosine=max(cosines, default=None)),
                asset_weight_audit=audit.finish())


def run_fit(directory, condition, config_name, split_id, data, *, identity, device="cuda",
            settings=Settings(), architecture=None, stop_after_epoch=None):
    """Train or resume exactly at the last completed epoch. The checkpoint is authoritative.

    The caller binds input checksums, condition, protocol, code and runtime in identity.
    stop_after_epoch is a testing interruption point and never changes the LR horizon.
    """
    directory = Path(directory)
    device = torch.device(device)
    deterministic_runtime()
    spec = dict(identity=identity, condition=condition, config=config_name, split=split_id,
                architecture=asdict(architecture or Config()), settings=asdict(settings), device=str(device),
                train_rows=len(data), union_rows=int(data.union_size))
    if not len(data) or not identity or settings.epochs < 1 or settings.batch_size < 1:
        raise ValueError("missing run identity or empty training schedule")
    model, initialization = initialize_model(condition, config_name, split_id, architecture, seed=settings.seed)
    if tuple(data.tasks) != model.tasks:
        raise ValueError("batch target order differs from model")
    model.to(device)
    optimizer = _optimizer(model, settings)
    inverse = _inverse_union(data)
    steps = math.ceil(len(data) / settings.batch_size)
    schedule = UpdateSchedule(optimizer, settings.epochs * steps, settings)
    end_epoch = settings.epochs if stop_after_epoch is None else int(stop_after_epoch)
    if not 0 <= end_epoch <= settings.epochs:
        raise ValueError("invalid stop epoch")
    with _fit_lock(directory):
        path = directory / "last.pt"
        logs = []
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=False)
            if saved["spec"] != spec or saved["initialization"] != initialization:
                raise ValueError("checkpoint identity or initialization differs from this run")
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            schedule.load_state_dict(saved["scheduler"])
            logs = saved["epochs"]
            if len(logs) != saved["epoch"] or schedule.completed != steps * len(logs):
                raise ValueError("checkpoint is not at a completed epoch boundary")
            _restore_rng(saved["rng"])
            del saved
            _save_json(directory / "epochs.json", logs)
        _save_json(directory / "initialization.json", initialization)
        for epoch in range(len(logs) + 1, end_epoch + 1):
            order = epoch_order(inverse, settings.seed, config_name, split_id, epoch)
            log = _epoch(model, data, optimizer, schedule, order, device, settings, epoch)
            log["order_sha256"] = hashlib.sha256(order.tobytes()).hexdigest()
            logs.append(log)
            payload = dict(spec=spec, initialization=initialization, epoch=epoch, epochs=logs,
                           model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=schedule.state_dict(),
                           rng=_rng_state(device))
            _atomic(path, lambda f: torch.save(payload, f))
            _save_json(directory / "epochs.json", logs)
            print(f"{config_name}/{split_id}/{condition} epoch {epoch}/{settings.epochs}: "
                  f"{len(order)} visits, {log['optimizer_updates']} updates, {log['wall_seconds']:.2f}s", flush=True)
    return model, logs
