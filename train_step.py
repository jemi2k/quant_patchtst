"""Weighted binary classification for single-task and shared dual-head PatchTST."""

import torch
import torch.nn.functional as F


def _active_targets(x, y, weights, valid_mask, tasks):
    shape = (x.shape[0], len(tasks))
    if y.shape != shape:
        raise ValueError(f"targets must have shape {shape}, in model.tasks order")
    if weights.shape == (x.shape[0],):
        weights = weights.unsqueeze(1).expand(shape)
    elif weights.shape != shape:
        raise ValueError(f"weights must have shape [batch] or {shape}")
    if valid_mask is None:
        valid_mask = torch.ones_like(y, dtype=torch.bool)
    elif valid_mask.shape != shape or valid_mask.dtype != torch.bool:
        raise ValueError(f"valid_mask must be a boolean tensor of shape {shape}")
    if any(tensor.device != x.device for tensor in (y, weights, valid_mask)):
        raise ValueError("inputs, targets, weights and mask must share a device")
    valid_weights = weights[valid_mask]
    if not torch.all(torch.isfinite(valid_weights) & (valid_weights >= 0)):
        raise ValueError("weights for valid targets must be finite and nonnegative")
    active = valid_mask & (weights > 0)
    active_labels = y[active]
    if not torch.all((active_labels == 0) | (active_labels == 1)):
        raise ValueError("active targets must be binary (0 or 1)")
    return weights.detach(), active


def _pcgrad_sum(first, second, telemetry=None):
    """Project conflicting gradients using a single dot product over the backbone."""
    if not first:
        return ()
    first_vector = torch.cat([grad.reshape(-1) for grad in first])
    second_vector = torch.cat([grad.reshape(-1) for grad in second])
    if first_vector.dtype in (torch.float16, torch.bfloat16):
        first_vector, second_vector = first_vector.float(), second_vector.float()
    dot = torch.dot(first_vector, second_vector)
    if telemetry is not None:
        first_sq = torch.dot(first_vector, first_vector)
        second_sq = torch.dot(second_vector, second_vector)
        telemetry["pcgrad_dots"] = torch.stack((dot, first_sq, second_sq)).detach()
    if dot < 0:
        first_scale = 1 - dot / (first_sq if telemetry is not None else torch.dot(first_vector, first_vector))
        second_scale = 1 - dot / (second_sq if telemetry is not None else torch.dot(second_vector, second_vector))
        return tuple(first_scale * left + second_scale * right
                     for left, right in zip(first, second))
    return tuple(left + right for left, right in zip(first, second))


def _step(model, optimizer, x, y, u_t, valid_mask, criterion, telemetry=None):
    tasks = tuple(model.tasks)
    if tasks not in (("long",), ("short",), ("long", "short")):
        raise ValueError(f"unsupported task layout: {tasks}")
    weights, active = _active_targets(x, y, u_t, valid_mask, tasks)
    summary = dict.fromkeys((*tasks, "total"))
    columns = active.any(dim=0).nonzero(as_tuple=True)[0].tolist()
    optimizer.zero_grad(set_to_none=True)
    if not columns:
        return summary

    logits = model(x)
    if logits.shape != y.shape:
        raise ValueError("model logits and targets must have the same [batch, tasks] shape")
    shared = [param for param in model.backbone.parameters() if param.requires_grad]
    shared_grads = []
    if telemetry is not None:
        telemetry["coefficients"] = torch.zeros_like(logits)
        telemetry["loss_contributions"] = torch.zeros_like(logits)
    for column in columns:
        task = tasks[column]
        keep = active[:, column]
        scores = logits[keep, column]
        targets = y[keep, column].to(scores.dtype)
        losses = criterion(scores, targets)
        if losses.shape != scores.shape:
            raise ValueError("weighted BCE requires an unreduced loss per observation")
        task_weights = weights[keep, column]
        task_weights = task_weights / task_weights.max()
        denominator = task_weights.sum()
        loss = (losses * task_weights).sum() / denominator
        if telemetry is not None:
            with torch.no_grad():
                telemetry["coefficients"][keep, column] = task_weights / denominator
                telemetry["loss_contributions"][keep, column] = losses * task_weights / denominator
        head = [param for param in model.heads[task].parameters() if param.requires_grad]
        grads = torch.autograd.grad(loss, shared + head, retain_graph=column != columns[-1])
        shared_grads.append(grads[:len(shared)])
        for param, grad in zip(head, grads[len(shared):]):
            param.grad = grad
        summary[task] = loss.detach().item()

    combined = (shared_grads[0] if len(shared_grads) == 1 else _pcgrad_sum(*shared_grads, telemetry=telemetry))
    for param, grad in zip(shared, combined):
        param.grad = grad
    if telemetry is not None:
        all_grads = [p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None]
        telemetry["gradient_norm"] = torch.linalg.vector_norm(torch.cat(all_grads)).item()
        from math import isfinite
        if (not isfinite(telemetry["gradient_norm"]) or any(not isfinite(summary[tasks[i]]) for i in columns)
                or ("pcgrad_dots" in telemetry and not torch.isfinite(telemetry["pcgrad_dots"]).all())):
            raise FloatingPointError("non-finite task loss or gradients before optimizer update")
    optimizer.step()
    summary["total"] = sum(summary[tasks[column]] for column in columns)
    return summary


def train_step(model, optimizer, x, y, u_t, *, valid_mask=None, telemetry=None):
    """Take one optimizer step using the tasks and columns declared by the model.

    x contains one asset window per row. y is [batch, tasks], even for a
    single task; u_t is [batch] or [batch, tasks]. valid_mask, if provided,
    is boolean [batch, tasks]. Masked and zero-weight targets may be NaN.
    Each active loss is weighted BCE divided by its own positive weight sum.
    Dual-task updates use two-task PCGrad over the entire shared backbone;
    one active task uses its ordinary gradient. Inactive heads get no update.
    Returns each model task's loss and their sum under 'total'. An inactive
    task's loss is None; an all-inactive batch skips the step and total is None.
    """
    return _step(model, optimizer, x, y, u_t, valid_mask,
                 lambda logits, targets: F.binary_cross_entropy_with_logits(
                     logits, targets, reduction="none"), telemetry)


def pcgrad_train_step(model, optimizer, x, y, u_t, criterion=None, *, valid_mask=None):
    """Explicit dual-task entry point; accepts the same shapes as train_step."""
    if tuple(model.tasks) != ("long", "short"):
        raise ValueError("pcgrad_train_step requires a shared dual-head model")
    if criterion is None:
        return train_step(model, optimizer, x, y, u_t, valid_mask=valid_mask)
    return _step(model, optimizer, x, y, u_t, valid_mask, criterion)
