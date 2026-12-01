# PatchTST model conditions

Each batch row is one asset's own window of 96 consecutive completed DIB
log-closes, oldest first. Instantiate one model per research condition and DIB
configuration. Assets share its parameters. Repeated assets, different decision
times, unequal listing histories, and any batch size are supported; there is no
cross-asset axis. The caller supplies chronological windows and selects the
correct label column for each task.

| Model in `models.PatchTST` | `model.tasks` / logit columns |
| --- | --- |
| `SharedDualHeadPatchTST` (also `Model`) | Long, Short |
| `LongOnlyPatchTST` | Long |
| `ShortOnlyPatchTST` | Short |

`model(windows)` takes `[B,96,1]` and returns raw logits of shape `[B,T]`,
where `T = len(model.tasks)`. Use sigmoid on each logit for inference.
For evaluation, `model.eval()` and `model.forward_with_keys(windows, keys)`
under `torch.no_grad()` retain the caller's ordered `SampleKey(asset,
dib_config, bar_index)` identities alongside the logits. These keys refer to
the experiment's frozen DIB generations. They never enter the encoder.

`train_step(model, optimizer, windows, targets, weights, valid_mask=mask)`
uses targets and optional boolean masks of shape `[B,T]` in task order.
Weights are per row (`[B]`) or per row and task (`[B,T]`). Use a separate
optimizer over each model's parameters. Each task's BCE is averaged over
its valid positive-weight targets, normalized by their weight sum. Two
active tasks use PCGrad over the full backbone. A sole active task supplies
its ordinary gradient. A missing task returns a loss of `None`; when both
are missing there is no optimizer step. The reported `total` is for logging.

Synthetic checks: `python -m unittest -v test_patchtst test_train_step`.
To exercise one Adam step on each default model, run `python smoke_test.py`.
