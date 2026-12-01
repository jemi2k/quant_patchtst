# Reading the six-fit qualification report

The qualification uses fixed5k and fixed28k at G1–G2, with independent Long, independent Short and shared dual-head PatchTST each trained through epoch twelve. The operational qualification checks finite losses and gradients, planned and observed weighting, complete shuffled passes, endpoint learning rate, paired initialization, checkpoint provenance and OOS key alignment. The macro AP, prevalence, log loss and Brier score are descriptive results from the final checkpoint.

## Execution and recovery

From the repository root, `/home/t9/anaconda3/envs/dpt_env/bin/python -B -m training.qualify` runs these six fits. The same command resumes an interrupted run from its most recent complete epoch. Each fit lives under `runs/qualification-v1/<configuration>/G1-G2/<condition>/`. The atomic `last.pt` contains the model, AdamW state, scheduler/update counter, random generator states and completed epoch diagnostics. The final checkpoint corresponds to epoch twelve. The fixed28k shared fit exercises a save and reload at the end of epoch one.

The runner binds model, training, data and dependency identities in `protocol.json` and preserves a copy of the fit code in `source/`. The input reader checks the generation's DIB bytes against the frozen digest and projects only close prices and timestamps strictly before the cutoff. All supervised labels, task masks and membership come from the pinned development catalog. During fitting, only the selected training rows enter event concurrency, loss calculations and gradient projection.

Each final checkpoint produces `oos/predictions.parquet` in evaluation mode. A separate verifier checks the full sample key, timestamp, mask and labels against the original development test membership, recalculates metrics and verifies file checksums. `completion.json` binds the outputs to their checkpoint. A failure has its own timestamped receipt. Future invocations retain valid completed work.

The reporting command consumes only the six fit directories and their frozen protocol. Once the six completion receipts exist, call `training.report.write_report(Path("runs/qualification-v1"))`. The function validates the receipts and creates `report/` inside the run. An identical existing report is reusable. Conflicting files produce an error.

| File | Contents |
|---|---|
| `REPORT.md` | Operational counts and timing by DIB, per-fit throughput and PCGrad counts, and equal-asset macro OOS scores |
| `summary.json` | Completion receipts, paths and hashes, per-configuration totals, paired OOS checks, matching backbone/head initialization hashes, recovery marker and recorded failed attempts |
| `fits.csv`, `configurations.csv` | Actual training visits, optimizer updates, GPU elapsed seconds, wall seconds, highest allocated/reserved GPU memory, throughput and OOS row counts |
| `epochs.csv` | Every epoch’s timing, learning-rate endpoints, task losses, gradient norm summaries, gradient conflicts and PCGrad cosine statistics |
| `asset_weights.csv` | Each epoch, fit, head and training asset’s visits, raw and planned mass, applied loss coefficient share, BCE contribution share and effective sample sizes |
| `prediction_metrics.csv` | Per-asset, pooled and equal-asset macro AP, prevalence, log loss and Brier. Each macro metric has its own asset denominator. Empty or undefined metrics are blank. |

Weights are computed per head and asset using only that fit’s eligible training intervals. Both ends of an execution-ordinal interval count. For each execution, count concurrent eligible events. An event’s uniqueness is its mean reciprocal concurrency across those executions. The event’s training weight divides this uniqueness by the sum for that same asset and head. This makes the planned asset mass equal across represented assets. Mixing assets with unequal event counts causes the realized proportions to vary across batches.

For a head active in a minibatch, `realized_weight_share` uses the individual coefficient actually multiplying each row’s BCE after that batch’s weight normalization. Sum the coefficients by asset over the epoch and divide by the epoch’s total coefficient. `realized_bce_share` uses the same calculation on the weighted row losses, so it also reflects prediction difficulty. `contribution_to_mean_step_bce` sums across assets to the head’s logged mean minibatch loss, giving a direct accounting check. Contributions describe supervision before the PCGrad operation; a nonlinear projection of two gradients has no corresponding scalar asset-loss share.

For either planned or observed coefficients, the effective sample size is the square of their sum divided by their sum of squares across the asset’s active examples. It quantifies concentration of weighting; remaining time-series dependence can further reduce statistical information. GPU seconds measure elapsed CUDA time across an epoch’s training batches and include the gaps between kernels. Wall seconds and throughput use the training loop only. Initialization, prediction, report generation and checkpoint serialization have separate costs.
