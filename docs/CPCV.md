# Historical CPCV

The published run is in `data/cpcv/approved-v2-holdout-20251001/`. Its manifest joins the 35 immutable label Parquets to explicit DIB generations. Times are UTC epoch milliseconds. The canonical sample key is `(asset, dib_config, generation, decision_bar_index)`.

## Boundary and information sets

The coverage comparison reserves the longest of six, nine and twelve complete UTC calendar months for which every stream has archived months and structurally evaluable decisions on both sides. This diagnostic requires a clean 96-close input and eight subsequent clean completed bars on the same side. The fold builder admits a head as soon as a target, stop or observed expiry resolved, so a head can contribute even when the full eight-bar diagnostic fails. The cutoff was chosen before computing split class support. Coverage uses no Long/Short class signs. The published run records the three alternatives, individual stream ranges, validity-mask availability and incomplete right-edge horizons.

The development calendar starts with the earliest frozen DIB open. Nine integer endpoints partition development into eight half-open groups of equal elapsed time to within one millisecond. The decision close assigns its group. Assets keep their original DIB indices and timestamps. Late listings can have empty cells. All five configurations use identical UTC boundaries. Each split pools eligible assets within one configuration.

A decision at the cutoff enters the holdout. For earlier decisions each head must have resolved strictly before the cutoff to contribute. The development index retains separate decision-based event starts, effective task masks, task-specific end times, end ordinals and termination reasons. A previously valid head crossing the cutoff has a null target and end and reason `holdout_censored`. The label contract gives already invalid heads no end timestamp. If their path-dependent invalidity cannot be timed before cutoff, their detailed source reason is suppressed as `unresolved_at_cutoff`. Entry time and ordinal are suppressed when entry would reach the holdout. The blind holdout index contains identity and window coordinates only. Pre-cutoff closes remain available as holdout input warm-up.

## Splits, overlap and path routing

For a test pair, collect eligible test decisions in those two groups. Each observed task has the closed interval from decision to actual end. The Long and Short intervals share a start, so their union runs to the latest eligible head end. Pool these intervals across assets. A prospective training decision is purged if either of its eligible events intersects any protected event, including a shared endpoint.

Independently, mark every local DIB close inside either half-open test group or any pooled closed test event. For a training decision on bar i, count marked closes inside the exact inclusive range i−95 through i. A positive count excludes the window. A slow bar can span protected time with no close there. Historical input shared with an eventual test window can remain in training if it passes both checks. These rules apply identically to shared and independent models. The independent model subsequently selects its own valid targets.

The development Parquet holds one row per candidate. The four uint32 fields `train_splits`, `test_splits`, `purged_splits` and `embargoed_splits` encode membership and exclusions. Bit zero corresponds to (G1,G2). All 28 bit assignments are explicit in the manifest. Purge and embargo can both flag the same row, and neither flag applies to unsupervised decisions. The holdout has a separate Parquet per configuration.

Each of the seven paths routes each group to its one designated test pair. `path_membership` returns the verified keys and assigned split in decision-time, asset and original-index order. `cpcv_split.reconstruct_path` checks prediction keys against each pair's expected membership before collecting predictions. Head-specific scoring uses the corresponding mask. The same decision appears in each of seven paths. Those seven paths share data and fitted folds.

## Running and consuming the split

Run from the repository root, with a new output directory. The cutoff is always an explicit argument. This command reproduces the historical selection, including independent replay and input checksums.

```sh
python -m data_engine.cpcv --holdout-start 2025-10-01T00:00:00Z \
  --document-selection --output data/cpcv/reproduction-20251001
```

The label targets and execution fields serve supervision and auditing. Only individual asset log-close windows enter the model. The example prepares one batch without running a model.

```python
from pathlib import Path
from data_engine.cpcv import path_membership, read_fold, verify_run
from data_engine.cpcv_samples import load_stream, pooled_batch

root = Path("data/cpcv/approved-v2-holdout-20251001")
run = verify_run(root)
config = "fixed10k"
tasks = ("long", "short")   # ("long",) and ("short",) select the independent conditions
streams = {s["asset"]: load_stream(s) for s in run["sources"] if s["dib_config"] == config}
training = read_fold(root, config, (1, 2), "train", tasks=tasks)
batch = pooled_batch(streams, training.slice(0, 32), tasks=tasks)
# batch["x"] is [B, 96, 1]; y and valid_mask are [B, len(tasks)].
oos_keys = path_membership(root, config, 1, tasks=tasks)
```

Read a fold once and draw batches from that table. The default order groups rows by asset, so sequential batches need not be asset-balanced. The consumer controls sampling and fold-local uniqueness weights. The development dates of a test group can precede dates in that fold's training set. A chronological holdout assessment answers the separate question of forward performance.

## Evidence

- `manifest.json` and `manifest.sha256` record the boundary, design, source identities and hashes, code digests, runtime and published files.
- `validation.json` records an independent replay of every persisted membership bit, route and support count against the frozen bars and event metadata.
- `coverage_by_stream.csv` and `boundary_selection.json` show inception, actual last completed bar, full-horizon decision coverage, and holdout mask availability for each stream.
- `support_cells.csv`, `support_folds.csv`, `support_by_config.csv` and `REPORT.md` contain natural class counts and prevalence, exclusion overlap, surviving samples and sparse cells. There is one structural holdout row per stream. Development candidates appear in multiple folds, so adding their counts over folds repeats decisions.
