# Dollar Imbalance Bar (DIB) Pipeline — Technical Documentation

This document describes the implemented DIB pipeline: methodology, data,
outputs, validation, publication, and operating procedures. It reflects the
code as implemented (data_engine/*), not planned features.

---

## 1. Methodology and formulas

Sampling rule (per asset, over the canonical Binance aggTrades stream):

```
b_t  = -1 if is_buyer_maker else +1          (Binance-native aggressor side;
                                               intentionally used instead of the tick rule)
x_t  = b_t * price_t * quantity_t            (signed dollar flow per trade)
theta = sum(x_t) over the open bar           (cumulative signed dollar imbalance)
```

A bar closes when (STRICT inequality, matching the inspected reference source):

```
|theta| > E_T * |E_x|
```

`E_x` — expected per-trade imbalance:

```
E_x = fast_ewma(last `expected_imbalance_window`=10,000 trade-level x_t values)
      with alpha = 2/(window+1)  (mlfinlab fast_ewma semantics)
```

`E_T` — expected bar length in trades (see §4). At each bar close the engine
records for that bar: `E_T`, `E_x`, and `threshold = E_T * |E_x|` (all
configurations, including the dynamic one).

## 2. Aggressor direction and signed dollar volume

- `is_buyer_maker=True` → the maker is the BUYER → the taker is a SELLER →
  `b_t = -1` (seller-initiated).
- `is_buyer_maker=False` → buyer-initiated → `b_t = +1`.
- Signed dollar volume is `x_t = b_t * price_t * quantity_t` (base quantity ×
  price × sign). Bar `imbalance` is the cumulative `theta` including the
  triggering trade.

## 3. E_x initialization and refresh (documented adaptation)

- Warm-up is causal: the first `E_x` is computed exactly when
  `exp_ticks_init = 20,000` trades have been observed; no bar can close before
  that. The warm-up trades BELONG to the first bar.
- `E_x` is refreshed at each DIB close from the most recent 10,000 trade-level
  `x_t` values (circular buffer). **Documented adaptation:** the reference
  implementation refreshes expected imbalance per tick bar; this pipeline
  refreshes per DIB close.
- Invariant (asserted at build time): `exp_ticks_init >= expected_imbalance_window`.

## 4. Adaptive E_T and the 28,000 cap (documented adaptation)

- Initialized to `E_T_init`.
- After each completed bar: `E_T = EWMA(last NUM_PREV_BARS=3 bar lengths)`,
  `alpha = 2/(NUM_PREV_BARS+1) = 0.5` (the first two bars use only the
  completed lengths available — no phantom zero-padding).
- Clamped to `[min_bar_size, max_bar_size]` AFTER the EWMA.
- **Documented adaptation:** the dynamic configuration caps `E_T` at 28,000
  (project-specific stability constraint; the reference default is uncapped).
- Fixed configurations pin `E_T = T0` via `min = max = T0` (the EWMA update is
  computed and discarded — identical to the previously verified behavior).

## 5. The five configurations (`data_engine/dib_configs.py` — single source of truth)

| id | Name | E_T_init | min | max |
|---|---|---|---|---|
| `fixed5k` | Fixed E_T = 5,000 | 5,000 | 5,000 | 5,000 |
| `fixed10k` | Fixed E_T = 10,000 | 10,000 | 10,000 | 10,000 |
| `fixed20k` | Fixed E_T = 20,000 | 20,000 | 20,000 | 20,000 |
| `fixed28k` | Fixed E_T = 28,000 | 28,000 | 28,000 | 28,000 |
| `dynema28k` | Dynamic EMA E_T, capped at 28,000 | 20,000 | 0 | 28,000 |

Frozen methodology parameters: `EXP_NUM_TICKS_INIT=20,000`,
`EXPECTED_IMBALANCE_WINDOW=10,000`, `NUM_PREV_BARS=3`, `BATCH_SIZE=500,000`,
`BAR_BUFFER=10,000`. Changes require a new configuration id.

## 6. Warm-up and unclosed-tail treatment

- **Warm-up:** see §3. The first bar includes the warm-up trades.
- **Unclosed tail:** the final in-progress bar is NEVER force-closed. Its
  remaining trade count, base volume, quote volume, signed imbalance, and
  timestamp range are recorded in `.tail.json`; the full continuation state
  (accumulators + EWMA buffers + bar-length history) is saved in `.state.npz`.
  A resume-runner is NOT implemented (see §14).

## 7. Input data

- Location: `data/parquet/aggTrades/{SYM}/{SYM}-aggTrades-{YYYY-MM}.parquet`
  (469 canonical monthly files; see the data-quality reports for the verified
  provenance, the SOL 2025-07 quantity correction, and documented anomalies).
- Schema: `agg_trade_id:int64, price:float64, quantity:float64,
  first_trade_id:int64, last_trade_id:int64, transact_time:int64,
  is_buyer_maker:bool`.
- `verify_input()` runs before every build: all expected months present
  (manifest, including failed/not_found entries — a missing manifest is a
  failure), schema/dtypes, cross-file agg-id and transact-time contiguity,
  and the documented SOLUSDT duplicate-id pair (926014272 — both executions
  preserved; no deduplication by agg id).

## 8. Output structure and the four-artifact generation

```
data/bars/{SYM}/{config_id}/
    current                  symlink -> gen-<id>   (THE resolution point)
    gen-<id>/
        {SYM}-{config_id}-dib.parquet    bars (OHLCV, imbalance, num_trades, E_T, E_x, threshold)
        {SYM}-{config_id}-dib.parquet.tail.json   unclosed-tail accounting
        {SYM}-{config_id}-dib.parquet.state.npz   continuation state
        {SYM}-{config_id}-dib-meta.json           resolved params, input check, environment, generation id
    generations.json          generation registry with per-artifact sha256
```

Publication protocol (interruption-safe):

1. All four artifacts are built inside `.staging-{config_id}/` (cleared at the
   start of every build).
2. The staged parquet is structurally self-checked before publication.
3. A new `gen-<UTC-timestamp>` directory is created; the four staged artifacts
   are moved into it.
4. Publication is ONE atomic switch: a temporary symlink is atomically
   `os.replace`d over `current`.
5. `generations.json` is updated atomically (tmp + replace).
6. On any failure (including KeyboardInterrupt): the new generation is removed,
   the previous `current` pointer is untouched, and staging is cleaned.
7. Previous generations are NEVER deleted automatically. Readers (the
   validator, downstream consumers) resolve ALL artifacts through `current`
   (`resolve_generation()`), so they always observe one complete generation.

## 9. Independent replay and validation

`data_engine/dib_replay.py` re-implements the DIB algorithm from scratch (its
own numba kernel and EWMA functions) and re-derives bars from the actual input
trades. `data_engine/dib_validate.py` compares every stored field against the
replay: bar count, per-bar trade counts (first-threshold-crossing boundaries),
OHLC, timestamps, volumes, imbalance, E_T, E_x, thresholds, and all six tail
fields — plus the stored-diagnostic checks.

## 10. Validation acceptance criteria (blocking)

- All four artifacts exist for the current generation; state loads.
- Trade partitioning: `sum(num_trades) + tail.num_trades == input rows`.
- Base/quote-volume and signed-imbalance conservation (tail included).
- Threshold replay: for every bar, `|imbalance| > threshold` and
  `threshold == E_T*|E_x|`.
- Independent replay equality for every field (including all six tail fields).
- OHLC sanity, bar chronology, tail structure.
- Input ordering: no decreasing agg ids; equal-id pairs only at documented
  duplicate ids; **transact_time inversions >1s are blocking** (sub-second
  jitter is a documented source-specific allowance; equal timestamps accepted).
- Metadata matches the configuration matrix.
- Characterization (bars/day, trades/bar percentiles, durations, E_T/E_x
  distributions, correlations) is reported WITHOUT pass/fail targets.

## 11. Dependencies and tested environment

See `requirements-dib.txt` (authoritative for the data engine; intentionally
separate from `requirements.txt`, the PyTorch/model environment):

```
python 3.8.5 · numpy 1.19.2 · numba 0.51.2 · llvmlite 0.34.0 ·
pyarrow 17.0.0 · pandas 1.1.3 · aiohttp 3.10.11
Interpreter: /home/t9/anaconda3/bin/python
```

`check_environment()` hard-fails on any other numba/numpy/llvmlite combination
and runs an actual JIT compile+execute probe at every build.

## 12. Commands

```bash
PY=/home/t9/anaconda3/bin/python

# tests
$PY -m data_engine.test_dib                 # full synthetic suite (53 tests)
$PY -m data_engine.bars --test              # EWMA reference checks

# generation (authorized only after review)
$PY -m data_engine.bars --symbols ETHUSDT --config dynema28k     # single build
$PY -m data_engine.bars_sensitivity --run-matrix                 # all 35 combos:
                                                                 # builds + auto-validates each,
                                                                 # prints summary, writes
                                                                 # data/bars/matrix_summary.json,
                                                                 # non-zero exit unless ALL pass

# validation
$PY -m data_engine.dib_validate --symbols ETHUSDT --configs dynema28k
$PY -m data_engine.dib_validate                                  # everything

# diagnostic experiments (temporary outputs only)
$PY -m data_engine.bars_sensitivity --symbol ETHUSDT --experiment both
```

## 13. Publication, rollback, and reproducibility

- Rollback: previous generations are retained on disk; restoring an earlier
  generation is `ln -sfn gen-<id> {SYM}/{cid}/current` (and updating
  `generations.json`).
- Reproducibility: every run records resolved parameters, the input month list,
  the input-check result, the generation id, and library versions in the meta
  artifact; builds are deterministic given identical inputs and the pinned
  environment.

## 14. Known limitations

1. A resume-runner for `.state.npz` is NOT implemented (state is saved and
   consistency-tested only).
2. Sub-second transact_time inversions are tolerated (documented; the canonical
   inputs have zero inversions >1s).
3. Full-matrix validation streams the canonical inputs once per (asset,
   config) — the slowest stage (background-friendly).
4. Characterization statistics carry no pass/fail targets by design.
5. The final incomplete bar remains unclosed by design (tail-recorded).
