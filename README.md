# Multi-Asset Quantitative Futures Research Framework

A Python framework for turning Binance USD-M futures aggregate trades into labeled price sequences, training PatchTST classifiers, and evaluating their out-of-sample predictions. Use the same data splits to compare a shared Long/Short model trained with PCGrad against two independent single-task models.

[Setup](#setup) · [Run a model](#run-a-model) · [Historical pipeline](#historical-pipeline) · [Benchmark](#benchmark)

## Desktop workstation

Use the Linux desktop to replay recorded trades, monitor live public USD-M feeds and score completed DIB windows with official or custom models. [Installation and first observation](docs/WORKSTATION.md)

## How it works

- **Build bars.** Ingestion checks archive hashes and converts trades to Parquet. A Dollar Imbalance Bar (DIB) closes when cumulative signed dollar flow crosses a threshold, so trading activity determines the sampling rate. A separate replay verifies each bar's trade membership. [Ingestion](data_engine/ingest.py) · [Bar builder](data_engine/bars.py) · [Replay](data_engine/dib_replay.py)
- **Build labels.** The triple-barrier labeler follows chronological trades from the next print after the decision. For each direction it checks whether price moves two volatility units in favor before one against, within eight completed DIBs. Each task gets its own label, end time and validity mask. Incomplete outcomes remain null. [Label implementation](data_engine/labels.py)
- **Split and score.** Combinatorial purged cross-validation (CPCV) holds out two of eight UTC time groups at a time. It removes training events that overlap test events across assets and excludes windows containing protected test observations. The runner pools assets within one DIB configuration and assembles seven out-of-sample paths from 28 splits. [CPCV entry point](data_engine/cpcv.py)

## Setup

Run commands from the repository root. Use separate Linux environments for the PyTorch models and the legacy Numba data pipeline. These examples require a checkout containing the three classifiers in `models/PatchTST.py`, the `training/` package and the `data_engine/cpcv_*.py` helpers.

**Model environment.** All 420 experimental fits ran on a single **NVIDIA GeForce RTX 4090** using PyTorch 2.7.1+cu118 with CUDA 11.8. We recommend a CUDA GPU for model training. A CPU is sufficient for the small inference example and synthetic tests. The CUDA-specific test skips automatically on CPU. The recorded environment uses CPython 3.10.20, NumPy 2.2.6 and PyArrow 25.0.1. [Dependency lock](requirements.lock)

```bash
python -m venv .venv-model
source .venv-model/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu118 -r requirements.lock
```

**Data environment.** In a separate shell, start with CPython 3.8.5.

```bash
python -m venv .venv-data
source .venv-data/bin/activate
python -m pip install numpy==1.19.2 llvmlite==0.34.0 numba==0.51.2 \
    pyarrow==17.0.0 pandas==1.1.3 aiohttp==3.10.11
```

The examples were checked in the project's existing environments. A clean installation has yet to be tested.

## Run a model

Install the local inference library with `python -m pip install .` (Python 3.10+). The [final-v1 bundle](pretrained/final-v1) contains the 15 trained models and its manifest. Keep that directory together; it is distributed separately from the Python wheel. No training data or GPU is required.

```python
import numpy as np
from quant_patchtst.inference import ModelCatalog

catalog = ModelCatalog.open("./pretrained/final-v1")
model = catalog.load(dib_config="fixed5k", condition="shared")  # CPU
example_closes = np.linspace(2450.0, 2455.0, 96)  # synthetic API example
prediction = model.predict_from_closes(closes=example_closes)
print({head: values.item() for head, values in prediction.scores.items()})
```

Use `predict(log_closes=...)` if the values are already natural logs. Supply one asset's ordered, completed DIB windows from the selected configuration. The scores are uncalibrated; Long and Short are separate events. See the [inference guide](docs/INFERENCE.md) for metadata validation, CUDA, release checks and developer tests.

`Config` sets the backbone geometry. RevIN normalizes each window. Patch embedding maps 11 overlapping 16-close patches, taken at stride 8, into tokens. The default Transformer has three layers, width 128, eight attention heads, feed-forward width 256 and dropout 0.1. During training, each head uses a masked loss with fold-local uniqueness weights and equal planned weight per asset. PCGrad projects conflicting task gradients on the shared backbone. [Configuration](configs.py) · [Models](models/PatchTST.py) · [Training step](train_step.py)

### Run the synthetic tests

```bash
# Model environment
python -m unittest -q test_patchtst test_train_step
python -m unittest discover -s training -p 'test*.py'

# Data environment
python -m data_engine.test_dib
python -m unittest discover -s data_engine -p 'test_label*.py'
python -m unittest discover -s data_engine -p 'test_cpcv*.py'
```

## Data requirements

The 469 canonical monthly Parquet files contain **6,492,296,423 aggregate-trade records** across ETHUSDT, SOLUSDT, AVAXUSDT, NEARUSDT, SUIUSDT, APTUSDT and LINKUSDT. Obtain the archive ZIPs and checksums from Binance. The historical Parquets, frozen manifests, checkpoints and predictions are local artifacts outside version control.

- **Archive downloads** include monthly USD-M futures `aggTrades` files. [Binance Public Data](https://data.binance.vision/)
- **Archive format and checksums** are documented by Binance. [Binance Public Data repository](https://github.com/binance/binance-public-data)
- **Trade fields** include price, quantity, time, aggregate ID, underlying trade ID range and buyer-maker flag. [Official USD-M aggregate trades API](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data#compressed-aggregate-trades-list)

### Local storage footprint

The **469 current monthly ZIPs** contain **88.380 GB (82.310 GiB)** of compressed data. The archive directory also retains 39 daily repair ZIPs, three trade-reference ZIPs and seven superseded ZIPs. The table gives allocated disk space as of 30 November 2026 (1 GB = 10⁹ bytes, 1 GiB = 2³⁰ bytes). The six qualification fits are counted once.

| Stored artifacts | GB | GiB |
|---|---:|---:|
| All retained Binance archives (`data/raw/`) | 90.047 | 83.863 |
| Canonical aggregate-trade Parquets (`data/parquet/`) | 55.992 | 52.147 |
| 35 DIB datasets and generation metadata (`data/bars/`) | 0.078 | 0.073 |
| 35 historical label datasets and audits (`data/labels/`) | 0.129 | 0.120 |
| CPCV catalogs, manifests and reports (`data/cpcv/`) | 0.074 | 0.069 |
| 420 final training checkpoints (`last.pt`) | 3.146 | 2.930 |
| 420 fold prediction Parquets | 0.474 | 0.442 |
| 35 reconstructed out-of-sample path Parquets | 0.385 | 0.358 |
| Retained legacy Parquet directory (`data/parquet_old/`) | 53.670 | 49.984 |
| Other files and directory overhead | 0.233 | 0.217 |
| **Entire local checkout** | **204.228** | **190.202** |

Excluding the archives and legacy Parquet directory, `data/` and `runs/` together occupy **60.505 GB (56.350 GiB)**.

## Historical pipeline

**1. Inspect the download plan.** This data-environment command lists one asset-month without fetching it. Omit `--dry-run` to download, verify and convert it. Ingestion writes Parquets to `data/parquet_staging/aggTrades/`. The bar builder reads audited files promoted to `data/parquet/aggTrades/` and checks manifest coverage.

```bash
python -m data_engine.ingest --dry-run --symbols ETHUSDT --start 2020-01 --end 2020-01
```

**2. Build and validate a bar stream.** With the asset's canonical input and manifest in place, run the builder and its validator. Select `fixed5k`, `fixed10k`, `fixed20k`, `fixed28k` or `dynema28k`. The fixed settings specify expected trade counts. Adaptive 28k updates that count from completed bars and caps it at 28,000. [DIB configuration](data_engine/dib_configs.py)

```bash
python -m data_engine.bars --symbols ETHUSDT --config fixed5k
python -m data_engine.dib_validate --symbols ETHUSDT --configs fixed5k
```

**3. Label and split.** The label commands below operate on the approved DIB generation IDs and frozen source manifest. After auditing all 35 streams, generate the gap inventory and label summary before building CPCV membership in a new directory.

```bash
python -m data_engine.label_time_check --assets ETHUSDT
python -m data_engine.label_run verify --asset ETHUSDT
python -m data_engine.label_run generate --asset ETHUSDT --config fixed5k
python -m data_engine.label_run audit --asset ETHUSDT --config fixed5k

# Once all 35 streams have been generated and audited
python -m data_engine.label_gap_inventory
python -m data_engine.label_report
python -m data_engine.cpcv --holdout-start 2025-10-01T00:00:00Z \
    --document-selection --output data/cpcv/reproduction-20251001
```

**4. Train and export predictions.** The historical runners check the original CPCV manifest and qualification protocol hashes. Exact replay requires one visible GPU matching the recorded model and CUDA stack. Qualification runs six fits, replay verifies their predictions, and the matrix runner reuses them, completes the remaining fits and assembles the paths.

```bash
# Model environment, with the frozen experiment artifacts
python -m training.qualify
python -m training.replay
python -m training.matrix
```

## Repository and outputs

| Location | Contents |
|---|---|
| `data_engine/` | Ingestion, source corrections, DIB construction and replay, labels, CPCV manifests |
| `models/`, `layers/`, `configs.py`, `train_step.py` | Classifiers, reusable backbone, model configuration and gradient updates |
| `training/` | Fold data, uniqueness weighting, deterministic shuffling, checkpoints, prediction export and audits |
| `docs/` | Stage guides including `DIB_PIPELINE.md`, `LABEL_CONTRACT.md`, `MODEL_CONTRACT.md` and `CPCV.md` |
| `data/bars/`, `data/labels/approved-v2/`, `data/cpcv/` | Local versioned bars and tail state, label Parquets and provenance, split membership and support reports |
| `runs/primary-v1/` | Per-fit `last.pt`, `epochs.json`, `completion.json` and `oos/predictions.parquet`. Path medians in `path_medians.csv` |

Checkpoints restore the model, optimizer, scheduler and random-number states at epoch boundaries. Export validation matches each prediction to its asset, DIB configuration, generation and decision bar before including it in a path.

## Benchmark

The historical run produced 35 validated DIB streams, 957,512 candidate label samples and **420 fits** (five configurations × 28 splits × three models). Each model column is the median of seven path scores for equal-asset macro Average Precision (AP). Each Δ is the median of the seven **within-path** differences, shared minus independent.

| DIB | Long shared | Long indep. | Long Δ | Short shared | Short indep. | Short Δ |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 5k | 0.28036 | 0.27432 | +0.00726 | 0.29650 | 0.29207 | +0.00375 |
| Fixed 10k | 0.30205 | 0.30029 | +0.00230 | 0.33290 | 0.33261 | −0.00011 |
| Fixed 20k | 0.29537 | 0.29573 | −0.00021 | 0.33026 | 0.32973 | +0.00015 |
| Fixed 28k | 0.31534 | 0.31342 | −0.00088 | 0.33347 | 0.33358 | −0.00011 |
| Adaptive 28k | 0.28733 | 0.28781 | −0.00022 | 0.32161 | 0.32262 | −0.00066 |

On Fixed 5k the shared model led on all seven paths for both tasks, winning 27 of 28 Long folds and all 28 Short folds. The other configurations show smaller, mixed paired differences.

## Known limitations

- The historical dataset includes source repairs. Reproducing it requires the audited trade Parquets and matching freeze records. For new generations, the DIB matrix summary writes `build` and `validation`, while the label freeze expects `status` and `input_rows` from the archived summary. [Matrix writer](data_engine/bars_sensitivity.py) · [Freeze reader](data_engine/label_run.py)
- The benchmark uses one seed (2026), and CPCV paths reuse decisions. AP measures predictive ranking. Execution costs, portfolio risk and net trading profitability remain to be evaluated.

## Method references

- López de Prado, *Advances in Financial Machine Learning* — information-driven bars, barrier labels, sample uniqueness and CPCV. [Book](https://www.oreilly.com/library/view/advances-in-financial/9781119482086/)
- Nie et al., *A Time Series Is Worth 64 Words* — PatchTST patching and channel-independent encoding. [Paper](https://arxiv.org/abs/2211.14730) · [Authors' implementation](https://github.com/yuqinie98/PatchTST)
- Kim et al., *Reversible Instance Normalization* — per-window normalization of the model input. [Paper](https://openreview.net/forum?id=cGDAkQo1C0p)
- Yu et al., *Gradient Surgery for Multi-Task Learning* — PCGrad projection for competing task gradients. [Paper](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)

## License

This repository currently has no license file. Public visibility alone does not grant an open-source reuse license. [GitHub's licensing guide](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)
