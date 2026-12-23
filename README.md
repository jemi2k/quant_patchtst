# Quant PatchTST
## Multi-Asset Quantitative Futures Research Framework

Quant PatchTST turns ordered futures trades into Dollar Imbalance Bars, trains Long and Short signal models, and replays strategies against historical trades or depth. Use the Python library in your own pipeline, or use the standalone workstation to inspect markets and model scores on a desktop.

[GitHub releases](https://github.com/jemi2k/quant_patchtst/releases) · [Inference](docs/INFERENCE.md) · [Custom training](docs/CUSTOM_TRAINING.md) · [Simulator](docs/SIMULATION.md) · [Workstation](docs/WORKSTATION.md)

### Choose a product

| Product | Contents | System |
|---|---|---|
| [Python library 0.3.0](https://github.com/jemi2k/quant_patchtst/releases/tag/library-v0.3.0) · stable | Wheel, source distribution and separate 15-model ZIP. | Python 3.10+. CPU by default. Custom training qualified on Linux x86-64. |
| [Linux workstation 0.4.0](https://github.com/jemi2k/quant_patchtst/releases/tag/workstation-v0.4.0) · stable | Standalone CPU archive, recorded replay and all 15 models. | Qualified on Ubuntu 22.04 x86-64 with X11, including mid-bar crash recovery. |
| [Windows workstation 0.4.1-rc2](https://github.com/jemi2k/quant_patchtst/releases/tag/workstation-v0.4.1-rc2) · pre-release | Unsigned per-user installer and portable ZIP, both with CPU runtimes and 15 models. | Installer and portable replay tested on Windows Server 2025 x64. Clean Windows 11 x64 client acceptance is pending. |

The [Releases page](https://github.com/jemi2k/quant_patchtst/releases) lists available downloads. Match the product and version, then verify the downloaded files against that release’s `SHA256SUMS`. The workstation includes its own interpreters and models. Install the library separately for Python development. Source and official weights have an MIT license. The historical research dataset is stored separately.
<img width="959" height="539" alt="linkedin post" src="https://github.com/user-attachments/assets/de8de093-4f72-4aaa-a2e6-f451941d2099" />


### Run a pretrained model

Create and activate a fresh virtual environment. Install the downloaded wheel and extract the model archive into the current directory. On Linux, use the following commands; on Windows activate with `.venv\Scripts\Activate.ps1`.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install ./quant_patchtst-0.3.0-py3-none-any.whl
python -m zipfile -e quant-patchtst-models-final-v1.zip .
```

```python
import numpy as np
from quant_patchtst.inference import ModelCatalog

catalog = ModelCatalog.open("final-v1")
print(catalog.list_models())
model = catalog.load(dib_config="fixed5k", condition="shared")
window = np.linspace(100.0, 101.0, 96)  # synthetic example of positive closes
result = model.predict_from_closes(closes=window)
print({task: float(score[0]) for task, score in result.scores.items()})
```

Supply 96 consecutive completed bars from one instrument. Use `predict(log_closes=...)` for values already in natural logs. The shared model returns separate Long and Short logits and uncalibrated sigmoid scores. They measure predictive ranking and do not constitute trading instructions. For GPU inference, install a CUDA PyTorch build compatible with your driver and pass `device="cuda"`. [Input and model contracts](docs/INFERENCE.md)

### Prepare, train and simulate

1. **Prepare trade data.** Import ordered Parquet with UTC execution time, instrument, stable event order, positive price and quantity, and aggressor direction. The importer checks duplicates, continuity and units. DIBs close when cumulative signed dollar flow crosses the current threshold. Source trades resolve future barrier hits. OHLCV alone omits aggressor direction and intrabar execution order.
2. **Train or export.** Install the wheel with `[train]` and configure the separately pinned Python 3.8 DIB worker on Linux. Train a shared dual-head model with PCGrad or an independent Long or Short model. The workflow uses chronological splits, actual event intervals and task-specific uniqueness weights. Exported tensors and a manifest load through the same catalog. [Runnable synthetic training example](docs/CUSTOM_TRAINING.md)
3. **Replay a strategy.** Install `[simulation]`. Trade-only mode uses explicit spread, fill-capacity and slippage assumptions. Book mode uses observed sequenced depth and confirmed available quantities. Reports include fills, fees, funding and equity. The research trade archive lacks historical L2 depth, mark-price history and funding-rate history. Supply those series where the simulation requires them. [Simulator quick start](docs/SIMULATION.md)

The research archive covers ETHUSDT, SOLUSDT, AVAXUSDT, NEARUSDT, SUIUSDT, APTUSDT and LINKUSDT on Binance USD-M perpetual futures. It contains about 6.49 billion aggregate trades in 469 monthly Parquets and is stored separately from the software. Four configurations fix expected trade count at 5k, 10k, 20k or 28k. `dynema28k` adapts it up to 28k. Realized bar lengths vary. [Binance archives](https://data.binance.vision/) · [Archive schema](https://github.com/binance/binance-public-data) · [Aggregate trades API](https://developers.binance.com/docs/derivatives/usds-margined-futures/market-data/rest-api/Compressed-Aggregate-Trades-List)

### Desktop workflow

Use the standalone download for your platform. The desktop starts its own backend and numerical worker. In Dashboard, choose **Recorded ETH · January 2020** and **Preview recorded window** for immediate offline inference, or **Start observation** to replay the underlying executions. Markets, DIB Monitor, Models, Signals and Monitoring expose the same session from feed receipt to prediction. A gap suspends affected predictions until continuity returns or a fresh generation warms up.

Both desktop packages include CPU PyTorch. The 420 research fits ran on an NVIDIA RTX 4090. The Python library also supports explicit CUDA inference with a compatible PyTorch installation. Production Binance qualification remains pending: REST contract discovery returned HTTP 451 on the test host. [Installation and recovery](docs/WORKSTATION.md) · [Live diagnostic](docs/CONNECTIVITY.md) · [Independent installation checklist](docs/INSTALLATION_TESTS.md) · [Release qualification](qualification/public-release/README.md)

### Model and benchmark

Each sample is one asset’s 96 log closes. RevIN normalizes the window and PatchTST encodes 11 overlapping length-16 patches with stride 8, width 128, eight attention heads and three encoder layers. The seven assets share weights across pooled samples. Each attention window contains one asset. The shared encoder receives projected task gradients; independent models have separate encoders.

The primary experiment used five sampling configurations, 28 purged two-group test combinations and three model conditions (420 fits). The target is which asymmetric volatility barrier is reached first over eight subsequent completed DIBs. Model columns below are seven-path medians of equal-asset macro Average Precision. Δ is the median of the seven paired differences within paths.

| DIB | Long shared | Long indep. | Long Δ | Short shared | Short indep. | Short Δ |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 5k | 0.28036 | 0.27432 | +0.00726 | 0.29650 | 0.29207 | +0.00375 |
| Fixed 10k | 0.30205 | 0.30029 | +0.00230 | 0.33290 | 0.33261 | −0.00011 |
| Fixed 20k | 0.29537 | 0.29573 | −0.00021 | 0.33026 | 0.32973 | +0.00015 |
| Fixed 28k | 0.31534 | 0.31342 | −0.00088 | 0.33347 | 0.33358 | −0.00011 |
| Adaptive 28k | 0.28733 | 0.28781 | −0.00022 | 0.32161 | 0.32262 | −0.00066 |

On Fixed 5k the shared model led on all seven paths for both tasks, winning 27 of 28 Long folds and all 28 Short folds. The other configurations show smaller, mixed paired differences.

One seed was used; folds and paths reuse decisions. Classification performance alone does not establish net trading profitability. [Model design](docs/MODEL_CONTRACT.md) · [Label contract](docs/LABEL_CONTRACT.md) · [CPCV](docs/CPCV.md)

#### ETHUSDT directional prediction with Fixed 1k DIBs

This ETHUSDT-only experiment uses gradient boosting to predict the direction of the first future DIB close that differs from the current close. The seven-market benchmark above uses a shared dual-head PatchTST to predict separate Long and Short barrier outcomes.

Dollar Imbalance Bars group trades by signed dollar flow, so the time between closes varies with market activity. Fixed 1k sets the expected trade count used to compute the threshold to 1,000. The model uses return signs and magnitudes derived from the latest 96 completed DIB closes. The last-sign baseline favors the direction of the most recent bar return.

| Model | Mean AP | Directional accuracy |
|---|---:|---:|
| Last sign | 0.6506 | 69.54% |
| Gradient boosting | 0.7509 | 69.95% |

Scores give equal weight to the July, August and September 2024 forward test months, covering 994,222 decisions. Mean AP averages ranking performance for up and down moves. Directional accuracy is the share of correct up/down calls. Boosting improved mean AP by **0.1003** and accuracy by **0.41 percentage points** on this sample.

### Troubleshooting

- **Bundle or checksum error:** extract the full model archive, keep the manifest alongside its tensor files, and compare the download against the release SHA-256.
- **Missing DIB worker:** install the isolated numerical environment described in the training guide. Base inference does not require that environment.
- **Missing Short or Long output:** a single-task model returns its own head. Select `shared` for both.
- **No live signals:** check contract discovery, feed freshness, continuity, the 20,000-trade warm-up and the 96 completed bars. An exchange access restriction must be resolved through the provider.

### License and citation

See the [source license](LICENSE), [third-party notices](docs/licenses/THIRD_PARTY.md) and [model distribution terms](docs/licenses/MODELS.md). When referencing an experiment, identify the library version, model manifest digest, DIB configuration and source commit. The implementation draws on [PatchTST](https://arxiv.org/abs/2211.14730), [RevIN](https://openreview.net/forum?id=cGDAkQo1C0p), [PCGrad](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html) and López de Prado’s [financial sampling and validation methods](https://www.oreilly.com/library/view/advances-in-financial/9781119482086/).
