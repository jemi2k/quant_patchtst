# Local pretrained PatchTST inference

Run a frozen final model on one asset’s latest 96 completed Dollar Imbalance Bars (DIBs), or batch independent windows. A batch can contain multiple assets; attention operates within each window. The model does not need synchronized timestamps or future outcomes.

## Install and select a model

For the reviewed library release, download the 0.3.0 wheel and model ZIP from the [GitHub release index](https://github.com/jemi2k/quant_patchtst/releases) when available and verify SHA256SUMS. From the download directory with Python 3.10 or later:

```sh
python -m venv .venv
# Activate this environment using your shell's activation command.
# On Linux/macOS:
. .venv/bin/activate
python -m pip install ./quant_patchtst-0.3.0-py3-none-any.whl
python -m zipfile -e quant-patchtst-models-final-v1.zip .
```

The library requires PyTorch, NumPy and safetensors. CPU is the default even on machines with a GPU. For optional CUDA inference, install a CUDA-enabled PyTorch build compatible with your driver in the same environment. The qualified reference environment used Python 3.10, NumPy 2.2.6, PyTorch 2.7.1+cu118 and an RTX 4090. Other environments may differ numerically.

Extract the separately downloaded `quant-patchtst-models-final-v1.zip`. Its **whole** `final-v1/` directory belongs wherever the application stores local models. It is a separate bundle: installing the wheel does not install or download the weights. Its location is the only project data path the library needs.

```python
import numpy as np
from quant_patchtst.inference import ModelCatalog, WindowMetadata

catalog = ModelCatalog.open("./final-v1")
print(catalog.list_models())  # (dib_config, condition) pairs
info = catalog.describe(dib_config="fixed5k", condition="shared")  # no weights loaded
model = catalog.load(dib_config="fixed5k", condition="shared", device="cpu")
closes = np.linspace(20.0, 20.5, 96)  # synthetic; replace with completed DIB closes
result = model.predict_from_closes(closes=closes)
print(result.model_id, result.tasks)
print(result.logits["long"][0], result.scores["short"][0])

logs = np.log(closes.astype(np.float64))
result = model.predict(log_closes=logs, metadata=WindowMetadata(
    asset="ETHUSDT", dib_config="fixed5k", generation="example",
    bar_indices=tuple(range(400, 496)), decision_bar_index=495))
```

Choose exactly one of `fixed5k`, `fixed10k`, `fixed20k`, `fixed28k`, `dynema28k` and one of `shared`, `long`, `short`. To use CUDA, change only `device="cpu"` to `device="cuda"` (or `"cuda:0"`); requesting an unavailable GPU raises an error. No model is preferred or selected automatically. Inspect `model.metadata` for the architecture, source and export digests, training asset roster, task definitions and exclusive development cutoff.

## Windows and results

- Pass a NumPy array or real numeric array-like with shape `[96]`, `[B,96]` or `[B,96,1]`. The 96 observations must be oldest first and come from one gap-clean completed stream. There is no padding, interpolation or sorting.
- `predict_from_closes` requires **positive** closes, computes the natural logarithm in float64, then casts once to FP32. `predict` accepts **already logged** values and only casts. Log values may be negative or zero. Both methods leave normalization to the model's RevIN layer.
- A bare array cannot prove which asset produced it, whether a bar is missing, or even whether its values are logs. When available, supply one `WindowMetadata` or mapping per row, in input order. A single window can take a single record. Each optional stream identifier (`asset`, `dib_config`, `generation`) is scalar for that entire window: the caller must first group upstream bars by stream. A supplied configuration must match the model. The training roster describes the evidence base; it does not validate performance on new assets.
- Optional `bar_indices`, `close_times`, `completed` and `gap_flags` each describe all 96 bars. Indices are consecutive zero-based integers; times are nondecreasing UTC epoch milliseconds (equal timestamps are legitimate). Supplied endpoints must match `decision_bar_index` and `decision_time`. A false completion flag or true gap flag rejects the window. These checks apply only to supplied information. Metadata is echoed in row order and never passed into the neural network.
- Each returned task has an FP32 logit and float64 sigmoid score: arrays of shape `[B]`, even when `B=1`. `probabilities` aliases `scores` for convenience. Long and Short estimate separate asymmetric barrier outcomes over eight subsequent completed bars. They are **uncalibrated predictive scores**, not mutually exclusive class probabilities, expected returns or trading instructions. A single-task model returns only its own task.
- A predictor serializes its forward calls because RevIN stores normalization statistics on the model instance. Batch inputs for throughput. Forward passes use evaluation mode, FP32 inputs/weights and no gradients. Exact cross-device or cross-batch equality is not promised.

## Artifacts and release checks

The catalog pins the SHA-256 of the release manifest in the library and verifies the selected safetensors bytes before strict state loading. Exports include model parameters and buffers, including positional embeddings. No optimizer state, pickle, label files, CPCV dependencies or training code are needed to load them. The private model modules snapshot the frozen research architecture with package-relative imports. A new model release needs its own reviewed manifest and parity evidence.

Developer checks, from the checkout:

```sh
python -m unittest discover -v -s tests -p test_inference.py
```

The suite includes CPU replay of all 15 exported models against saved numerical development fixtures. The original-checkpoint immutability check additionally needs the local research run. For release maintainers with the original research environment, these commands rebuild the bundles into **new** directories:

```sh
python -m tooling.export_inference --output /tmp/refit-inference-export
python -m tooling.qualify_inference --bundle /tmp/refit-inference-export --output /tmp/refit-inference-qualification
```

The exporter accepts only checkpoint bytes matching the pinned Phase 4 seal. Qualification uses the original final checkpoints, pre-cutoff DIB closes and the recorded 28-window development probes for each fit. The test first reproduces each original FP32 logit digest on deterministic CUDA with TF32 disabled, then checks exported CUDA output bit-for-bit and exported CPU output numerically. CPU acceptance uses `abs(error) <= atol + rtol*abs(reference)`, with logit `atol=2e-4`, score `atol=5.1e-5`, and `rtol=2e-5`. The qualified device settings and original batch shape matter for exact hashes. The public API does not change the application's process-wide TF32 or determinism settings.

The results and reusable numeric fixtures are in `qualification/inference-final-v1/`. Predictions from the one-time chronological holdout are not used for this verification.

## Training and loading a custom bundle

Use the optional training extra to build a bundle from your own instruments. A custom manifest lists exactly the models it contains. A caller can pin a separately obtained manifest digest with `ModelCatalog.open(path, expected_sha256=digest)`. Both bundle formats use the same prediction interface. The official release retains its built-in manifest pin. See [Custom-data training](CUSTOM_TRAINING.md) for the Parquet contract, installation and a runnable example.

For historical order and portfolio replay, the [execution simulator](SIMULATION.md) consumes these named scores using an explicit strategy and market-data configuration.
