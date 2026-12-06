# Train a PatchTST on your own trades

Start with timestamped, ordered executions from one or more instruments. The workflow produces replay-checked Dollar Imbalance Bars (DIBs), Long/Short labels, a chronological validation report and a model bundle for the local inference API. Each sample uses 96 consecutive log closes from one instrument. Instruments share weights within a DIB configuration.

## Installation

Use a modern Python environment for preparation, training and export. Linux is the tested training platform. The qualified engine uses POSIX file locking. From a source distribution or checkout:

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install '.[train]'
```

For a wheel, use `python -m pip install '/path/to/quant_patchtst-0.3.0-py3-none-any.whl[train]'`. The base install needs NumPy, PyTorch and the PyTorch dependencies of safetensors. The training extra adds PyArrow and aiohttp, an import dependency of the shared research data modules. For CUDA, install a CUDA-enabled PyTorch build appropriate for the host driver. Training defaults to CPU.

**Preparation requires a separate Python 3.8 DIB worker.** The parent invokes this interpreter on the DIB kernel source included in the installed package. The reference versions are Python 3.8.5, NumPy 1.19.2, Numba 0.51.2, llvmlite 0.34.0 and PyArrow 17.0.0. The existing worker checks the numerical package pins and compiles a JIT probe. This legacy environment was qualified empirically. Availability of compatible wheels depends on the platform. With a working Python 3.8.5 interpreter:

```sh
/path/to/python3.8 -m venv /path/to/dib-worker
/path/to/dib-worker/bin/python -m pip install numpy==1.19.2 llvmlite==0.34.0 numba==0.51.2 pyarrow==17.0.0
export QUANT_PATCHTST_DIB_PYTHON=/path/to/dib-worker/bin/python
```

If you installed the stable Linux 0.4.0 workstation at its default location, you can reuse its qualified worker from the library environment:

```sh
export QUANT_PATCHTST_DIB_PYTHON="${XDG_DATA_HOME:-$HOME/.local/share}/quant-workstation-0.4.0/dib/bin/python"
```

The full research environment also lists pandas and aiohttp. Neither is imported by the isolated custom DIB worker. After preparation, training, export and inference can run without the worker. The external acceptance run used an installed wheel, existing numerical dependencies and the existing pinned worker. Installation on a freshly provisioned host is a separate portability check.

## Run the example

In an empty working directory, these commands create two synthetic instruments with 24,000 trades each, split over two Parquets per instrument. The example uses the real 20,000-trade DIB warm-up. One epoch keeps the example quick. Twelve epochs is the training default. Synthetic scores verify the software workflow and have no financial interpretation.

```sh
quant-patchtst example --out demo
quant-patchtst prepare --spec demo/spec.json --dib-config fixed5k --out prepared
quant-patchtst train --dataset prepared --dib-config fixed5k --condition shared \
  --validation-start 2024-01-01T00:18:30Z --epochs 1 --out run
quant-patchtst export --run run --out models
```

```python
import pyarrow.parquet as pq
from quant_patchtst.inference import ModelCatalog

catalog = ModelCatalog.open("models")
model = catalog.load(dib_config="fixed5k", condition="shared")
bars = pq.read_table("prepared/DEMO_A/fixed5k/bars.parquet", columns=["close"])
prediction = model.predict_from_closes(closes=bars["close"].to_numpy()[-96:])
print({task: values[0] for task, values in prediction.scores.items()})
```

Use a consecutive, gap-clean window for production inputs. For already logged values use `model.predict(log_closes=window)`. Each named output is a separate, uncalibrated sigmoid score. Details on input metadata, batching and device selection are in the [inference guide](INFERENCE.md).

The equivalent preparation and training calls return paths:

```python
from quant_patchtst.training import example, prepare, train, export

spec = example("example-data")
data = prepare(spec, ["fixed5k", "dynema28k"], "my-dataset")
run = train(data, "fixed5k", ["shared", "long", "short"],
            "2024-01-01T00:18:30Z", "my-run", epochs=1)
bundle = export(run, "my-models", selectors=[("fixed5k", "shared")])
```

Repeat `--dib-config` on preparation or `--condition` on training to select multiple entries. All five configuration IDs are supported: `fixed5k`, `fixed10k`, `fixed20k`, `fixed28k` and `dynema28k`. The first four fix expected ticks. The last updates expected ticks with an EMA capped at 28,000. Realized bar counts depend on the tape. The compact example has enough windows for supervised learning under fixed5k and dynema28k. Its other streams finish preparation and report zero eligible windows.

## Bring your own Parquet files

Supply one JSON specification and an ordered list of expected partitions for each instrument. File paths are relative to the specification or absolute. The keys inside `columns` are canonical names and their values are source columns. Each partition belongs to one instrument. When supplied, every value of the optional instrument column must match that instrument.

```json
{
  "provider": "my-feed",
  "granularity": "trade",
  "quote_currency": "USD",
  "side_format": "signed",
  "columns": {
    "instrument": "symbol",
    "event_time_ms": "timestamp",
    "event_order": "sequence",
    "price": "price",
    "quantity": "size",
    "aggressor": "side"
  },
  "instruments": {
    "FUT_A": {
      "files": ["FUT_A/part-01.parquet", "FUT_A/part-02.parquet"],
      "sequence": "contiguous",
      "base_multiplier": 1,
      "known_gaps": []
    }
  }
}
```

| Field | Accepted values and checks |
| --- | --- |
| Time | Nonnegative integer UTC epoch milliseconds, or a UTC Arrow timestamp exactly representable in milliseconds. |
| Order | Nonnegative integer. `contiguous` requires increasing IDs and marks jumps as gaps. `monotone` requires increasing IDs but allows jumps. `timestamp_tiebreak` requires strictly increasing order within each millisecond and allows resets at later timestamps. |
| Price and quantity | Finite positive numeric values. Quantity is in base units after the optional positive linear contract multiplier. Dollar flow is side × price × base quantity. Quote units are USD, USDT or USDC. |
| Aggressor | In `signed` mode use integer +1 for a buyer-initiated trade and −1 for a seller-initiated trade. In `buyer_maker` mode use a Boolean, with true denoting a seller-initiated trade. |
| Granularity | Use `trade` or `same_price_same_side_aggregate`. The latter must retain chronological ordering and a single execution price and aggressor side per record. |
| Known gaps | Optional list of half-open UTC millisecond intervals as pairs of integers. Supply provider outages here when the sequence itself cannot reveal them. |

Ordered scans check each execution across batches and file boundaries. Missing declared files, nulls, duplicates, timestamp regressions and ambiguous ties fail preparation. Source hashes bind each declared partition. A monotone sequence or tie-breaker alone cannot establish feed completeness. The close and event histories affected by detected gaps are handled by the original gap-aware label logic. DIB state follows the observed tape. For CSV or another source, first convert the columns to typed Parquet with an explicit timezone, order and side mapping. OHLCV cannot recover aggressor flow or first-touch execution order. Inverse contracts, mixed currencies and unknown sides require a separate data adapter.

## Preparation and evaluation

- **DIB and label replay.** The builder and independent replay consume normalized trade batches. They check completed bars, tail and continuation state. Chronological trades establish the first barrier touch. Entry is the next execution. Long barriers are +2σ/−1σ, and Short barriers are −2σ/+1σ in log price. σ is the exponentially weighted RMS of 64 DIB log returns with a 16-bar half-life. Expiry after eight subsequent completed bars is a valid zero. Unresolved heads retain a null label and false mask. Every label is checked against an independent trade-passage calculation.
- **Chronological training.** Supply an explicit UTC cutoff. Training decisions precede the cutoff, and each active training event must resolve strictly before it. A crossing head is censored independently. Validation decisions at or after the cutoff may use earlier close observations as warm-up. This forward split has no post-validation training segment. Indexed windows are constructed per minibatch from per-instrument close arrays. Event tables and close arrays for one configuration must fit in RAM. Label preparation streams trades and holds several completed bars at a time. A bar exceeding `--max-bar-trades` (default 5,000,000) stops preparation with an error. Raise this explicitly if memory permits.
- **Training and restart.** The default is FP32 AdamW, peak LR 0.0003, 5% warm-up then cosine decay to 0.00003, batch size 256, 12 epochs and seed 2026. The final epoch is retained. Only epochs, batch size, seed, device, condition and split are exposed. The shared model uses PCGrad. A single-task model uses only its own valid labels. Uniqueness is recomputed from each task's eligible training events, with equal planned total weight per represented asset. Epoch logs include realized minibatch weight shares and effective sample size. Repeat the same command and output path to recover at the last completed epoch. Resume only training directories you trust: local `last.pt` includes optimizer and RNG state.
- **Research evaluation.** Optionally run `quant-patchtst cross-validate --dataset prepared --dib-config fixed5k --condition shared --development-end 2024-01-01T00:18:30Z --out cv`. The same interface is available as `cross_validate(dataset, dib_config, condition, development_end, output)`. It uses eight common UTC groups before the exclusive development boundary, all 28 test pairs, and seven prescribed paths. It protects pooled test events for either valid head and the exact 96 input closes in each asset. Empty tests and untrainable folds are reported explicitly. Paths require one prediction per expected key. Budget up to 28 fits per condition/configuration, compared with one for chronological validation. Compact synthetic tapes may concentrate all eligible samples in a single group. Use the chronological trainer for the model you distribute.

## Inspect and share artifacts

| Location | Contents |
| --- | --- |
| `prepared/dataset.json` and `dataset.sha256` | Source mapping and hashes, generation IDs, per-stream class support, invalidity reasons, gap counts, replay outcomes and artifact checksums. |
| `prepared/<instrument>/` | Normalized trades and per-configuration completed bars, open-tail state, approved-schema labels and window indices. |
| `run/run.json`, `run/<condition>/`, `run/completion.json` | Data/split/code/runtime identities, model state, epoch logs, keyed validation logits, metrics and completion checksums. |
| `models/manifest.json`, `*.safetensors`, `export_receipt.json` | Portable inference package and checkpoint-to-export parity receipt. No training pickle is distributed in the bundle. |

Multiple training runs can share a bundle. Use repeated `--run` arguments, and optionally repeated `--select fixed5k/shared` selectors. Every selected configuration/condition pair must identify a single fit. Each model records its own training roster, input sources, split, settings, source checkpoint SHA-256 and exported weight SHA-256. The export verifies CPU logits against training-side probes. When receiving a bundle from another developer, obtain the expected manifest SHA-256 independently and pass `ModelCatalog.open(path, expected_sha256=digest)`. The official `final-v1` release has its own pinned digest and mandatory 15-model roster.

To repeat the external acceptance exercise, copy [verify_workflow.py](../examples/custom_training/verify_workflow.py) outside the repository, activate the installed environment, set the DIB interpreter, and run `OMP_NUM_THREADS=1 python -I verify_workflow.py new-output-directory`. Add `--cuda` to train a shared GPU model and compare its exported predictions with the checkpoint probes. The script creates all of its own trades.

For numerical CUDA comparisons, use the process settings in the verification script, including deterministic operations and TF32 disabled for both matmul and cuDNN. The inference API preserves the application’s process-wide math settings. GPU logits can otherwise differ from the reference even with FP32 weights.
