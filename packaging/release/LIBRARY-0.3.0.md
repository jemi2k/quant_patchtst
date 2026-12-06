# Quant PatchTST Python library 0.3.0

This release contains the reviewed inference, custom-data training and historical simulation library. The wheel is the original 0.3.0 build. Its package payload matches the wheel rebuilt from the source distribution. The separately versioned workstation has its own installer and qualification process.

Use Python 3.10 or later. The independent package check used a new Python 3.10.12 virtual environment on Linux x86-64 with CPU PyTorch 2.7.1. The default inference device is CPU. Install a CUDA-enabled PyTorch build appropriate for your driver to request CUDA.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install ./quant_patchtst-0.3.0-py3-none-any.whl
```

Activate on Windows with `.venv\Scripts\Activate.ps1`. On Linux the optional extras install with `python -m pip install './quant_patchtst-0.3.0-py3-none-any.whl[train,simulation]'`. Preparation uses the separately pinned Python 3.8 DIB worker. The training guide includes an end-to-end two-instrument synthetic example. CPU inference accepts one instrument's 96 consecutive completed DIB closes and returns named, uncalibrated task scores. The library works with custom bundles. The separate official ZIP contains all 15 MIT-licensed model weights. Extract it with `python -m zipfile -e quant-patchtst-models-final-v1.zip .` and open `ModelCatalog.open("final-v1")`. The license accompanies the unchanged ZIP. The historical research dataset is separate.

- [Inference and model loading](https://github.com/jemi2k/quant_patchtst/blob/master/docs/INFERENCE.md)
- [Prepare, train and export](https://github.com/jemi2k/quant_patchtst/blob/master/docs/CUSTOM_TRAINING.md)
- [Historical simulation](https://github.com/jemi2k/quant_patchtst/blob/master/docs/SIMULATION.md)

Verify downloaded assets against the accompanying SHA256SUMS. Retain the project license and third-party notices with the wheel.
