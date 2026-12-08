# Independent installation checks

Use a clean user account on a second machine. Record the OS, architecture, product version, asset digest and which checks you ran. Choose a [published release](https://github.com/jemi2k/quant_patchtst/releases) and use its own checksum file. The [download verification record](../qualification/public-release/downloads.json) gives direct links, byte counts and SHA-256 values for every asset.

## A. Python library 0.3.0

1. Download the 0.3.0 wheel, official model ZIP, manifest and checksums into a new directory. Verify the files before extracting. On Linux use `sha256sum --check --ignore-missing SHA256SUMS`. In PowerShell compare `Get-FileHash -Algorithm SHA256 .\filename` with the specific digest. The built-in official manifest digest is `a07119d1938d83979598bb7ca68031c004ec99bbc01d9ff6193bffaa3624fda4`.
2. Create a fresh environment with a supported Python and install the downloaded wheel. For a Linux CPU-only install, first install a compatible CPU build of PyTorch. CUDA is optional. Follow the [inference guide](INFERENCE.md). Extract with `python -m zipfile -e quant-patchtst-models-final-v1.zip .`.
3. From outside a source checkout run the following. Each of the 15 models should load from the extracted bundle. A shared model returns two finite scores. Independent models return one.

```python
import numpy as np
from quant_patchtst.inference import ModelCatalog

catalog = ModelCatalog.open("final-v1")
assert len(catalog.list_models()) == 15
for config, condition in catalog.list_models():
    model = catalog.load(dib_config=config, condition=condition)
    result = model.predict_from_closes(closes=np.linspace(100, 101, 96))
    assert set(result.scores) == ({"long", "short"} if condition == "shared" else {condition})
    assert all(np.isfinite(score).all() for score in result.scores.values())
    print(config, condition, {k: float(v[0]) for k, v in result.scores.items()})
```

4. On Linux install the training/simulation extras. Use the [synthetic training example](CUSTOM_TRAINING.md) to prepare two instruments, fit a one-epoch model and export a custom bundle. Then run the [simulation example](SIMULATION.md) on its synthetic events and inspect fees, fills and equity. Building DIBs from scratch requires the isolated worker. All examples run without the research data.

## B. Standalone workstation

1. Verify the platform download against its SHA-256. On Linux x86-64, use the archive and per-user installer described in the [workstation guide](WORKSTATION.md). On Windows 11 x64 use the per-user setup EXE, or extract the entire portable ZIP into a short local path and open `QuantWorkstation.exe`.
2. Disconnect the network for the first run. Launch via the installed shortcut. Under Models verify that the official catalog lists five DIB configurations with shared, Long and Short conditions. Select fixed5k / shared on CPU.
3. In Dashboard use **Preview recorded window**, then **Start observation** for the January 2020 ETH recording. Check Markets, DIB Monitor, Signals and Monitoring. The full recording contains 248,000 trades and yields 97 fixed5k bars with two eligible window predictions.
4. Close and reopen the application using the same state path. Check that the same decisions remain and replay introduces no duplicates. Leave recordings outside the installation directory. For the Windows maintainer test, the supplied PowerShell probe installs into a fresh account, opens the actual Qt UI, kills its backend mid-bar, compares recovered bars and scores, exercises the shortcut, and checks uninstallation. Record the outcome separately from manual user observations.
5. On an exchange-permitted network only, follow [live qualification](CONNECTIVITY.md). Record REST discovery, actual trade/mark frames and synchronized depth separately. An offline pass leaves live connectivity unqualified.

Keep the external user's observations separate from the project's [internal Linux receipt](../qualification/workstation-v1/receipt.json). A Windows build on Linux or an automated test on Windows Server does not qualify a clean Windows 11 desktop.
