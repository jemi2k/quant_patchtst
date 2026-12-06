# Release qualification

The Python library and the standalone workstation have independent version numbers. These checks used synthetic events, the packaged January 2020 ETH recording or pre-cutoff model probes. User acceptance on a second computer is a separate test.

| Product or check | Observed result |
|---|---|
| Python library 0.3.0 | In a fresh Linux Python 3.10.12 virtual environment outside the checkout, the wheel and both extras installed from a local dependency wheelhouse. `pip check` passed. All 15 official models produced finite CPU scores. The wheel rebuilt from the sdist matched all 60 package files and five installed data files of the original wheel. |
| Custom training and simulation | Two instruments, 48,000 synthetic executions, full DIB warm-up, chronological validation, one shared CPU epoch, 1,216 sample visits and five optimizer updates. The exported model reloaded. Official-model book replay produced 11 fills and custom-model trade-only replay produced 188, each from 257 signals. These test counts carry no financial interpretation. |
| Linux workstation 0.4.0 | The installed archive matched 22,377 regular files and 189 internal symlinks. Native X11 and offscreen runs recovered the same 116 completed bars, open tails and two fixed5k predictions as uninterrupted replay. The reference contains 248,000 trades. [Original Linux qualification](../workstation-v1/README.md) |
| Windows workstation 0.4.1-rc2 | The setup CRC passed. All 20,169 installed application payload paths matched the portable ZIP byte for byte. Both PSF x64 interpreters, the model bundle and recording were inspected. A native Windows 11 x64 client run is outstanding. The hosted Windows Server check uses its own receipt. [CI runs](https://github.com/jemi2k/quant_patchtst/actions/workflows/windows-release-check.yml) |
| Regression | 61 source tests passed on the Linux development host, including lock contention and a local HTTP/WebSocket test. |
| Production feeds | REST exchange discovery returned 451. Both WebSocket handshakes returned 101. The full live acceptance check received zero production frames. [Diagnostic record](binance-endpoints.json) |

The original library wheel came from revision `06d8d614ab6ac22e53b48d6291f419296d7e2966`. The official model ZIP contains the unchanged manifest and safetensors. The Linux 0.4.0 archive retains the qualified Anaconda-based environments. The Windows candidate uses PSF embeddable CPython 3.10.11 and 3.8.5, CPU PyTorch 2.7.1, PySide6 Essentials 6.8.3 and modern PyArrow 20, with PyArrow 17 in the DIB worker. It was assembled with NSIS 3.08. An older Linux extractor reported ten NSIS decoding errors. An independent offset/CRC check decoded all application members and compared them with the portable ZIP. These checks establish payload integrity. The native installer and GUI require a Windows run.

[Machine-readable local receipt](receipt.json) · [Independent installation checks](../../docs/INSTALLATION_TESTS.md) · [Linux runtime inventory](../workstation-v1/runtime-lock.json) · [Windows build inputs](../../packaging/workstation/windows-inputs.json) · [Model license](../../docs/licenses/MODELS.md)
