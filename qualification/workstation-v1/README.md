# Linux workstation qualification

The installed native launcher, recorded-market replay, checkpoint recovery and earlier-phase regressions passed. Production market-data qualification is **pending**. On December 5, 2026 Binance rejected the public exchange-information request from the qualification host with HTTP 451. The check received zero production frames. The connector's REST and WebSocket integration tests used a scripted local exchange.

| Check | Observation |
|---|---|
| Installation | The user installer ran outside the checkout in a fresh temporary home. All 22,377 regular files and 189 internal symlinks in the distribution matched the installation. The native X11 launcher mapped a window, created local storage and exited normally on window close. |
| Recorded-market recovery | The frontend replayed 248,000 consecutive ETH trades from January 2020. On X11 the backend was killed at execution count 209,920, with 95 completed fixed5k bars and 354 trades in the next bar. All 116 completed bars across five configurations, every final open tail, both fixed5k inputs and both sets of logits and scores matched uninterrupted replay exactly. A separate offscreen test killed the backend at count 209,408. |
| First prediction | The raw-tape replay's first eligible prediction matched the independent preview from 96 historical DIB closes, at ETH aggregate ID 1,318,912. The recording generated 97 fixed5k bars, eight fixed10k, four fixed20k, two fixed28k and five adaptive bars. |
| Numerical parity | The qualification compared bars, timestamps, thresholds, input ordinals and tails with the historical builder. The historical worker also ran the independent DIB replay. |
| Device and load | CPU and RTX 4090 inference agreed to a maximum absolute logit difference of 5.97 × 10⁻⁷ (rounded up) for all 15 official models and one custom shared model. A separate seven-instrument synthetic workload processed 168,000 trades through 35 DIB streams at approximately 7,173 input trades per second on this host. This measures local capture and DIB processing; live network throughput remains unmeasured. |
| Regression tests | 60 passed across inference, custom training, simulation and workstation tests. Loopback exercised actual HTTP and WebSocket transports, a forced disconnect, REST trade repair, mark/funding messages and L2 snapshot synchronization. |
| Research view | The reader verified the saved Phase 7 synthetic book-mode report and loaded its 17 equity observations and 11 fills. |

[Receipt and artifact hashes](receipt.json) · [Native X11 restart](restart-native.json) · [Offscreen restart](restart-offscreen.json) · [Device and load](device-and-load.json) · [Production connection attempt](public-feed.json) · [Runtime lock](runtime-lock.json)

## Repeat the checks

Use an installed workstation, a temporary state directory and the qualification scripts in this checkout. The portable build includes CPU PyTorch. GPU comparison uses the developer installation with CUDA PyTorch and an actual custom bundle. The public check exits with status 2 when its acceptance criteria are unmet and records the cause. It uses public market endpoints and temporary storage.

```sh
workstation="${XDG_DATA_HOME:-$HOME/.local/share}/quant-workstation-0.4.0"
QT_QPA_PLATFORM=offscreen "$workstation/runtime/bin/python" -IB \
  packaging/workstation/qualify_linux.py --output /tmp/restart.json
SSL_CERT_FILE="$workstation/runtime/lib/python3.10/site-packages/certifi/cacert.pem" \
  "$workstation/runtime/bin/python" -IB packaging/workstation/qualify_live.py \
  --seconds 45 --output /tmp/public-feed.json
```

For build and first-launch instructions see the [workstation guide](../../docs/WORKSTATION.md). Platform testing used a single Linux x86-64 host with a clean temporary installation, native X11 and Qt offscreen. Live acceptance requires an exchange-permitted connection with recent trades, mark events and a synchronized order book on each of the seven instruments.
