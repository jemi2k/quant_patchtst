# Quant Futures Workstation

The Linux desktop observes seven Binance USD-M perpetual futures, constructs five DIB streams for each instrument, and scores completed windows using a selected local model. A historical research report can also be inspected in the Research view.

## Install and launch

On a Linux x86-64 desktop, extract the release and run its installer once as your own user. Allow about 2 GiB for the application plus space for recordings. Launch **Quant Futures Workstation** from the application menu.

```sh
tar -xzf quant-workstation-0.4.0-linux-x86_64.tar.gz
./quant-workstation-0.4.0/install.sh
```

The installer places the application under the XDG user data directory. It also prints the standalone launcher path. The release carries Qt 6.8, CPU PyTorch, both Python runtimes, the qualified numerical dependencies and the 15 verified official inference weights. It uses the host's Linux graphical session and system graphics libraries. Installation and offline replay require no exchange credentials or network. For a developer-controlled CUDA environment, install the wheel's `desktop` extra alongside compatible CUDA PyTorch and point `QUANT_PATCHTST_DIB_PYTHON` to the bundled `dib/bin/python`. Choose CUDA explicitly in Models. The portable release defaults to CPU.

## First observation

1. Open **Dashboard** in **Recorded ETH · January 2020**. **Preview recorded window** runs fixed5k inference on the first 96 verified closes immediately. **Start observation** independently rebuilds all five configurations from 248,000 consecutive ETH aggregate trades, including the full 20,000-execution warm-up. The worker uses the original trade timestamps. The recording receipt identifies the source Parquet, DIB generation and exact aggregate IDs. An alternative two-instrument synthetic replay exercises the same pipeline.
2. In **Models**, open the included official directory or a Phase 6 custom bundle. Choose the configuration, shared or independent task head, and device. Settings accepts an optional trusted custom manifest SHA-256. Selection applies to future bar completions. Each 96-bar window contains one instrument. Changing models leaves prior signals attributable to their own bundle and weight hashes.
3. Switch to **Live · Binance USD-M**, select a model and choose **Start observation**. Markets displays observed trade, depth and mark data. DIB Monitor displays warm-up, open-bar imbalance, threshold and completed bars. Signals displays named, uncalibrated logits and scores with window provenance. A first live prediction requires 96 consecutive completed bars in the selected configuration. Calendar time to eligibility depends on order flow.
4. **Monitoring** shows socket status, last receipt, reconnects, capture location and incidents. **Research** checks a saved Phase 7 report's manifest and output hashes before showing fills, costs and its historical equity curve. **Settings** controls data storage, model location and diagnostics.

## Continuity and recovery

Qt communicates with its child backend using bounded, versioned messages on inherited pipes. The independent backend supervises one isolated DIB worker. Model loading, numerical processing and inference run outside the Qt event loop. A single writer lock protects each mode's database. Archive, synthetic and live state occupy separate directories.

SQLite WAL with full synchronization commits original messages, local receipt time and a SHA-256 digest before the normalization cursor advances. Aggregate ID orders executions; exchange transaction time supplies the DIB timestamp. WebSocket exchange event time is recorded separately. Archive trades and REST repairs supply transaction time only. Identical retransmissions count once. A conflicting ID or regressing transaction time quarantines its generation. The UI suppresses current scores while the trade feed is stale, recovery is pending or the worker is behind.

A reconnect requires agreement between a REST aggregate-trade sequence, the last accepted trade and a buffered WebSocket endpoint. A gap exceeding the 20,000-ID repair bound, unavailable history or conflicting overlapping data requires operator review. **Start new generation** seals the old tail and starts a fresh warm-up. Bars and input windows never span generations. The first observed trade establishes a local start; a cold-start stream has its own history and threshold state.

Depth synchronization opens the stream before requesting the 1,000-level snapshot. It checks the initial update range and every subsequent previous-update ID. A broken sequence triggers a new snapshot. Stale depth and mark values disappear from Markets. The rate accompanying a mark is the exchange's published funding-rate field. No payment or position is inferred from it. Trade continuity governs predictive eligibility independently of L2 and mark availability.

The worker calls the same historical DIB kernel for each configuration. It saves numeric state periodically, including both rolling buffers and the open bar. After a restart, it verifies the checkpoint hash and kernel identity, replays intervening trades and checks committed bar and tail values. Derived bars, cursors and inference jobs commit together; each prediction commits together with removal of its job. The unique prediction key includes generation, DIB configuration, decision index and model identity. Records distinguish recorded, live and catch-up decisions. The capture journal grows with activity. Monitor free space and preserve the entire session directory when the app is stopped.

## Qualification and build

The release qualification runs an installed Qt frontend, forcibly kills its backend mid-bar, relaunches it, and compares the full uninterrupted and recovered histories. The source tests also compare every emitted bar, execution ordinal and tail with the historical builder and independent replay. For development, run the following with a qualified DIB interpreter available.

```sh
QUANT_PATCHTST_DIB_PYTHON=/path/to/dib/bin/python python -m unittest discover -s tests -p test_workstation.py -v
/path/to/workstation/runtime/bin/python -IB packaging/workstation/qualify_linux.py --output /tmp/workstation-result.json
```

The build script takes CPython 3.10 and qualified 3.8 conda prefixes, pinned legacy wheels, the official CPU PyTorch wheel, the project wheel, an extracted libxcb-cursor0 package and the verified official model bundle. See `packaging/workstation/build_linux.py --help` and the release's `runtime-lock.json`. This milestone supports local Linux observation and prediction. Live feed availability depends on the network and the exchange's jurisdiction policy.

The connector follows Binance's [USD-M WebSocket routing](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/Connect) and [local order-book synchronization](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/How-to-manage-a-local-order-book-correctly).

## Windows 11 x64 release candidate

The Windows CPU package uses PSF's x64 embeddable CPython 3.10.11 for the Qt application and 3.8.5 for the isolated numerical worker. It includes the model bundle and recording. The per-user installer places a versioned application under Local AppData and creates Start Menu and desktop shortcuts. The portable ZIP launches through `QuantWorkstation.exe` after extraction. Settings use the current user's Qt settings and recordings use the local application data directory. Choose a separate recording directory if desired. Quit the application before uninstalling through Windows Settings. The uninstaller removes its own installed files and leaves external recordings alone.

The 0.4.1-rc1 candidate requires a native Windows 11 x64 clean-machine test. The Linux receipt applies to the prior Linux 0.4.0 build. Both desktop distributions use CPU inference. See the [independent checklist](INSTALLATION_TESTS.md) and [binary distribution notices](licenses/THIRD_PARTY.md).
