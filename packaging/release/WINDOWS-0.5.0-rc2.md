This Windows 11 x64 pre-release adds three changes to the accepted rc1 workstation.

- The Long and Short panels show uncalibrated model scores as percentages. Take-profit and stop-loss prices use the training-label convention and appear once the first subsequent aggregate trade is observed. Apply each pair independently as chart levels.
- Use **+** to open a second chart on the same instrument and feed. Each chart has independent Time/DIB, interval and Candles/Line/Area controls.
- Live startup requests historical aggregate trades to warm the qualified DIB worker. Verified overlapping trade IDs link historical pages to the captured live stream. The model requires 96 continuous completed bars. If historical retrieval fails, the status explains why warm-up continues on verified trades.

Download the per-user installer, or extract the entire portable ZIP and launch **QuantWorkstation.exe**. Both include the CPU runtime, isolated DIB worker, 15 official models and recorded ETH replay. The binaries are unsigned. Live access requires an exchange-permitted network. Windows 11 installation and visual acceptance for this candidate are pending.

[Windows chart guide](https://github.com/jemi2k/quant_patchtst/blob/workstation-v0.5.0-rc2/docs/WINDOWS_CHART.md)
