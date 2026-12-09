# Quant PatchTST for Windows · 0.5.0-rc3

Run the x64 setup executable, or extract the entire portable ZIP and start **QuantWorkstation.exe**. Verify the download against the accompanying SHA256SUMS with `Get-FileHash -Algorithm SHA256`. Setup installs a separate versioned shortcut. The application stores its chart and capture state under the current user's local application data directory. The standalone package includes CPU PyTorch, the DIB interpreter, all 15 official weights, the chart engine and the ETH recording.

### Try the recording

1. Select **Recorded ETH replay** from the source menu. It verifies 248,000 January 2020 Binance aggregate trades and reconstructs all five DIB streams. The initial chart ends at the 96th fixed5k bar. ETHUSDT is the instrument available in this recording.
2. Select **Shared** and **Fixed 5k**, then **Generate Signals**. The recording advances through the remaining trades. Green and red markers identify available task scores at a decision. Click a marker for the model, decision UTC, input indices, window checksum and both available scores. Every click scores one window. A second click replaces the current setup. A completed replay can be reopened to watch the sequence again.
3. Switch between DIB and time bars. Choose Candles, Line or Area, zoom with the wheel and drag to inspect history. **Latest** returns to the current bar. The time-candle tooltip retains the original DIB decision timestamp. Hovering shows UTC and OHLC. Only fixed5k accumulates 96 bars in this short recording; the other configurations show their available bars and warm-up counts.

### Observe a live instrument

The application opens in **Binance USD-M · Live** and starts capturing trades and building bars before a model is selected. The searchable list comes from public exchange information. Only trading USDT perpetuals are eligible. Instruments in the currently selected model's training roster appear first. Selecting another opens its own continuity-checked capture. Historical time candles come from public Binance klines. The latest candle is refreshed approximately every two seconds, subject to exchange limits and network delay. On live startup the application captures WebSocket trades and requests older aggregate trades by ID. Each REST page must match its right-hand overlap, including the earliest captured execution. The qualified worker checks the actual completed-bar count. A verified prefix is attached before the first worker ordinal is committed. Existing processed generations resume through normal continuity checks. If REST history is unavailable, warm-up continues on the verified tape. Switching instruments disconnects the previous subscription; returning requires verified overlap or a new generation before predictions can resume.

**Model bundle…** opens an official or custom ModelCatalog directory. Controls reflect the models it actually contains. The packaged runtime uses CPU inference. CUDA requires a compatible CUDA-enabled PyTorch environment and driver. No account credentials are required. A regional HTTP 451, stale feed or sequence gap is displayed in the workstation. A recovered or late prediction retains its recorded origin and decision time.

Scores are uncalibrated model outputs. Each available head has a marker; its presence does not indicate that a score crossed a trading threshold. Displaying time candles never changes the 96 completed DIB closes used by the model.

Use **+** to open a second chart for the same instrument. Set its interval, DIB configuration and style independently. Each click scores the latest 96 completed DIB closes. A decision between closes uses the last completed window for both inference and 64-return EW-RMS volatility (16-bar half-life). Entry is the first verified aggregate trade after the click’s captured trade ID, including an execution in the same millisecond. Clicking again within the same DIB can produce the same scores and a new entry.

**Apply Long** and **Apply Short** independently show or hide a visual setup on both charts. The vertical line and dot identify entry, green shading marks the target region and red shading marks the stop region. The panel records the first observed barrier touch for each head. A surviving setup expires at the close of the eighth subsequent DIB in the model configuration, after checking that closing trade. Replacing or resolving a setup clears its applied levels. An unfinished recorded event is identified as incomplete at the end of the tape. Time-chart and display settings have no effect on evaluation.

### Qualification

The installer and portable archive are a Windows review candidate. For an independent check, run the recording on a clean Windows 11 x64 client, then repeat after closing the window. To exercise the installed UI programmatically, run the following from the extracted application directory in PowerShell:

```powershell
$env:QUANT_PATCHTST_DIB_PYTHON = (Resolve-Path .\dib\python.exe).Path
.\runtime\python.exe -IB .\qualify_chart.py --bundle .\models\final-v1 --output "$env:TEMP\quant-chart-check.json"
```

Review the generated receipt before reporting platform qualification. Public live connectivity requires an exchange-permitted network and successful receipt of real market frames.

When a live stream is quarantined, the status row offers **Restart DIB warm-up**. This seals the old generation after confirmation and starts a new one. A gap-free 96-bar window from the new generation is required before another score is eligible.
