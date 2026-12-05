# Historical futures execution simulator

Replay a local event tape or prepared DIB stream against a model loaded by `ModelCatalog`. The simulator runs one model and strategy configuration against a common linear futures portfolio. A shared model supplies two independent sigmoid scores; an independent model supplies its single named score. Each signal uses one instrument’s last 96 consecutive completed DIB closes. The strategy never receives future labels.

## Quick start

For the downloaded library wheel, run `python -m pip install "./quant_patchtst-0.3.0-py3-none-any.whl[simulation]"`. Alternatively install from source with `python -m pip install '.[simulation]'` from the checkout. This includes the Parquet reader and the dependency of the original research content-hash verifier. Models are distributed separately. To generate the two-instrument synthetic example **from scratch**, install `.[train,simulation]` and select the [qualified DIB worker](CUSTOM_TRAINING.md). An existing Phase 6 synthetic prepared dataset can be reused with `example --prepared /path/to/prepared`. Running a simulation over prepared data or a captured tape requires no worker.

```sh
export QUANT_PATCHTST_DIB_PYTHON=/path/to/dib-worker/bin/python
export OMP_NUM_THREADS=1
quant-patchtst-sim example --out demo
quant-patchtst-sim run --bundle ./final-v1 --dib-config fixed5k \
  --condition shared --config demo/book.json --events demo/events.jsonl --out book-run
quant-patchtst-sim run --bundle ./my-custom-bundle --dib-config fixed5k \
  --condition shared --config demo/trade_only.json --events demo/events.jsonl --out trade-run
```

The example creates trades, builds DIBs through the existing Phase 6 pipeline, then generates an explicitly ordered synthetic capture with two-level books, absolute updates, quotes, marks and periodic funding. Its thresholds deliberately exercise order placement. The results are software demonstrations. Use a new output directory for each run. Replace the bundle path and selectors with any condition actually present in the catalog.

```python
import json
from pathlib import Path
from quant_patchtst.inference import ModelCatalog
from quant_patchtst.simulation import BacktestConfig, Backtester, MarketData

model = ModelCatalog.open("./my-custom-bundle").load(
    dib_config="fixed5k", condition="shared", device="cpu"
)
config = BacktestConfig(**json.loads(Path("demo/trade_only.json").read_text()))
with Backtester(model, config, MarketData("demo/events.jsonl")).run() as results:
    print(results.summary["execution_mode"], results.summary["fills"])
    results.save("my-replay")
```

A caller can pin an independently obtained bundle digest with `--expected-sha256`. The official release retains its built-in pin. The simulator supplies raw closes to `predict_from_closes` and leaves logging and RevIN to the established inference path.

## What the existing archive supports

The project inventory contains 469 canonical monthly aggTrade Parquets for seven instruments, 35 published DIB streams, compressed aggTrade archives, two raw-trade audit archives and daily kline/notional audit summaries. The stored trade columns identify price, base quantity, aggressor, millisecond transaction time and aggregate/raw execution IDs. The inventory contained no sequenced L2 snapshots and deltas, timestamped BBO tape, historical settlement rates or mark-price feed. A traded price alone does not identify the prevailing spread or executable size.

Additional Binance sources include funding settlement history and mark-price candles. A candle close is available at its close time and cannot establish the intrabar mark path. Historical L2 replay needs a synchronized capture retaining price levels, absolute quantities and update continuity. A present-day book snapshot or an aggregate depth statistic cannot recover an earlier book. Availability must be verified for the intended instrument and dates. The simulator performs no downloads. [USD-M market data](https://developers.binance.com/en/docs/catalog/core-trading-derivatives-trading-usd-s-m-futures/api/rest-api/market-data) · [Binance local order-book protocol](https://developers.binance.com/en/docs/products/derivatives-trading-usds-futures/websocket-market-streams/How-to-manage-a-local-order-book-correctly) · [Binance public archives](https://data.binance.vision/)

## Three input routes

1. **Unified capture.** Pass `--events events.jsonl`. Every record carries `asset`, `kind`, `ts` (UTC epoch milliseconds) and `seq` (nonnegative integer). The pair `(ts, seq)` must increase strictly across the file. Sequence within a millisecond must come from a common ordered capture or other source evidence. A strategy may use a trade’s attached completed-bar marker only after consuming that execution. For externally tagged tapes the provider is responsible for the original DIB computation and declaring gaps.
2. **Phase 6 prepared directory.** Pass `--prepared prepared`, or construct `MarketData("prepared", prepared_config="fixed5k", supplement="aux.jsonl")`. The reader verifies the manifest checksum, canonical trade file and selected bar file hashes; accumulates `num_trades`; reconciles each bar’s close timestamp and price against its last execution; and accounts for the residual tail. Tail trades can execute already-submitted orders. They never form a decision bar. It reads no forward label columns.
3. **Original research tape.** Use `--research-root ./data --month 2020-01` with a single original USDT instrument, or `ResearchMonth("./data", "2020-01")`. Supply a config whose full simulation interval lies in that month. The reader selects the generation in the approved-v2 freeze, verifies its bar hash and the selected month’s decoded Parquet content hash, and uses frozen monthly counts to map execution ordinals to DIB ends. Documented equal aggregate IDs retain their distinct physical rows. Uncertain trades and ID gaps break feature history. A DIB spanning the start of the selected month is excluded from warm-up. This adapter is restricted to original development months through September 2025. Using a final refit there is an **in-sample replay**. No trading result on that history is part of Phase 7 acceptance.

Both Parquet routes accept `--supplement aux.jsonl` for ordered quote, depth, mark, gap or funding events. Per-instrument IDs cannot establish order across independently captured feeds. The merger rejects equal milliseconds across such streams. Use the unified route when the capture actually provides common ordering. The simulation validates time ordering to EOF and rechecks source hashes before publishing. Supply finite, bounded input partitions. Window warm-up uses only preceding events from the supplied sources.

### Unified event fields

| Kind | Additional fields |
| --- | --- |
| `trade` | Positive `price` and `quantity` in **base units**. Optional Boolean `gap` flags a break immediately before the print. Optional `bar` object contains `dib_config`, `generation` and consecutive zero-based `index`. Its close is the observed trade price. |
| `snapshot` | Integer `update_id`, full `bids` and `asks` arrays of `[price, quantity_in_contracts]`. |
| `depth` | `previous_id`, advancing `update_id`, `bids` and `asks`. Quantities replace the prior level; zero removes it. The adapter must align the initial snapshot and any exchange-specific bridging message before emitting this normalized chain. |
| `quote` | Positive, tick-aligned `bid` and `ask`. Used as an observed price reference in trade-only mode when fresh. |
| `mark` | Positive `price` from a distinct mark series. |
| `funding` | Signed decimal `rate` at its settlement timestamp. Optional positive `mark_price` supplies the settlement mark at this event. |
| `gap` | Instrument tape discontinuity. Cancels outstanding intent, invalidates the book and clears the 96-close history. The first affected DIB is excluded. |

## Strategy, clocks and execution

The built-in strategy emits a target in contracts. Configure thresholds separately, a simultaneous-hit policy (`flat`, `hold`, `long` or `short`), and a neutral policy (`hold` or `flat`). A missing head cannot trigger. Reversal can cross zero in one order or close the existing position first. An optional `max_holding_bars` exits after the configured number of subsequent DIB completions. Position size and caps are explicit. These rules are separate from triple-barrier research targets.

Each instrument has at most one outstanding order. New targets are recorded while that order is pending and are reconsidered at the next signal. The clocks are decision → submission after decision latency → venue arrival after network latency. At an arrival-time tie, recorded events take precedence. Execution uses the first eligible matching event **strictly later** than arrival and **strictly before** expiry. TTL is measured from arrival. A gap, expiry or end of replay cancels the remainder. Ledger entries distinguish scheduled, submitted, arrived, rejected, partial, filled and cancelled orders. Pending orders do not reserve collateral. Each actual fill must pass the portfolio risk check in source order.

| Mode | Eligible event and fill model |
| --- | --- |
| **Book** | A valid sequenced L2 book must cover arrival. Reachable price levels and sizes are recorded at arrival. The first subsequent depth update or snapshot confirms executable quantity at those same levels, capped by the initial allocation. A limit already passive at arrival is cancelled. Market orders walk the opposing side in price order. Marketable IOC limits stop at their limit. Excess quantity is cancelled. Repeated unchanged sizes cannot refill the simulator’s already-consumed depth. Historical size increases add capacity, and reductions remove available size first. A discontinuity, stale book or crossed market blocks matching until a suitable snapshot. |
| **Trade only** | On the next print, assumed fill capacity is the configured participation fraction of printed base quantity, converted to contracts and rounded down to lots. A fresh optional BBO sets midpoint and half-spread; otherwise the print anchors the explicitly configured half-spread in basis points. Adverse slippage and impact assumptions are added and execution is rounded adversely to a tick. This is a sensitivity model. Printed volume is no guarantee that an order could have received it. |

All fills are taker fills. An IOC limit that cannot immediately cross is cancelled. Neither mode estimates queue priority or generates resting maker fills. Book spread cost is midpoint-to-touch; book walking beyond the best displayed price is slippage. The historical book is exogenous. No persistent market-impact response to hypothetical orders is modeled.

## Contract, valuation and risk

The generated configuration files give complete runnable examples. Specify the contract’s base multiplier, quote currency, tick, lot, quantity precision, minimum quantity and notional, fee schedule, permitted leverage, constant maintenance rate, funding cadence/anchor and position cap. All instruments must share one collateral currency (USD or USDT). Minimum quantity and notional are checked on submitted size using the decision print. Partial executions may be smaller than the order minimum. Ledger monetary values are decimal strings.

For signed contracts `q`, base multiplier `m`, average entry `a` and reference `p`:

- Signed notional is `q × m × p`. Unrealized PnL is `q × m × (p − a)`. Adds use the base-weighted average entry. A reduction realizes the closed quantity times the signed price change and multiplier. A reversal closes the old position before opening the new leg.
- Cash equals starting collateral plus realized PnL plus signed funding cashflows less fees. Equity adds all unrealized PnL. Gross exposure is the sum of absolute notionals; net exposure sums signed notionals.
- In `valuation="mark"`, initial margin is the sum of absolute marked notionals divided by each contract’s leverage. Available balance is equity less initial margin. Maintenance is the sum of absolute notionals times configured maintenance rates. Proposed risk increases must satisfy position, gross-notional and available-collateral limits after fill price and fees. Genuine reductions can proceed under stress. A maintenance breach is recorded; the simulator never invents a liquidation fill. Tiers, isolated margin, insurance funds and ADL are outside this model.
- In `funding="historical"`, every configured settlement in the half-open run interval must be observed exactly once. Cashflow is `−q × m × settlement mark × rate`. Source order determines inventory at a settlement sharing a timestamp with a fill. A missing settlement fails the run. Use a segment with a known constant funding cadence. `assume_zero` explicitly records that assumption and rejects conflicting in-period funding events.
- Historical mark accounting requires a fresh mark before entry and throughout exposure. With only prints, the separate `unlevered_trade_reference` scenario uses traded prices for indicative valuation and a fully collateralized gross-exposure budget. It requires leverage one and explicit zero funding. Exchange margin and liquidation-risk fields are unavailable in this scenario.

## Outputs and interpretation

`manifest.json` binds the model metadata and weight hash, market-source hashes, configuration, runtime, simulator source hashes and output checksums. `summary.json` records execution fidelity, data origin, time coverage, costs, risk flags and per-instrument and combined results. Where model provenance supplies a training cutoff, the summary flags a replay that starts before it. An interval after training does not itself establish independent validation.

The streamed JSONL journals contain signals, order transitions, fills, funding cashflows, flat-to-flat round trips, valuation changes with open positions, and data-quality incidents. An open terminal position is valued without a forced sale. Gross PnL already includes execution prices. **Net PnL = gross PnL − fees + signed funding**; the spread/slippage/impact attribution is embedded in execution prices and must not be deducted twice.

Win rate and average return use fully closed position cycles. Cycle return divides net cycle PnL, including allocated fees and funding, by cumulative entry notional. Reversals allocate a fill’s fees across the closing and opening legs. Empty round-trip statistics are null. Portfolio drawdown is peak-to-trough marked equity divided by peak equity on observed valuation changes. Per-instrument drawdown is reported in quote-currency units from its cumulative net PnL contribution. The report flags intervals whose trade tape lacks evidence at either boundary; timestamps alone cannot prove provider completeness. An event-frequency Sharpe is omitted because these observations have irregular durations. Predictive Average Precision belongs to the model evaluation, separate from strategy-level results.

The replay is single-threaded at the event level, with market tapes and audit output streamed in bounded batches. Decimal arithmetic is local to the replay. For numeric reproduction, retain the same inputs, bundle, package, runtime, device and PyTorch math settings. `results.save()` publishes a new complete directory. Results are held in a temporary on-disk journal until saved or closed.
