# Long and Short labels — approved historical specification (v2)

The historical label writer accepts only `APPROVED_CONFIG` from
`data_engine.labels`: 64 completed log returns, exponential half-life 16,
zero-mean RMS, zero added entry delay and an eight-DIB deadline. The same
settings apply to all seven assets and five frozen DIB configurations.

## Decision and volatility

One stream = one asset, DIB configuration and immutable generation. Bar and
trade indices are zero-based. Decision i is observable after the closing
aggregate execution of bar i. The first candidate is i=95. Only 96 consecutive
completed log-closes enter PatchTST; no label-side field is an input channel.

Approved scale: r_i = log(C_i) - log(C_{i-1}). Use the square root of the
weighted mean of the last 64 squared one-bar returns through i, with weights
proportional to 2^(-age/16). This zero-mean variance forecast avoids fitting a
noisy local drift, adapts to changing return size and has finite support.
The return at age 63 has about 6.5% of the newest return's weight. It uses
65 closes, already available in the model's 96. The in-memory implementation
can evaluate a centered estimator on synthetic fixtures; a different estimator
is not accepted by the historical writer.
Zero scale, nonfinite/unrepresentable or coincident barriers invalidate both
targets. Do not fit a minimum sigma or tune labels to class counts.

López de Prado's [Chapter 3](https://www.wiley.com/en-us/Advances%2Bin%2BFinancial%2BMachine%2BLearning-p-9781119482086)
motivates volatility-scaled horizontal barriers and a first-touch or vertical
exit. [RiskMetrics, ch. 5](https://www.msci.com/documents/10199/5915b101-4206-4ba0-aee2-3449d5c7e95a)
describes exponentially weighted squared returns. Event-time returns, the
finite window/half-life, and eight-bar deadline here are research choices;
neither source validates their numerical values for these assets.

## Entry, deadline and causes

Use the first aggregate price in a subsequent completed DIB at or after
decision_time + entry_delay_ms (approved delay 0). The entry ordinal must
strictly follow the decision ordinal. Same-ms entries are possible. Entry
must precede the deadline execution; if no such entry exists, no valid event
is created. This is a next-print benchmark, not a guaranteed fill. The
[Binance archives](https://github.com/binance/binance-public-data#futures)
provide aggregates, not quotes, queue position, latency, or individual fill times.

For entry price P, freeze four levels using decision sigma:

| Task | Target (1) | Stop (0) |
| --- | --- | --- |
| Long | P exp(+2 sigma) | P exp(-sigma) |
| Short | P exp(-2 sigma) | P exp(+sigma) |

Scan executions strictly after entry, including the last execution of bar
i+H. The approved H=8 gives multiple opportunities for a two-one-bar-sigma move,
while bounding overlap to eight future bars. There is no sqrt(H) scale factor.
Even with a nonzero entry delay the deadline is relative to the decision.
Equality counts; an observed price jump through a level counts. Take the
first touch of either level independently for each task. OHLC verifies the
trade partition and rules out impossible crossings; it does not determine
which level was touched first or the execution time. A horizontal touch at
the deadline wins. Otherwise expiry is a **valid zero**, meaning the target
was not reached first by the deadline. It does not mean a money-losing trade.
Both labels may be zero. No balancing, opportunity quotas or third class.

All five DIB configurations use the same event-time parameters; eight bars
do not imply equal clock-time exposure. As a timestamp-only illustration,
before 2025-10-01 UTC the median elapsed decision-close to eighth-close time
on ETH was 0.90 h (fixed5k), 48.32 h (fixed28k), 47.18 h (dynema28k);
on SUI it was 2.16 h, 122.50 h, 125.51 h respectively. These figures are
not event durations, class frequencies, or evidence that H=8 is optimal.

## Integrity and censoring

- Resolve an explicit registry generation. Verify the DIB, metadata and tail
  digests. Verify its chronological monthly input list against canonical
  manifest status/count/content digests. Repartition canonical rows exactly
  by completed-bar num_trades. Check price OHLC and endpoint timestamps.
  Count the tail to reconcile coverage; never assign its rows to a completed
  bar, enter from it, or use it to establish outcomes.
- Use canonical row order to break equal-timestamp ties, including documented
  duplicate aggregate IDs. Reject decreasing IDs, unlisted duplicates,
  timestamp reversals, missing/corrupt months, or failed reconciliation.
  In particular the DIB validator tolerates limited sub-second jitter; the
  label adapter is deliberately stricter. If historical replay finds a
  reversal, review its source before generating that stream; do not sort it
  or invent end times.
- An aggregate-ID jump is a potential missing segment, not proof of missing
  price movement. Conservatively censor open heads **before** the next row.
  Also protect manifest-declared unresolved records and declared UTC data
  outages (known_gaps). max_trade_gap_ms can impose an extra elapsed-time
  limit; default None because silence alone does not distinguish an outage
  from inactivity. Gaps not visible in IDs, the manifest or external coverage
  cannot be inferred reliably. The approved matrix uses no additional
  elapsed-time cutoff or external outage intervals. A long DIB alone does
  not establish a gap.
- A bar containing a break resets history. Require max(96, W+1) subsequent
  clean completed closes for a new decision. Starting at index 95, keep
  invalid decisions as rows for audit. If one head already ended before a
  gap or EOF, preserve it; censor only unresolved heads. At EOF never
  synthesize a vertical exit. For evaluating complete-horizon cohorts,
  optionally require that i+H exists for **all** scored starts; simply
  dropping censored labels at the right edge favors early touches.

## Output for CPCV

`label_run` uses the generation IDs and canonical input manifest pinned in
`data/labels/approved-v2/freeze.json`. An existing frozen stream is replayed
under its approved settings, written to staging, then independently audited
before its final dataset and PASS receipt can be published. A staged file
without a passing audit is not an accepted output. The final report is
`data/labels/approved-v2/REPORT.md`; its per-stream CSV links each audited
dataset, its SHA-256 and the corresponding audit receipt.
The separate `data/labels/approved-v2/gaps.json` inventory lists detected
aggregate-ID jumps, documented duplicates, unresolved records and strict
ordering checks, with each generation's closed-tape break count. The
per-stream CSV reports observed entry prices and delays, the one-through-eight
DIB duration histogram for each head's valid outcomes, and
decision-to-expiry and entry-to-expiry durations among observed expiries.
An empty expiry cohort has count zero and undefined time quantiles.

| Field(s) | Meaning |
| --- | --- |
| asset, dib_config, generation | Frozen source stream |
| decision_bar_index, decision_time, decision_ordinal | Decision DIB and last input execution |
| history_start_bar_index, history_start_time | Earliest close needed by input or sigma; null when warm-up incomplete |
| entry_time, entry_price, entry_ordinal | First qualifying future print, nullable |
| sigma, vertical_bar_index | Decision-time log-return scale, scheduled i+H (can lie beyond EOF) |
| {long,short}_target_price, {long,short}_stop_price | Frozen price levels, nullable |
| {long,short}_label, _valid, _reason | Each binary int8 or null, boolean mask, distinct cause |
| {long,short}_start_time, _start_ordinal | Decision timestamp and last input execution ordinal; present even for invalid heads |
| {long,short}_end_time, _end_ordinal, _end_bar_index | Actual first touch or observed expiry, with its execution and DIB index; null for invalid heads |
| {long,short}_duration_ms, _duration_bars | End minus decision in milliseconds and in DIB indices; null for invalid heads |

All timestamps are int64 UTC epoch milliseconds. Trade ordinals are global
within the stream's ordered canonical input files. Reason codes for valid
heads: target, stop, expiry. Invalid reasons: insufficient_history,
invalid_volatility, invalid_barriers, no_entry, data_gap, incomplete_future.
Use the respective valid mask and [task_start_time, task_end_time] for future
purging. A valid touch in a later DIB can have duration_ms=0 when two ordered
executions share a millisecond; the ordinals preserve the ordering. Long and
Short can end on different executions or in different bars. Ordinals are not
comparable across assets. Nothing here computes folds or uniqueness weights.

The Parquet schema metadata key `label_spec` records the algorithm version,
parameters, barrier/expiry/tail policies, gap settings, stream identity and
SHA-256 of the archived manifest. DIB
metadata pins source file names, not their historical per-month content hashes;
reconciliation plus a verified current manifest is not proof of an unavailable
older manifest. The historical matrix verifies each asset's monthly files
against its frozen manifest, and reuses the certificate only after matching
file identity and digest. Working memory in tape replay scales with the
largest completed bar and the batch size.

Synthetic checks include `data_engine.test_labels`, `data_engine.test_label_source`,
`data_engine.test_label_output`, and `data_engine.test_label_report`.
