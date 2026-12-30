# Futures Watch benchmark (offline)

Use the rule-only baseline to measure coverage and post-cost returns. Keep one-condition near misses separate from baseline trades: they are descriptive cohorts, not a simulated replacement strategy or a causal estimate of removing a gate.

```powershell
$root = 'D:\path\to\data\futures\um'
.\.venv\Scripts\python.exe -m tradingagents.dataflows.crypto_watch_benchmark --archive-root $root --asset BTC ETH --start 2022-01-01 --end 2026-01-01
.\.venv\Scripts\python.exe -m tradingagents.dataflows.crypto_watch_benchmark --archive-root $root --asset BTC ETH --start 2026-04-01 --end 2026-12-01
```

Replace `$root` with a local mirror of the [Binance USD-M archive](https://data.binance.vision/?prefix=data/futures/um/). Supply contiguous 1d, 4h and 1h kline ZIPs with their `.CHECKSUM` files. The run above used data starting September 2021 for warmup. January–March 2026 was used in earlier research and is not part of this holdout. `--end` is both the exclusive decision bound and the exclusive outcome cutoff: no trade is scored using bars across the split. The command reads the local archive, verifies it and prints JSON; it does not fetch data or modify reports, portfolio or journal.

- Evaluate the unchanged Watch hourly at `:00:09` UTC with the existing replay cutoff. Score directional baseline decisions and, separately, WAITs with all data healthy and exactly one failed directional condition. Count but do not score cases with an opposing timeframe.
- Use the exact first eligible 1h open and reject invalid stop geometry. Fixed marks at 4h, 24h and 168h require uninterrupted finalized bars. The stop axis uses the same selected 168h entries, first inclusive invalidation touch with adverse gaps priced at the open, otherwise the final close. No profit target or 2R filter is simulated.
- Fees are 0.10% round trip, slippage 0.05% per side, and funding an assumed 0.01% debit per 8h in either direction, prorated by closed bars. These are not observed fills or historical funding.
- Select earliest finishing non-overlapping windows separately per cohort and horizon. Compare combined and per-direction results separately; per-direction samples can overlap across sides. Drawdown is exit-to-exit with constant unit notional against unit initial capital, not a model of leveraged account equity or intratrade drawdown. Fixed-horizon MAE/MFE include any bars after a hypothetical stop.

Inspect candidate, invalid, missing and selected counts before comparing returns. A small positive cohort, especially after scanning multiple gates, is a hypothesis for a new locked test rather than evidence to change live Watch.

## P4.3: compare exits and costs on frozen entries

Save the JSON from the benchmark as `$root\p4-baseline.json` (or use the second window's JSON). Then run:

```powershell
.\.venv\Scripts\python.exe -m tradingagents.dataflows.crypto_watch_p43 --archive-root $root --baseline-json "$root\p4-baseline.json" > "$root\p43-baseline.json"
.\.venv\Scripts\python.exe -m tradingagents.dataflows.crypto_p43a_funding --p43-json "$root\p43-baseline.json" --funding-root $root > "$root\p43a-baseline.json"
```

- The first command replays the frozen baseline 168h stamps and checks parity with the original report. Compare fixed and stop-or-expiry exits at 4/8/12/24/48/72/120/168h on those same entries, separately for combined, Long, and Short cohorts. It does not replay near-miss cohorts or choose a new exit rule.
- Post-stop recovery uses bars strictly after the stop bar, through the original 168h window. `entry_touched` requires the entry price within a later candle's range; `recovered_beyond_entry` means a strictly favorable excursion; `gap_over_entry` requires a favorable open after an immediately preceding close at or on the adverse side of entry. A gap and a later touch can both occur. Legacy `recovered_entry` still means at or beyond entry. A profitable 168h close is a separate gross measure. A target and stop both reached within one bar have unknown order unless the opening price resolves it. Reaching 1R/2R/3R is a path observation, not a simulated target exit.
- Supply `p43a-BTCUSDT-funding-wire.json` and `p43a-ETHUSDT-funding-wire.json` as local arrays of exchange funding rows with `symbol`, `fundingTime`, `fundingRate` and exact settlement `markPrice`. Each cost comparison uses identical covered entries. Missing funding slots exclude a row only from that comparison; they do not replace it or change the full zero/proxy report. Coverage can differ by horizon or exit style.
- Exact funding refers to the recorded signed rate and settlement mark, not to actual fills. The replay assumes the verified 8h schedule, excludes the entry and expiry boundary slots and excludes the entire stop bar because settlement/fill order is unknown. The doubled-cost arm doubles only assumed fees and slippage, not funding.
- The funding reader checks that every horizon before the first stop matches its fixed exit, every horizon at or after the stop reuses the same exit, and proxy costs match gross returns and holding hours. `common_sample` uses the intersection of funding-covered stamps across all eight horizons and both exit styles, separately for each symbol and cohort. Paired differences are stop-minus-fixed per entry. Leave-best-out removes one largest paired difference, not the highest-return trade, and is unavailable with fewer than two pairs. The intersection describes the covered sample, not the full historical period.

## P5.1: paired breakout–retest replay (offline)

```powershell
.\.venv\Scripts\python.exe -m tradingagents.dataflows.crypto_watch_p51 --archive-root $root --asset BTC ETH --start 2022-01-01 --end 2026-01-01 --funding-root $root
.\.venv\Scripts\python.exe -m tradingagents.dataflows.crypto_watch_p51 --archive-root $root --asset BTC ETH --start 2026-04-01 --end 2026-12-01 --funding-root $root
```

Omit `--funding-root` for the proxy-only report. The two windows above are diagnostic, not independent holdouts. Do not reuse them to confirm a variant chosen from their outcomes.

- Both arms start from the same directional Watch opportunity. The variant freezes the breakout level and structural stop, then observes up to three consecutive finalized 1h candles. Long retests open and close strictly above the level and touch or penetrate it; shorts mirror this rule. An inclusive stop touch invalidates the observation before it can confirm a retest. Fill only at the exact hourly open after confirmation is observable (`:00:09`), not the open that already occurred at the close boundary.
- Select opportunities before pricing with a fixed 171h reservation from the baseline entry, per symbol and side. Both traded arms require complete 168h paths from their own entry, and exit at the structural stop or expiry. A resolved retest non-trade contributes zero per opportunity; missing evidence does not. Report skipped baseline winners and losers separately.
- Use `proxy` for all resolved pairs and `matched_signed_funding` for pairs with verified settlement data in both traded arms. Doubled costs double fees and slippage only. The reported leave-best-out drops the largest paired difference; the drawdown uses constant unit notional, not leveraged account equity.

## P5.2A: fixed take-profit replay (offline)

```powershell
.\.venv\Scripts\python.exe -m tradingagents.dataflows.crypto_watch_p52a --archive-root $root --funding-root $root --p43-json "$root\p44-paths-baseline.json" > "$root\p52a-baseline.json"
.\.venv\Scripts\python.exe -m tradingagents.dataflows.crypto_watch_p52a --archive-root $root --funding-root $root --p43-json "$root\p44-paths-apr-nov-2026.json" > "$root\p52a-apr-nov-2026.json"
```

Use the P4.3 path JSON, not the funding-enriched JSON. Omit `--funding-root` for proxy-only results.

- Use the frozen P4.3 entries and original structural stops without reselection. Require all 168 finalized 1h bars. Compare the existing stop-or-expiry baseline against fixed 1R, 2R, and 3R exits, where R is the absolute distance from entry to stop.
- Count equality as a hit. An adverse opening gap through the stop exits at the open. A favorable opening gap through the target fills conservatively at the target. If the open does not resolve the order and both levels are touched in one candle, report stop-first and target-first scenarios separately. These scenarios bracket the modeled OHLC ordering, not actual exchange fills.
- Compare on identical entries, with funding-covered results restricted to the intersection across all exit arms. Exclude the entire early-exit bar for stop or target funding. Double fees and slippage only, not funding. Drawdown uses constant unit notional; it does not model leverage or liquidation.
- The 2022–2025 and April–November 2026 windows are diagnostic, not independent holdouts. Do not select a target from these outputs and claim that either window confirms it. No live Watch rule changes.

## P5.4: market regime diagnostics (offline)

```powershell
foreach ($window in 'baseline', 'apr-nov-2026') {
    .\.venv\Scripts\python.exe -m tradingagents.dataflows.crypto_watch_p54 `
        --archive-root $root --funding-root $root `
        --baseline-json "$root\p4-$window.json" `
        --p43-json "$root\p44-paths-$window.json" > "$root\p54-$window.json"
    if ($LASTEXITCODE -ne 0) { break }
}
```

- The trend label uses the finalized daily Watch prefix. An EMA20–EMA50 gap of at most 1% of EMA50 is `range`. Outside that band, price strictly on the trend side of EMA20 is `uptrend` or `downtrend`; price on the other side or equal to EMA20 is `pullback` or `recovery`, respectively.
- The volatility label ranks current daily Wilder ATR14 divided by close against the previous 60 normalized values. An exact tie is `normal`; otherwise at most 20 values below current is `low`, at least 40 is `high`, and the rest is `normal`. Missing coverage is reported, not filled.
- Coverage counts all hourly decisions, including `WAIT`. Performance partitions the original frozen P4.3 selections, without new entries or new overlap selection. Combined and directional cohorts were selected separately in P4; do not add them together. The proxy uses every selected stamp; signed funding and matched proxy use the same covered subset. Double fees and slippage only.
- Both windows are descriptive. Trend labels share EMAs with the Watch gate, so zero signals in some regimes do not prove that trading those regimes would lose money. Small cells, regime composition, and incomplete funding coverage limit comparisons. No live filter or strategy change.

## P5.5A/B/C: funding coverage and historical stability (offline)

```powershell
foreach ($window in 'baseline', 'apr-nov-2026') {
    .\.venv\Scripts\python.exe -m tradingagents.dataflows.crypto_watch_p55 `
        --p54-json "$root\p54-$window.json" `
        --p43-json "$root\p44-paths-$window.json" `
        --funding-root $root > "$root\p55-$window.json"
    if ($LASTEXITCODE -ne 0) { break }
}
```

- Use the corresponding P5.4 and P4.3 outputs and local funding wires. The audit checks source and cohort lineage, verifies the P5.4 returns, and keeps the original 168h stop-or-expiry entries and group assignments. It does not load candles or reselect trades.
- New P5.4 outputs pin each loaded funding wire with SHA-256. P5.5 verifies that digest before repricing; legacy outputs without a digest remain readable as `unpinned`, and a run without a wire reports `absent`.
- Compare proxy expectancy for the full, covered, and missing samples. The selection effect is covered proxy minus full proxy; the funding effect is signed-funding expectancy minus covered proxy on the same stamps. With a loaded wire, a path that crosses no counted settlement slots has known zero funding, distinct from a missing required slot. The proxy is never substituted for missing exact funding.
- Report median and leave-best/worst-out sensitivity for each cost arm; effects and sensitivity statistics are unavailable below two observations. Double fees and slippage, not funding. UTC-year buckets use the decision stamp, with original outcomes and cutoffs unchanged. This is a historical stability check, not independent validation or a walk-forward test. No bootstrap or WAIT counterfactuals.

## P5.5D: WAIT opportunity protocol (offline)

```powershell
.\.venv\Scripts\python.exe -m tradingagents.dataflows.crypto_watch_p55d --archive-root $root --funding-root $root --asset BTC ETH --start 2022-01-01 --end 2026-01-01 > "$root\p55d-baseline.json"
.\.venv\Scripts\python.exe -m tradingagents.dataflows.crypto_watch_p55d --archive-root $root --funding-root $root --asset BTC ETH --start 2026-04-01 --end 2026-12-01 > "$root\p55d-apr-nov-2026.json"
```

Separate unsigned price behavior following WAIT from hypothetical trades. WAIT has no win rate. A counterfactual direction must be known at the decision, never inferred from subsequent price action:

| Arm | Eligibility at WAIT | Reference |
| --- | --- | --- |
| A | No position over the same resolved opportunity | Zero return, not a win |
| B | Neutral 1d bias; directional 4h and 1h agree | That shared direction |
| C | Directional 1d and 4h agree; neutral 1h trigger | That shared direction |
| D | Directional 1d and 1h agree; neutral 4h setup | That shared direction |

Require healthy data on all three timeframes for B/C/D. Evaluate at the existing UTC hourly `:00:09` clock and use only the exact next eligible finalized hourly open. Keep the original structural stop convention: prior-three 4h low for Long or high for Short, excluding the latest finalized 4h candle. Reject non-adverse stop geometry; require contiguous finalized outcomes before the window cutoff. The 168h trade comparison uses first inclusive stop touch with adverse gaps priced at the open, or expiry, with no target. Missing paths are not zero returns. Assess non-overlapping outcomes per cohort, not combined across arms as a portfolio. Use the existing assumed costs and compare signed funding only on covered samples. These are diagnostics on previously viewed windows, not independent validation of a new rule.

The 4/24/72/168h WAIT panels describe price movement, not a direction chosen after the fact. B/C/D reserve non-overlapping 168h windows before pricing, with no backfill for unresolved entries. Omit `--funding-root` for proxy-only output. The next-directional timing is descriptive and right-censored at the decision-window boundary.

## P5.7: run the locked ETH group C holdout

Use the [locked protocol](futures-watch-eth-c-holdout.md) unchanged. Both commands refuse to read holdout inputs before `2028-01-01T00:00:00Z`. A local Git checkout with the pinned protocol and replay blobs is required. Input preparation verifies contiguous ETH candles, warmup and archive checksums, and validates the funding wire. Valid sparse funding is allowed; the locked coverage floor applies to resolved opportunities.

```powershell
$funding = $root # Contains p43a-ETHUSDT-funding-wire.json.
$output = 'D:\path\to\existing-local-output' # Outside the checkout.
.\.venv\Scripts\python.exe -B -m tradingagents.dataflows.crypto_watch_eth_c_holdout --archive-root $root --funding-root $funding --preflight-only
.\.venv\Scripts\python.exe -B -m tradingagents.dataflows.crypto_watch_eth_c_holdout --archive-root $root --funding-root $funding --output-dir $output
```

Preflight does not score trades or publish a result. A scoring run publishes only ETHUSDT group C under `eth-c-holdout-2027/` and rejects an existing destination. Treat `manifest.json` as the completion marker; it records inputs, pins, UTC times and the SHA-256 of `result.json`. Evidence rejection or `INCONCLUSIVE` is not a failed strategy result. `ADVANCE_TO_RESEARCH` grants no live authority.
