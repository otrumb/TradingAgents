# ETH group C: prospective research protocol

This commit records the protocol lock before accessing the 2027 window's outcomes. Replay code: `4732f68a947b5cdf8d114a850997e2d826628b08`. One hypothesis only: on ETHUSDT USD-M group C opportunities, entering in the direction already shared by 1d and 4h has positive net expectancy versus abstaining. This does not test replacement of Watch as a portfolio policy. No live authority.

## Fixed window and rules

- Decision window: `[2027-01-01T00:00:00Z, 2028-01-01T00:00:00Z)`. Freeze the same exclusive evidence cutoff for outcomes. Use earlier contiguous daily, 4h and hourly candles for warmup (at least 100 daily bars). Report unresolved cases at the end; do not extend the window to score them.
- Use the unchanged P5.5D hourly clock (`:00:09` UTC). Eligibility: Watch returns `WAIT` solely for `missing_trigger`, all three frames are healthy, 1d and 4h are directional and agree, and 1h trigger is neutral. Combine Long and Short for the primary result; do not tune by side or use other arms to select a replacement.
- Reserve 168h windows in chronological order before pricing, with no reselection or backfill. Entry is the exact next eligible 1h open. Use the existing structural stop (lowest low for Long, highest high for Short over the three 4h bars preceding the latest finalized 4h bar). Reject invalid geometry and require a complete finalized 168h path even after an early stop. Exit at the first inclusive stop touch (adverse opening gap at open) or 168h expiry. No target. Abstention is 0 only for the same resolved opportunities, never for missing evidence.
- Use recorded signed funding rates and settlement marks under the existing replay convention (exclude the entry slot, the first open after expiry, and the entire stop bar). Missing required slots are not replaced. Nominal costs: 0.10% round-trip fee and 0.05% slippage per side; double only those two components for stress. Report proxy on all resolved rows and matched proxy on funding-covered rows separately.

## Predeclared decision rule

Read only ETHUSDT `C_missing_trigger` for the confirmatory comparison. Require at least **20 resolved non-overlapping funding-covered opportunities** and **90% funding coverage of resolved opportunities**. These are operational evidence floors, not a significance or power calculation. Insufficient sample, coverage, or material archive gaps mean **inconclusive**. Do not extend the window or change the rule in response.

Advance only to further offline research if all three follow-up criteria are strictly positive: recorded-funding nominal expectancy against abstention, recorded-funding expectancy at doubled fees/slippage, and recorded-funding nominal expectancy after dropping one largest net return. Otherwise report **does not meet the research criteria**. Report candidate/reserved/resolved counts, unresolved reasons, covered/missing stamps, expectancy, median, stop rate, and profit factor without using them to pick a different arm. A positive result is not trade authorization or proof of edge.

## Execution after the window closes

Verify contiguous ETH candle coverage and monthly/daily archive checksums, no duplicated candle intervals, and a local ETHUSDT funding wire with observed settlement marks. Record the replay commit, input files and funding SHA-256, plus output checksum. Run once after coverage verification; do not inspect interim PnL to revise eligibility, dates, sample floor, or costs.

```powershell
$root = 'D:\path\to\data\futures\um'
.\.venv\Scripts\python.exe -m tradingagents.dataflows.crypto_watch_p55d `
    --archive-root $root --funding-root $root --asset ETH `
    --start 2027-01-01 --end 2028-01-01 > "$root\eth-c-holdout-2027.json"
```

The runner emits diagnostic data for other WAIT reasons and arms; do not use those outputs to revise the locked hypothesis. The saved diagnostic artifacts labeled 2022–2025 and April–November 2026 motivated this test and are not confirmation. No 2027 outcome was accessed or evaluated at protocol lock.
