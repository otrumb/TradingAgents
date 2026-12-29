"""Offline P5.5D WAIT Opportunity Audit. Read local archives; write JSON to stdout."""

import argparse
import json
from bisect import bisect_right
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Context, DecimalException, localcontext
from pathlib import Path
from statistics import median
from typing import Final, get_args

from .crypto_models import ContextContractError
from .crypto_p55d_paths import HORIZONS, HorizonReport, HourlyPaths, describe
from .crypto_p55d_strategy import (
    COHORTS,
    Cohort,
    Excluded,
    StrategyReport,
    gate,
    research_plan,
    summarize,
)
from .crypto_watch_backtest import _watch_prefixes
from .crypto_watch_benchmark import ASSETS, Asset, Window, _json_value, _utc
from .crypto_watch_benchmark_scoring import COSTS, HOUR
from .crypto_watch_evaluator import evaluate_watch
from .crypto_watch_funding import FundingHistory, FundingReplayError, load_funding_history
from .crypto_watch_models import INTERVALS, WaitReason, WatchSeries, WatchSnapshot
from .crypto_watch_p51_archive import read_bars
from .crypto_watch_scenario_models import HypotheticalPlan

PROTOCOL: Final = "P5.5D-wait-opportunity-audit-v1"
RULES: Final = {
    "clock": "Unchanged Watch on strictly finalized, lagged evidence at UTC hourly :00:09. "
    "Price reference is the exact next hourly open, never an already-open hour or later fallback. "
    "Future paths must be contiguous and strictly finalized before the exclusive window end.",
    "descriptive": "All WAIT reasons, including unavailable. Unsigned price-axis marks, not trades: "
    "close, minimum low and maximum high relative to entry open. No WAIT wins or losses. "
    "Earliest complete path first independently per asset, reason and horizon; no shared bars within a cell.",
    "next_directional": "Elapsed clock hours to first later observed Watch consider_long or consider_short; "
    "right-censored at last scheduled observation if none. Median uses observed events only. Not a trade.",
    "A": "Abstain at zero only on same resolved, comparable cases as each B/C/D cost panel.",
    "B": "neutral_bias with neutral 1d and agreeing directional 4h/1h.",
    "C": "missing_trigger with agreeing directional 1d/4h and neutral 1h.",
    "D": "missing_setup with agreeing directional 1d/1h and neutral 4h.",
    "strategy_selection": "Require all three healthy, exactly one reason and no conflicting direction. "
    "Earliest stamp reserves 168 hours from exact entry per asset/cohort, across both sides. "
    "No backfill on invalid, missing or early stop. Cohorts are independent, not a pooled portfolio.",
    "strategy_exit": "Research-only stop: long min low / short max high of prior three finalized 4h "
    "bars, excluding latest finalized bar. Must be strictly adverse to entry. Require all 168 hours even "
    "after a stop. First inclusive touch fills at adverse gap open or stop; else 168th close. No target.",
    "funding": "Full proxy debits both sides prorated by closed holding hours. Matched proxy and signed "
    "use identical rows with all held 00/08/16 UTC settlements, signed rate times mark / entry. "
    "Exclude entry slot, expiry boundary and entire stop bar. No wire or missing slot means no exact value. "
    "Double costs stress fees and both sides of slippage only.",
    "window_status": "Previously used 2022–2025 and Apr–Nov 2026 windows are diagnostic, not holdouts.",
}


@dataclass(frozen=True, slots=True)
class WaitDescription:
    wait_count: int
    next_directional_observed_count: int
    right_censored_count: int
    median_hours_to_next_observed: int | float | None
    horizons: dict[int, HorizonReport]


@dataclass(frozen=True, slots=True)
class SymbolReport:
    symbol: str
    decision_count: int
    wait_count: int
    directional_count: int
    strategy_exclusions: dict[Excluded, int]
    descriptive_by_wait_reason: dict[WaitReason, WaitDescription]
    strategy_168h_by_cohort: dict[Cohort, StrategyReport]
    funding_history_available: bool


def _describe_waits(
    stamps: list[datetime], directional: list[datetime], paths: HourlyPaths
) -> WaitDescription:
    delays = []
    for stamp in stamps:
        i = bisect_right(directional, stamp)
        if i < len(directional):
            delays.append((directional[i] - stamp) // HOUR)
    return WaitDescription(
        len(stamps),
        len(delays),
        len(stamps) - len(delays),
        median(delays) if delays else None,
        describe(stamps, paths),
    )


def audit_symbol(
    archive: WatchSnapshot, window: Window, history: FundingHistory | None
) -> SymbolReport:
    if history is not None and history.symbol != archive.symbol:
        raise FundingReplayError(f"Expected {archive.symbol} funding, got {history.symbol}")
    stamps = window.stamps()
    waits: dict[WaitReason, list[datetime]] = {reason: [] for reason in get_args(WaitReason)}
    directional: list[datetime] = []
    plans: dict[Cohort, list[HypotheticalPlan]] = {cohort: [] for cohort in COHORTS}
    exclusions: Counter[Excluded] = Counter(
        {"unhealthy": 0, "conflict": 0, "ambiguous_reasons": 0, "not_eligible": 0}
    )
    for stamp, prefix in zip(stamps, _watch_prefixes(archive, stamps), strict=True):
        decision = evaluate_watch(prefix)
        if decision.action != "wait":
            directional.append(stamp)
            continue
        for reason in set(decision.reasons):
            waits[reason].append(stamp)
        match gate(decision):
            case (cohort, side):
                plans[cohort].append(research_plan(prefix, side))
            case excluded:
                exclusions[excluded] += 1

    paths = HourlyPaths.index(archive.series[2], window.end)
    with localcontext(Context(prec=28)):
        return SymbolReport(
            archive.symbol,
            len(stamps),
            len(stamps) - len(directional),
            len(directional),
            dict(exclusions),
            {reason: _describe_waits(rows, directional, paths) for reason, rows in waits.items()},
            {cohort: summarize(rows, paths, history) for cohort, rows in plans.items()},
            history is not None,
        )


def _load_archive(root: Path, asset: Asset, window: Window) -> WatchSnapshot:
    symbol = f"{asset}USDT"
    series = []
    for interval in INTERVALS:
        paths = sorted(
            path
            for frequency in ("daily", "monthly")
            for path in (root / frequency / "klines" / symbol / interval).glob("*.zip")
        )
        bars = sorted(
            (
                bar
                for path in paths
                for bar in read_bars(path, interval, symbol)
                if bar.close_time < window.end
            ),
            key=lambda bar: bar.open_time,
        )
        series.append(WatchSeries(interval=interval, candles=tuple(bars)))
    return WatchSnapshot(
        asset=asset,
        symbol=symbol,
        cutoff=window.end,
        as_of=window.end,
        observable_at=window.end,
        server_time=None,
        series=tuple(series),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--asset", required=True, nargs="+", choices=ASSETS)
    parser.add_argument("--start", required=True, type=_utc, help="inclusive UTC hour or date")
    parser.add_argument(
        "--end", required=True, type=_utc, help="exclusive UTC decision and evidence cutoff"
    )
    parser.add_argument(
        "--funding-root", type=Path, help="optional local p43a-<SYMBOL>-funding-wire.json files"
    )
    args = parser.parse_args()
    try:
        window = Window(args.start, args.end)
        if not args.archive_root.is_dir():
            raise ContextContractError(field=f"P5.5D archive root not found: {args.archive_root}")
        if args.funding_root is not None and not args.funding_root.is_dir():
            raise ContextContractError(field=f"P5.5D funding root not found: {args.funding_root}")
        symbols = []
        for asset in ASSETS:
            if asset not in args.asset:
                continue
            archive = _load_archive(args.archive_root, asset, window)
            history = None
            if args.funding_root is not None:
                path = args.funding_root / f"p43a-{archive.symbol}-funding-wire.json"
                try:
                    history = load_funding_history(path, archive.symbol)
                except FileNotFoundError:
                    history = None
            symbols.append(asdict(audit_symbol(archive, window, history)))
    except (OSError, ValueError, DecimalException, OverflowError) as exc:
        parser.error(f"P5.5D input rejected: {exc}")

    print(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "archive_root": str(args.archive_root.resolve()),
                "funding_root": str(args.funding_root.resolve())
                if args.funding_root is not None
                else None,
                "start_inclusive_utc": window.start,
                "end_exclusive_utc": window.end,
                "right_censor_utc": window.stamps()[-1],
                "horizons_hours": HORIZONS,
                "proxy_costs": COSTS.model_dump(mode="json"),
                "rules": RULES,
                "symbols": symbols,
            },
            default=_json_value,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
