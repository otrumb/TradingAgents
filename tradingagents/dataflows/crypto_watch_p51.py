"""P5.1 offline paired Watch replay. Local inputs only; JSON goes to stdout."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from .crypto_models import ContextContractError
from .crypto_watch_benchmark import ASSETS, Asset, Side, Window, _json_value, _utc
from .crypto_watch_benchmark_scoring import COSTS
from .crypto_watch_funding import FundingHistory, FundingReplayError, load_funding_history
from .crypto_watch_models import INTERVALS, WaitReason, WatchSeries, WatchSnapshot
from .crypto_watch_p51_archive import read_bars
from .crypto_watch_p51_metrics import Cohort, summarize_pairs
from .crypto_watch_p51_replay import HOLD_BARS, OBSERVATION_BARS, ReplayClock, collect_signals

PROTOCOL: Final = "P5.1-watch-retest-v1"
RULES: Final = {
    "decision_clock": "UTC hourly :00:09 via _watch_prefixes and unchanged directional Watch",
    "baseline": "exact first hourly open after the decision is observable",
    "retest": "Freeze typed 1h breakout threshold and original structural stop. From the first "
    "open after signal close, scan up to three consecutive finalized bars. Inclusive stop wins "
    "before or on confirmation. Long open and close strictly above threshold, low at or below; "
    "short mirrors. Confirmation observable at the close boundary plus nine seconds. Fill at "
    "the next exact hourly open after that timestamp, never the intervening open. No veto from "
    "the intervening bar. Both arms require strictly adverse stop geometry at the exact entry.",
    "selection": "Per symbol and side, earliest signal first. Reserve half-open interval from "
    "baseline entry through max three-hour delay plus 168 hours, regardless of missing data, "
    "actual exit, fill or return. No backfill. Opposite sides are separate, not a portfolio.",
    "exit": "Both arms require all 168 consecutive finalized hourly bars, even after early stop. "
    "First inclusive stop touch takes adverse gap open or stop; otherwise exit at 168th close.",
    "pairing": "Require a scored baseline and a scored retest or a confirmed retest non-trade. "
    "Expired observation, observation stop and invalid retest entry geometry are confirmed "
    "skips and get zero; missing observation, exact entry or holding path is unknown. "
    "Pair exclusions count baseline reason first if both arms are excluded.",
    "cost_stress": "Double fee and both sides of slippage, not funding. Gross has no costs. "
    "Proxy funding prorates closed holding hours, debit both directions.",
    "signed_funding": "Matched sample needs recorded settlement marks and rates for all held "
    "nominal 00/08/16 UTC slots in both traded paths. Exclude entry slot, next open after "
    "expiry and entire stop bar. Skips need no funding. No proxy fallback or substitute marks.",
    "entry_improvement": "Directional difference from baseline entry, divided by baseline entry; "
    "positive means cheaper long or higher short. Panel average uses only matched fills.",
    "profit_factor": "Sum of gains / absolute sum of losses; null with no losses.",
    "drawdown": "Exit-to-exit peak minus trough of additive returns, constant unit entry notional; "
    "skip cash return posted in reservation order. No compounding, intratrade marks or portfolio. "
    "Paired drawdown describes the cumulative difference series, not a traded equity curve.",
    "leave_best_out": "Remove largest paired retest-minus-baseline return once, earliest on ties; "
    "null below two pairs.",
    "window_status": "Historical replay is diagnostic. Previously viewed P4 windows are not "
    "independent holdouts; use genuinely untouched or prospective data for confirmation.",
}


@dataclass(frozen=True, slots=True)
class SymbolReport:
    symbol: str
    decision_count: int
    wait_reasons: dict[WaitReason, int]
    by_side: dict[Side, Cohort]


def _load_archive(root: Path, asset: Asset, window: Window) -> WatchSnapshot:
    symbol = f"{asset}USDT"
    series = []
    for interval in INTERVALS:
        paths = sorted(
            path
            for frequency in ("daily", "monthly")
            for path in (root / frequency / "klines" / symbol / interval).glob("*.zip")
        )
        if not paths:
            raise ContextContractError(field=f"archive missing interval: {interval}")
        bars = sorted(
            (bar for path in paths for bar in read_bars(path, interval, symbol)),
            key=lambda bar: bar.open_time,
        )
        if len({bar.open_time for bar in bars}) != len(bars):
            raise ContextContractError(field=f"archive duplicate: {interval}")
        series.append(
            WatchSeries(
                interval=interval, candles=tuple(bar for bar in bars if bar.close_time < window.end)
            )
        )
    return WatchSnapshot(
        asset=asset,
        symbol=symbol,
        cutoff=window.end,
        as_of=window.end,
        observable_at=window.end,
        server_time=None,
        series=tuple(series),
    )


def replay_symbol(
    archive: WatchSnapshot, window: Window, history: FundingHistory | None
) -> SymbolReport:
    if history is not None and history.symbol != archive.symbol:
        raise FundingReplayError(f"Expected {archive.symbol} funding, got {history.symbol}")
    signals = collect_signals(archive, window)
    clock = ReplayClock(archive.series[2], window.end)
    return SymbolReport(
        archive.symbol,
        sum(signals.wait_reasons.values())
        + sum(selection.directional_count for selection in signals.by_side.values()),
        signals.wait_reasons,
        {
            side: summarize_pairs(selection, tuple(map(clock.pair, selection.selected)), history)
            for side, selection in signals.by_side.items()
        },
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
        "--funding-root",
        type=Path,
        help="optional local p43a-<SYMBOL>-funding-wire.json files",
    )
    args = parser.parse_args()
    archive_root = args.archive_root.resolve()
    funding_root = args.funding_root.resolve() if args.funding_root is not None else None
    try:
        window = Window(args.start, args.end)
        symbols = []
        for asset in ASSETS:
            if asset not in args.asset:
                continue
            archive = _load_archive(archive_root, asset, window)
            history = (
                load_funding_history(
                    funding_root / f"p43a-{archive.symbol}-funding-wire.json",
                    archive.symbol,
                )
                if funding_root is not None
                else None
            )
            symbols.append(asdict(replay_symbol(archive, window, history)))
    except (OSError, ValueError) as exc:
        parser.error(f"P5.1 input rejected: {exc}")
    report = {
        "protocol": PROTOCOL,
        "archive_root": str(archive_root),
        "funding_root": str(funding_root) if funding_root is not None else None,
        "start_inclusive_utc": window.start,
        "end_exclusive_utc": window.end,
        "observation_bars": OBSERVATION_BARS,
        "holding_bars": HOLD_BARS,
        "proxy_costs": COSTS.model_dump(mode="json"),
        "rules": RULES,
        "symbols": symbols,
    }
    print(json.dumps(report, default=_json_value, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
