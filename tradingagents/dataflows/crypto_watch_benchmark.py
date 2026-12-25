"""Offline P4.1/P4.2 benchmark; no alternate Watch policy or execution."""

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Final, Literal

from .crypto_models import ContextContractError
from .crypto_watch_archive import load_watch_archive
from .crypto_watch_backtest import _watch_prefixes
from .crypto_watch_benchmark_scoring import (
    COSTS,
    HORIZONS,
    HOUR,
    ScoredEntry,
    score_entry,
    summarize,
)
from .crypto_watch_evaluator import evaluate_watch
from .crypto_watch_models import WaitReason, WatchCondition, WatchDecision, WatchSnapshot
from .crypto_watch_scenario_models import HypotheticalPlan

Asset = Literal["BTC", "ETH"]
Side = Literal["long", "short"]
ASSETS: Final[tuple[Asset, Asset]] = ("BTC", "ETH")
SIDES: Final[tuple[Side, Side]] = ("long", "short")
DECISION_OFFSET: Final = timedelta(seconds=9)


@dataclass(frozen=True, slots=True)
class Window:
    start: datetime
    end: datetime

    def __post_init__(self) -> None:
        if (
            any(
                stamp.utcoffset() != timedelta(0)
                or stamp.minute
                or stamp.second
                or stamp.microsecond
                for stamp in (self.start, self.end)
            )
            or self.start >= self.end
        ):
            raise ContextContractError(field="benchmark requires ordered UTC whole-hour bounds")

    def stamps(self) -> tuple[datetime, ...]:
        return tuple(
            self.start + i * HOUR + DECISION_OFFSET for i in range((self.end - self.start) // HOUR)
        )


@dataclass(frozen=True, slots=True)
class NearMiss:
    side: Side
    failed: WatchCondition
    eligible_plan: HypotheticalPlan | None

    @property
    def key(self) -> str:
        return f"{self.failed.interval}|{self.failed.name}|{self.failed.comparison}"


@dataclass(frozen=True, slots=True)
class ReplayRow:
    baseline: WatchDecision
    near_misses: tuple[NearMiss, ...]


def replay(archive: WatchSnapshot, window: Window) -> Iterator[ReplayRow]:
    """Keep evaluator decisions intact; inspect only baseline WAIT's typed evidence."""
    for prefix in _watch_prefixes(archive, window.stamps()):
        baseline = evaluate_watch(prefix)
        misses = (
            tuple(_near_misses(baseline, prefix))
            if baseline.action == "wait" and all(status == "ok" for status in baseline.statuses)
            else ()
        )
        yield ReplayRow(baseline, misses)


def _near_misses(baseline: WatchDecision, prefix: WatchSnapshot) -> Iterator[NearMiss]:
    four = prefix.series[1].candles
    assert prefix.cutoff is not None and prefix.observable_at is not None
    for side in SIDES:
        failed = tuple(
            c for c in baseline.conditions if c.name.startswith(f"{side}:") and not c.met
        )
        if len(failed) != 1:
            continue
        opposite = any(
            s not in ("neutral", side) for s in (baseline.bias, baseline.setup, baseline.trigger)
        )
        plan = (
            None
            if opposite
            else HypotheticalPlan(
                direction=side,
                decision_as_of=prefix.cutoff,
                observable_at=prefix.observable_at,
                invalidation=min(c.low for c in four[-4:-1])
                if side == "long"
                else max(c.high for c in four[-4:-1]),
                swing_start=four[-4].open_time,
                swing_end=four[-2].close_time,
                confirmed_at=four[-1].close_time,
                costs=COSTS,
            )
        )
        yield NearMiss(side, failed[0], plan)


def benchmark(archive: WatchSnapshot, window: Window) -> dict[str, object]:
    """Score independent cohorts for one symbol; baseline WAIT never receives a score."""
    reasons: Counter[WaitReason] = Counter()
    baseline: dict[Side, list[ScoredEntry]] = {side: [] for side in SIDES}
    misses: dict[Side, dict[str, list[ScoredEntry]]] = {side: defaultdict(list) for side in SIDES}
    excluded: dict[Side, Counter[str]] = {side: Counter() for side in SIDES}
    decisions = 0
    all_ok = 0
    for row in replay(archive, window):
        decisions += 1
        all_ok += all(status == "ok" for status in row.baseline.statuses)
        reasons.update(row.baseline.reasons)
        plan = row.baseline.hypothetical
        if plan is not None:
            baseline[plan.direction].append(score_entry(plan, archive.series[2], window.end))
        for miss in row.near_misses:
            if miss.eligible_plan is None:
                excluded[miss.side][miss.key] += 1
            else:
                misses[miss.side][miss.key].append(
                    score_entry(miss.eligible_plan, archive.series[2], window.end)
                )
    return {
        "symbol": archive.symbol,
        "decision_count": decisions,
        "all_data_ok_count": all_ok,
        "wait_count": sum(reasons.values()),
        "wait_reasons": dict(reasons),
        "baseline": asdict(summarize(baseline["long"] + baseline["short"])),
        "baseline_by_side": {side: asdict(summarize(rows)) for side, rows in baseline.items()},
        "near_miss_by_side_and_failed_condition": {
            side: {gate: asdict(summarize(rows)) for gate, rows in groups.items()}
            for side, groups in misses.items()
        },
        "excluded_opposite_by_side_and_failed_condition": excluded,
    }


def _utc(raw: str) -> datetime:
    stamp = datetime.fromisoformat(raw)
    if stamp.utcoffset() not in (None, timedelta(0)):
        raise argparse.ArgumentTypeError("use UTC dates or UTC timestamps")
    return stamp.replace(tzinfo=UTC)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--asset", required=True, nargs="+", choices=ASSETS)
    parser.add_argument("--start", required=True, type=_utc, help="inclusive UTC hour or date")
    parser.add_argument(
        "--end", required=True, type=_utc, help="exclusive UTC decision and evidence cutoff"
    )
    args = parser.parse_args()
    window = Window(args.start, args.end)
    root = args.archive_root.resolve()
    report = {
        "protocol": "P4.1/P4.2-v1",
        "archive_root": str(root),
        "start_inclusive_utc": window.start.isoformat(),
        "end_exclusive_utc": window.end.isoformat(),
        "decision_clock": "UTC hourly :00:09; evidence via _watch_prefixes",
        "entry": "exact next hourly open, strictly finalized before end; no fallback",
        "invalidation": "long prior-three 4h low / short prior-three 4h high, excluding latest finalized 4h bar; strictly adverse to entry",
        "horizons_hours": HORIZONS,
        "selection": "earliest fixed-horizon finish, then entry, then decision stamp; no shared bars; per symbol/cohort/horizon",
        "comparison": "independent descriptive cohorts, not paired; fixed and stop 168h axes share selected entries",
        "stop": "requires all 168 bars; first inclusive touch, adverse gap at open, else expiry close; no target",
        "costs": COSTS.model_dump(mode="json"),
        "profit_factor": "sum of gains / absolute sum of losses; null when denominator is zero",
        "drawdown": "exit-to-exit peak minus trough, per unit initial capital; constant unit entry notional, no compounding or intratrade marks",
        "excursions": "fixed horizons only, gross signed MAE/MFE from bar extremes relative to entry, including entry",
        "symbols": [
            benchmark(load_watch_archive(root, asset, window.end), window)
            for asset in dict.fromkeys(args.asset)
        ],
    }
    print(json.dumps(report, default=_json_value, indent=2, sort_keys=True))


def _json_value(value: datetime | Decimal) -> str:
    return value.isoformat() if isinstance(value, datetime) else str(value)


if __name__ == "__main__":
    main()
