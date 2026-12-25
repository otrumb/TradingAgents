"""Closed-bar marks and outcome-independent cohort selection for the offline benchmark."""

from bisect import bisect_left
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Context, Decimal, localcontext
from operator import attrgetter
from typing import Final, Literal

from .crypto_watch_backtest import evaluate_hypothetical
from .crypto_watch_models import DURATIONS, WatchSeries
from .crypto_watch_scenario_models import HypotheticalPlan, WatchCosts

HOUR: Final = DURATIONS["1h"]
HORIZONS: Final = (4, 24, 168)
COSTS: Final = WatchCosts(
    round_trip_fee=Decimal("0.001"),
    slippage_per_side=Decimal("0.0005"),
    funding_debit_per_8h=Decimal("0.0001"),
)
ZERO: Final = Decimal(0)


@dataclass(frozen=True, slots=True)
class Return:
    gross: Decimal
    net: Decimal


@dataclass(frozen=True, slots=True)
class FixedMark:
    end: datetime
    result: Return
    mae: Decimal
    mfe: Decimal


@dataclass(frozen=True, slots=True)
class ScoredEntry:
    stamp: datetime
    start: datetime
    status: Literal["missing_entry", "invalid_geometry", "ready"]
    fixed: tuple[FixedMark, ...] = ()
    stop_or_expiry: Return | None = None
    stopped: bool = False


def score_entry(plan: HypotheticalPlan, future: WatchSeries, cutoff: datetime) -> ScoredEntry:
    """Require exact adverse geometry and complete fixed horizons, even after a stop."""
    stamp = plan.observable_at
    on_hour = stamp.replace(minute=0, second=0, microsecond=0)
    start = on_hour if stamp == on_hour else on_hour + HOUR
    first = bisect_left(future.candles, start, key=attrgetter("open_time"))
    bars = future.candles[first : first + HORIZONS[-1]]
    if not bars or bars[0].open_time != start or bars[0].close_time >= cutoff:
        return ScoredEntry(stamp, start, "missing_entry")
    entry = bars[0].open
    long = plan.direction == "long"
    if not (plan.invalidation < entry if long else plan.invalidation > entry):
        return ScoredEntry(stamp, start, "invalid_geometry")
    marks: list[FixedMark] = []
    low = high = entry
    with localcontext(Context(prec=28)):
        for hours, bar in enumerate(bars, 1):
            if bar.open_time != start + (hours - 1) * HOUR or bar.close_time >= cutoff:
                break
            low, high = min(low, bar.low), max(high, bar.high)
            if hours in HORIZONS:
                gross = ((bar.close - entry) if long else (entry - bar.close)) / entry
                cost = COSTS.round_trip_fee + 2 * COSTS.slippage_per_side
                cost += COSTS.funding_debit_per_8h * hours / 8
                mae = (low - entry if long else entry - high) / entry
                mfe = (high - entry if long else entry - low) / entry
                marks.append(FixedMark(bar.close_time, Return(gross, gross - cost), mae, mfe))
    if len(marks) < len(HORIZONS):
        return ScoredEntry(stamp, start, "ready", tuple(marks))
    costed_plan = plan if plan.costs == COSTS else plan.model_copy(update={"costs": COSTS})
    exit_mark = evaluate_hypothetical(costed_plan, future, cutoff)
    assert exit_mark.gross_return is not None and exit_mark.net_return is not None
    result = Return(exit_mark.gross_return, exit_mark.net_return)
    return ScoredEntry(stamp, start, "ready", tuple(marks), result, exit_mark.status == "stopped")


@dataclass(frozen=True, slots=True)
class Stats:
    expectancy: Decimal | None
    win_fraction: Decimal | None
    profit_factor: Decimal | None
    fixed_capital_drawdown: Decimal | None


@dataclass(frozen=True, slots=True)
class Axis:
    gross: Stats
    net: Stats


@dataclass(frozen=True, slots=True)
class HorizonSummary:
    eligible_count: int
    missing_horizon_count: int
    selected_count: int
    selected_stamps: tuple[datetime, ...]
    fixed: Axis
    mean_gross_mae: Decimal | None
    mean_gross_mfe: Decimal | None
    stop_or_expiry: Axis | None = None
    stopped_count: int | None = None
    stop_rate: Decimal | None = None


@dataclass(frozen=True, slots=True)
class Cohort:
    directional_count: int
    entry_ready_count: int
    invalid_level_count: int
    missing_entry_count: int
    horizons: dict[int, HorizonSummary]


def summarize(rows: Sequence[ScoredEntry]) -> Cohort:
    ready = sum(row.status == "ready" for row in rows)
    return Cohort(
        directional_count=len(rows),
        entry_ready_count=ready,
        invalid_level_count=sum(row.status == "invalid_geometry" for row in rows),
        missing_entry_count=sum(row.status == "missing_entry" for row in rows),
        horizons={hours: _horizon(rows, index, ready) for index, hours in enumerate(HORIZONS)},
    )


def _horizon(rows: Sequence[ScoredEntry], index: int, ready: int) -> HorizonSummary:
    eligible = sorted(
        ((row, row.fixed[index]) for row in rows if len(row.fixed) > index),
        key=lambda pair: (pair[1].end, pair[0].start, pair[0].stamp),
    )
    selected: list[tuple[ScoredEntry, FixedMark]] = []
    last_end: datetime | None = None
    for row, mark in eligible:
        if last_end is None or row.start > last_end:
            selected.append((row, mark))
            last_end = mark.end
    with localcontext(Context(prec=28)):
        fixed = _axis(tuple(mark.result for _, mark in selected))
        stopped = sum(row.stopped for row, _ in selected)
        count = len(selected)
        expiry = index == len(HORIZONS) - 1
        strategy = (
            _axis(
                tuple(row.stop_or_expiry for row, _ in selected if row.stop_or_expiry is not None)
            )
            if expiry
            else None
        )
        return HorizonSummary(
            len(eligible),
            ready - len(eligible),
            count,
            tuple(row.stamp for row, _ in selected),
            fixed,
            sum((mark.mae for _, mark in selected), ZERO) / count if count else None,
            sum((mark.mfe for _, mark in selected), ZERO) / count if count else None,
            strategy,
            stopped if expiry else None,
            Decimal(stopped) / count if expiry and count else None,
        )


def _axis(returns: Sequence[Return]) -> Axis:
    return Axis(
        gross=_stats(tuple(mark.gross for mark in returns)),
        net=_stats(tuple(mark.net for mark in returns)),
    )


def _stats(values: Sequence[Decimal]) -> Stats:
    if not values:
        return Stats(None, None, None, None)
    cumulative = peak = drawdown = ZERO
    wins = losses = ZERO
    for value in values:
        wins += max(ZERO, value)
        losses += max(ZERO, -value)
        cumulative += value
        peak = max(peak, cumulative)
        drawdown = max(drawdown, peak - cumulative)
    return Stats(
        cumulative / len(values),
        Decimal(sum(value > ZERO for value in values)) / len(values),
        wins / losses if losses else None,
        drawdown,
    )
