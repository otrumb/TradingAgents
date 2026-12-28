"""Path marks for P4.3's locked, mature 168-hour cohort."""

from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime
from decimal import Context, Decimal, localcontext
from operator import attrgetter
from typing import Final, Literal

from .crypto_models import ContextContractError
from .crypto_watch_benchmark import Side
from .crypto_watch_benchmark_scoring import COSTS, HOUR, ZERO
from .crypto_watch_diagnostics import ema
from .crypto_watch_models import WatchCandle, WatchSeries
from .crypto_watch_scenario_models import HypotheticalPlan

HORIZONS: Final = (4, 8, 12, 24, 48, 72, 120, 168)
MULTIPLES: Final = (1, 2, 3)
Reach = Literal["reached", "ambiguous", "not_reached"]


@dataclass(frozen=True, slots=True)
class Exit:
    exit_bar_close: datetime
    closed_holding_hours: int
    stopped: bool
    gross: Decimal
    proxy_net: Decimal
    gross_mae: Decimal
    gross_mfe: Decimal


@dataclass(frozen=True, slots=True)
class Recovery:
    bars_after_stop: int
    recovered_entry: bool
    positive_at_168h: bool
    entry_touched: bool
    recovered_beyond_entry: bool
    gap_over_entry: bool


@dataclass(frozen=True, slots=True)
class Geometry:
    ema20_4h: Decimal
    atr14_4h: Decimal
    entry_vs_ema20: Decimal
    stop_over_atr14: Decimal


@dataclass(frozen=True, slots=True)
class PathMarks:
    stamp: datetime
    start: datetime
    entry: Decimal
    direction: Side
    stop_level: Decimal
    stop_hour: int | None
    post_stop: Recovery | None
    r_before_stop: dict[int, Reach]
    fixed: dict[int, Exit]
    stop_or_horizon: dict[int, Exit]


def geometry(path: PathMarks, four: tuple[WatchCandle, ...]) -> Geometry:
    """Use the contiguous P4.1 decision prefix, never candles between decision and entry."""
    if len(four) < 20:
        raise ContextContractError(field=f"P4.3 missing 4h warmup at {path.stamp.isoformat()}")
    with localcontext(Context(prec=28)):
        average = ema(tuple(bar.close for bar in four), 20)[-1]
        ranges = tuple(
            max(bar.high - bar.low, abs(bar.high - prev.close), abs(bar.low - prev.close))
            for prev, bar in zip(four, four[1:], strict=False)
        )
        atr = sum(ranges[:14], ZERO) / 14
        for value in ranges[14:]:
            atr = (13 * atr + value) / 14
        if atr <= ZERO:
            raise ContextContractError(field=f"P4.3 nonpositive ATR14 at {path.stamp.isoformat()}")
        sign = 1 if path.direction == "long" else -1
        return Geometry(
            average,
            atr,
            sign * (path.entry - average) / average,
            abs(path.entry - path.stop_level) / atr,
        )


def mark_path(plan: HypotheticalPlan, future: WatchSeries, cutoff: datetime) -> PathMarks:
    stamp = plan.observable_at
    hour = stamp.replace(minute=0, second=0, microsecond=0)
    start = hour if stamp == hour else hour + HOUR
    index = bisect_left(future.candles, start, key=attrgetter("open_time"))
    bars = future.candles[index : index + HORIZONS[-1]]
    if (
        future.interval != "1h"
        or len(bars) != HORIZONS[-1]
        or any(
            bar.open_time != start + offset * HOUR or bar.close_time >= cutoff
            for offset, bar in enumerate(bars)
        )
    ):
        raise ContextContractError(field=f"P4.3 missing mature 168h path at {stamp.isoformat()}")
    with localcontext(Context(prec=28)):
        return _marks(plan, bars)


def _marks(plan: HypotheticalPlan, bars: tuple[WatchCandle, ...]) -> PathMarks:
    entry = bars[0].open
    sign = 1 if plan.direction == "long" else -1
    stop = sign * (plan.invalidation - entry)
    if stop >= ZERO:
        raise ContextContractError(
            field=f"P4.3 invalid stop geometry at {plan.observable_at.isoformat()}"
        )

    fixed: dict[int, Exit] = {}
    stopped: Exit | None = None
    reached: dict[int, Reach] = dict.fromkeys(MULTIPLES, "not_reached")
    adverse = favorable = ZERO
    post_stop_bars = 0
    entry_touched = recovered_beyond_entry = gap_over_entry = False
    for hours, bar in enumerate(bars, 1):
        opening = sign * (bar.open - entry)
        low = sign * ((bar.low if sign > 0 else bar.high) - entry)
        high = sign * ((bar.high if sign > 0 else bar.low) - entry)
        if stopped is not None:
            post_stop_bars += 1
            entry_touched |= low <= ZERO <= high
            recovered_beyond_entry |= high > ZERO
            previous_close = bars[hours - 2].close
            gap_over_entry |= sign * (previous_close - entry) <= ZERO < opening
        else:
            touched = low <= stop
            for multiple in MULTIPLES:
                if reached[multiple] == "reached" or opening <= stop:
                    continue
                target = -stop * multiple
                if opening >= target or (not touched and high >= target):
                    reached[multiple] = "reached"
                elif touched and high >= target:
                    reached[multiple] = "ambiguous"
            if touched:
                fill = min(opening, stop)
                stopped = _exit(
                    bar.close_time,
                    hours,
                    _Excursion(fill, min(adverse, fill), max(favorable, opening), entry, True),
                )
        adverse, favorable = min(adverse, low), max(favorable, high)
        if hours in HORIZONS:
            fixed[hours] = _exit(
                bar.close_time,
                hours,
                _Excursion(sign * (bar.close - entry), adverse, favorable, entry, False),
            )

    stop_hour = stopped.closed_holding_hours if stopped is not None else None
    post_stop = None
    if post_stop_bars:
        post_stop = Recovery(
            bars_after_stop=post_stop_bars,
            recovered_entry=entry_touched or recovered_beyond_entry,
            positive_at_168h=fixed[168].gross > ZERO,
            entry_touched=entry_touched,
            recovered_beyond_entry=recovered_beyond_entry,
            gap_over_entry=gap_over_entry,
        )
    return PathMarks(
        plan.observable_at,
        bars[0].open_time,
        entry,
        plan.direction,
        plan.invalidation,
        stop_hour,
        post_stop,
        reached,
        fixed,
        {
            hours: stopped
            if stopped is not None and stopped.closed_holding_hours <= hours
            else mark
            for hours, mark in fixed.items()
        },
    )


@dataclass(frozen=True, slots=True)
class _Excursion:
    close_move: Decimal
    adverse: Decimal
    favorable: Decimal
    entry: Decimal
    stopped: bool


def _exit(end: datetime, hours: int, move: _Excursion) -> Exit:
    gross = move.close_move / move.entry
    cost = COSTS.round_trip_fee + 2 * COSTS.slippage_per_side
    cost += COSTS.funding_debit_per_8h * hours / 8
    return Exit(
        end,
        hours,
        move.stopped,
        gross,
        gross - cost,
        move.adverse / move.entry,
        move.favorable / move.entry,
    )
