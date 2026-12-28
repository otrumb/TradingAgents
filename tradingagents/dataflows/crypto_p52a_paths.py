"""Replay fixed targets without changing frozen P4.3 entry or stop geometry."""

from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime
from decimal import Context, Decimal, localcontext
from operator import attrgetter
from typing import Final, Literal, assert_never

from .crypto_p43a_funding_input import Row
from .crypto_watch_benchmark_scoring import COSTS, HOUR
from .crypto_watch_funding import FundingReplayError
from .crypto_watch_models import WatchCandle, WatchSeries
from .crypto_watch_p43_paths import HORIZONS, MULTIPLES

_HOURS: Final = HORIZONS[-1]
FEE_SLIPPAGE: Final = COSTS.round_trip_fee + 2 * COSTS.slippage_per_side


class FrozenRow(Row):
    stop_level: Decimal


ExitKind = Literal["stop", "target", "expiry"]


@dataclass(frozen=True, slots=True)
class Fill:
    kind: ExitKind
    close: datetime
    hours: int
    gross: Decimal

    def proxy_net(self, multiplier: int) -> Decimal:
        cost = multiplier * FEE_SLIPPAGE + COSTS.funding_debit_per_8h * self.hours / 8
        return self.gross - cost


@dataclass(frozen=True, slots=True)
class Branches:
    stop_first: Fill
    target_first: Fill


@dataclass(frozen=True, slots=True)
class Exits:
    baseline: Fill
    targets: dict[int, Branches]


@dataclass(frozen=True, slots=True)
class _SignedBar:
    """Prices expressed as signed moves from entry, favorable moves positive."""

    candle: WatchCandle
    hours: int
    opening: Decimal
    adverse: Decimal
    favorable: Decimal


def _replay(row: FrozenRow, candles: tuple[WatchCandle, ...]) -> Exits:
    match row.direction:
        case "long":
            sign = 1
        case "short":
            sign = -1
        case unreachable:
            assert_never(unreachable)
    stop = sign * (row.stop_level - row.entry)
    if row.stop_level <= 0 or stop >= 0 or candles[0].open != row.entry:
        raise FundingReplayError(f"Invalid P5.2A frozen entry/stop geometry at {row.stamp}")
    bars = tuple(
        _SignedBar(
            candle,
            hours,
            sign * (candle.open - row.entry),
            sign * ((candle.low if sign > 0 else candle.high) - row.entry),
            sign * ((candle.high if sign > 0 else candle.low) - row.entry),
        )
        for hours, candle in enumerate(candles, 1)
    )
    expiry = Fill(
        "expiry", candles[-1].close_time, _HOURS, sign * (candles[-1].close - row.entry) / row.entry
    )
    baseline = next(
        (
            Fill("stop", bar.candle.close_time, bar.hours, min(bar.opening, stop) / row.entry)
            for bar in bars
            if bar.adverse <= stop
        ),
        expiry,
    )
    for fill, frozen in (
        (baseline, row.stop_or_horizon[str(_HOURS)]),
        (expiry, row.fixed[str(_HOURS)]),
    ):
        if (
            fill.close != frozen.exit_bar_close
            or fill.hours != frozen.closed_holding_hours
            or (fill.kind == "stop") != frozen.stopped
            or fill.gross != frozen.gross
            or fill.proxy_net(1) != frozen.proxy_net
        ):
            raise FundingReplayError(f"P5.2A 168h baseline parity mismatch at {row.stamp}")

    def target_exit(target: Decimal) -> Branches:
        for bar in bars[: baseline.hours]:
            if bar.opening <= stop:
                break
            if bar.favorable >= target:
                fill = Fill("target", bar.candle.close_time, bar.hours, target / row.entry)
                if bar.opening < target and bar.adverse <= stop:
                    return Branches(baseline, fill)
                return Branches(fill, fill)
        return Branches(baseline, baseline)

    return Exits(baseline, {r: target_exit(-stop * r) for r in MULTIPLES})


def replay(row: FrozenRow, series: WatchSeries, cutoff: datetime) -> Exits:
    first = bisect_left(series.candles, row.start, key=attrgetter("open_time"))
    bars = series.candles[first : first + _HOURS]
    if (
        series.interval != "1h"
        or len(bars) != _HOURS
        or any(
            bar.open_time != row.start + offset * HOUR or bar.close_time >= cutoff
            for offset, bar in enumerate(bars)
        )
    ):
        raise FundingReplayError(f"P5.2A missing mature 168h path at {row.stamp}")
    with localcontext(Context(prec=28)):
        return _replay(row, bars)
