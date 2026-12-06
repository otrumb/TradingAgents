"""Pure native double turns; append-only lifecycle evidence, never trading advice.

Tolerance is relative to first extremum; prominence to each extremum.
Windows count contiguous crypto bars after formation, inclusive of last close.
Supersession invalidates an active candidate of the same kind. Terminal events
never change. Input cutoff is explicit; no wall clock or external I/O is used.
"""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal, assert_never

from .crypto_models import ContextContractError
from .crypto_spot_models import CompletedDailyCandle
from .crypto_watch_models import DURATIONS, Interval, WatchCandle

Candle = CompletedDailyCandle | WatchCandle
Kind = Literal["chart.double_top", "chart.double_bottom"]
Status = Literal["forming", "confirmed", "invalidated", "expired"]
Reason = Literal["formed", "crossing", "extrema_breach", "timeout", "superseded"]


@dataclass(frozen=True, slots=True)
class DoubleTurnInput:
    interval: Interval
    candles: tuple[Candle, ...]
    as_of: datetime

    def __post_init__(self) -> None:
        if self.as_of.tzinfo is None or self.as_of.utcoffset() is None:
            raise ContextContractError(field="double turn aware cutoff")
        for index, candle in enumerate(self.candles):
            if candle.interval != self.interval:
                raise ContextContractError(field="double turn interval")
            if index and candle.open_time != (
                self.candles[index - 1].open_time + DURATIONS[self.interval]
            ):
                raise ContextContractError(field="double turn contiguous chronology")


@dataclass(frozen=True, slots=True)
class DoubleTurnGeometry:
    kind: Kind
    first_index: int
    second_index: int
    neckline_index: int
    first_at: datetime
    second_at: datetime
    neckline_at: datetime
    formed_at: datetime
    first_price: Decimal
    second_price: Decimal
    neckline: Decimal


@dataclass(frozen=True, slots=True)
class DoubleTurnEvent:
    geometry: DoubleTurnGeometry
    interval: Interval
    status: Status
    reason: Reason
    signal_at: datetime
    confirmation_at: datetime | None = None


@dataclass(frozen=True, slots=True)
class DoubleTurnResult:
    events: tuple[DoubleTurnEvent, ...]


def _parameters(interval: Interval) -> tuple[int, int, int]:
    match interval:
        case "1d":
            return 5, 60, 20
        case "4h":
            return 6, 90, 30
        case "1h":
            return 8, 120, 40
        case unreachable:
            assert_never(unreachable)


def _price(candle: Candle, kind: Kind) -> Decimal:
    match kind:
        case "chart.double_top":
            return candle.high
        case "chart.double_bottom":
            return candle.low
        case unreachable:
            assert_never(unreachable)


def _pivot(bars: tuple[Candle, ...], index: int, kind: Kind) -> bool:
    value = _price(bars[index], kind)
    neighbors = tuple(_price(bars[j], kind) for j in range(index - 2, index + 3) if j != index)
    match kind:
        case "chart.double_top":
            return value > max(neighbors)
        case "chart.double_bottom":
            return value < min(neighbors)
        case unreachable:
            assert_never(unreachable)


def _candidate(inputs: DoubleTurnInput, pivots: list[int], kind: Kind) -> DoubleTurnGeometry | None:
    bars = inputs.candles
    second = pivots[-1]
    minimum, maximum, _ = _parameters(inputs.interval)
    right = _price(bars[second], kind)
    for first in reversed(pivots[:-1]):
        if not minimum <= second - first <= maximum:
            continue
        left = _price(bars[first], kind)
        if abs(right - left) * 100 > left * 2:
            continue
        match kind:
            case "chart.double_top":
                neck = min(range(first + 1, second), key=lambda j: bars[j].low)
                neckline = bars[neck].low
                prominent = all((p - neckline) * 100 >= p * 3 for p in (left, right))
            case "chart.double_bottom":
                neck = max(range(first + 1, second), key=lambda j: bars[j].high)
                neckline = bars[neck].high
                prominent = all((neckline - p) * 100 >= p * 3 for p in (left, right))
            case unreachable:
                assert_never(unreachable)
        if prominent:
            return DoubleTurnGeometry(
                kind,
                first,
                second,
                neck,
                bars[first].close_time,
                bars[second].close_time,
                bars[neck].close_time,
                bars[second + 2].close_time,
                left,
                right,
                neckline,
            )
    return None


def _transition(
    geometry: DoubleTurnGeometry, previous: Decimal, current: Decimal
) -> tuple[Status, Reason] | None:
    match geometry.kind:
        case "chart.double_top":
            crossing = previous >= geometry.neckline and current < geometry.neckline
            breached = current * 100 > max(geometry.first_price, geometry.second_price) * 102
        case "chart.double_bottom":
            crossing = previous <= geometry.neckline and current > geometry.neckline
            breached = current * 100 < min(geometry.first_price, geometry.second_price) * 98
        case unreachable:
            assert_never(unreachable)
    if crossing:
        return "confirmed", "crossing"
    if breached:
        return "invalidated", "extrema_breach"
    return None


def detect_double_turns(inputs: DoubleTurnInput, *, kind: Kind | None = None) -> DoubleTurnResult:
    """Replay eligible finalized closes; return immutable chronological transitions.

    Pivot span is two on each side. Geometry is emitted only at second right
    close. Per close: confirmation, invalidation, timeout, then replacement.
    A newly formed candidate cannot confirm until a subsequent close.
    """
    bars = inputs.candles
    _, _, window = _parameters(inputs.interval)
    events: list[DoubleTurnEvent] = []
    active: dict[Kind, DoubleTurnGeometry] = {}
    pivots: dict[Kind, list[int]] = {
        family: []
        for family in ("chart.double_top", "chart.double_bottom")
        if kind is None or family == kind
    }
    for index, bar in enumerate(bars):
        if bar.close_time > inputs.as_of:
            break
        for kind, known in pivots.items():
            geometry = active.get(kind)
            if geometry is not None:
                transition = _transition(geometry, bars[index - 1].close, bar.close)
                if transition is None and index - (geometry.second_index + 2) >= window:
                    transition = "expired", "timeout"
                if transition is not None:
                    status, reason = transition
                    events.append(
                        DoubleTurnEvent(
                            geometry,
                            inputs.interval,
                            status,
                            reason,
                            bar.close_time,
                            bar.close_time if status == "confirmed" else None,
                        )
                    )
                    del active[kind]
            second = index - 2
            if second < 2 or not _pivot(bars, second, kind):
                continue
            known.append(second)
            candidate = _candidate(inputs, known, kind)
            if candidate is None:
                continue
            formed_close = bars[candidate.second_index + 2].close
            if (kind == "chart.double_top" and formed_close < candidate.neckline) or (
                kind == "chart.double_bottom" and formed_close > candidate.neckline
            ):
                continue
            previous = active.get(kind)
            if previous is not None:
                events.append(
                    DoubleTurnEvent(
                        previous,
                        inputs.interval,
                        "invalidated",
                        "superseded",
                        bar.close_time,
                    )
                )
            active[kind] = candidate
            events.append(
                DoubleTurnEvent(
                    candidate,
                    inputs.interval,
                    "forming",
                    "formed",
                    candidate.formed_at,
                )
            )
    return DoubleTurnResult(tuple(events))
