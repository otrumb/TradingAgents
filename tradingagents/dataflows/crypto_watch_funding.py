"""Offline funding history and Watch pullback repricing.

Coverage assumes a separately verified 00:00/08:00/16:00 UTC schedule. Match raw
timestamps to those slots within one minute either side, but use nominal slots
for bar ownership. This does not infer a schedule from rows or resolve fills
relative to an exchange settlement. Other schedules are not supported here.
"""

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Context, Decimal, InvalidOperation, localcontext
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, assert_never

from pydantic import TypeAdapter

from .crypto_derivatives_models import FundingWire, Symbol
from .crypto_forecast_models import ForecastReturn, ForecastScore
from .crypto_watch_ablation import PullbackReplayArm, PullbackReplayComparison
from .crypto_watch_models import DURATIONS, EPOCH

_ROWS: Final = TypeAdapter(tuple[FundingWire, ...])
_PERIOD: Final = timedelta(hours=8)
_SLOT_TOLERANCE: Final = timedelta(minutes=1)
_MILLISECOND: Final = timedelta(milliseconds=1)


class FundingReplayError(ValueError):
    """Historical funding evidence cannot price the frozen replay sample."""


@dataclass(frozen=True, slots=True)
class FundingSettlement:
    observed_at: datetime
    rate: Decimal
    mark_price: Decimal


@dataclass(frozen=True, slots=True)
class FundingHistory:
    symbol: Symbol
    by_slot: Mapping[datetime, FundingSettlement]


def load_funding_history(path: Path, symbol: Symbol) -> FundingHistory:
    """Load one symbol's local JSON FundingWire array; require settlement markPrice."""
    rows = _ROWS.validate_json(path.read_bytes(), strict=True)
    by_slot: dict[datetime, FundingSettlement] = {}
    for row in rows:
        observed_at = EPOCH + timedelta(milliseconds=row.fundingTime)
        if row.symbol != symbol:
            raise FundingReplayError(f"Expected {symbol}, got {row.symbol} at {observed_at}")
        if row.markPrice is None:
            raise FundingReplayError(f"Missing {symbol} funding mark price at {observed_at}")
        try:
            rate, mark = Decimal(row.fundingRate), Decimal(row.markPrice)
        except InvalidOperation as exc:
            raise FundingReplayError(
                f"Invalid {symbol} funding rate/mark at {observed_at}"
            ) from exc
        if not rate.is_finite() or not mark.is_finite() or mark <= 0:
            raise FundingReplayError(f"Invalid {symbol} funding rate/mark at {observed_at}")
        slot = EPOCH + ((observed_at - EPOCH + _SLOT_TOLERANCE) // _PERIOD) * _PERIOD
        if abs(observed_at - slot) > _SLOT_TOLERANCE:
            raise FundingReplayError(f"Off-schedule {symbol} funding timestamp: {observed_at}")
        if slot in by_slot:
            raise FundingReplayError(f"Duplicate {symbol} funding slot: {slot.isoformat()}")
        by_slot[slot] = FundingSettlement(observed_at, rate, mark)
    return FundingHistory(symbol, MappingProxyType(dict(sorted(by_slot.items()))))


def _exit_cutoff(exit_close: datetime, *, stopped: bool) -> datetime:
    """Return the exclusive slot cutoff for an inclusive 1h bar close."""
    next_open = exit_close + _MILLISECOND
    return next_open - DURATIONS["1h"] if stopped else next_open


def _required_settlements(
    history: FundingHistory, start: datetime, cutoff: datetime
) -> Iterator[tuple[datetime, FundingSettlement]]:
    """Yield exact settlements by nominal slot, strictly between the bounds."""
    slot = EPOCH + ((start - EPOCH) // _PERIOD + 1) * _PERIOD
    while slot < cutoff:
        settlement = history.by_slot.get(slot)
        if settlement is None:
            raise FundingReplayError(f"Missing {history.symbol} funding slot: {slot.isoformat()}")
        yield slot, settlement
        slot += _PERIOD


def _settlement_debit(
    settlements: Iterable[FundingSettlement], entry: Decimal, direction: Literal["long", "short"]
) -> Decimal:
    """Price constant-quantity settlements as a signed fraction of entry notional."""
    match direction:
        case "long":
            signed_entry = entry
        case "short":
            signed_entry = -entry
        case unreachable:
            assert_never(unreachable)
    return sum((item.rate * item.mark_price for item in settlements), Decimal(0)) / signed_entry


@dataclass(frozen=True, slots=True)
class FundedReturn:
    settlements: tuple[FundingSettlement, ...]
    funding_return: Decimal
    cost_return: Decimal
    net_return: Decimal


@dataclass(frozen=True, slots=True)
class FundedReplayRow:
    fixed_168h: FundedReturn
    stop_or_168h: FundedReturn


@dataclass(frozen=True, slots=True)
class FundedPullbackReplay:
    """Stamp lookups, not new cohorts. Join against each original selected_stamps."""

    baseline: Mapping[datetime, FundedReplayRow]
    without_pullback: Mapping[datetime, FundedReplayRow]


def reprice_pullback_funding(
    comparison: PullbackReplayComparison, funding: FundingHistory
) -> FundedPullbackReplay:
    """Reprice the union of selected stamps per arm, including directional/added-only.

    Fixed horizon: entry slot and the slot at the next open after exit close are
    excluded. Stop: exclude the entire stop bar, including its opening slot, for
    both gaps and intrabar touches; OHLC does not resolve settlement/fill order.
    Missing required slots abort repricing; never drop a trade or use the proxy.
    """
    baseline = _selected_stamps(comparison.baseline)
    variant = _selected_stamps(comparison.without_pullback)
    for cohort in comparison.added_only.values():
        variant.update(cohort.selected_stamps)
    return FundedPullbackReplay(
        baseline=MappingProxyType(
            {
                row.stamp: _reprice(row.baseline, funding)
                for row in comparison.rows
                if row.stamp in baseline
            }
        ),
        without_pullback=MappingProxyType(
            {
                row.stamp: _reprice(row.without_pullback, funding)
                for row in comparison.rows
                if row.stamp in variant
            }
        ),
    )


def _selected_stamps(arm: PullbackReplayArm) -> set[datetime]:
    return set(arm.selected_stamps).union(
        *(cohort.selected_stamps for cohort in arm.by_direction.values())
    )


def _reprice(score: ForecastScore, funding: FundingHistory) -> FundedReplayRow:
    if score.forecast.decision.symbol != funding.symbol:
        raise FundingReplayError(f"Missing funding history for {score.forecast.decision.symbol}")
    start, entry = score.entry.expected_open, score.entry.entry_price
    direction, horizon = score.forecast.direction, score.horizon_close
    if start is None or entry is None or direction is None or horizon is None:
        raise FundingReplayError(
            "Historical funding requires a selected, matured directional score"
        )
    end = _exit_cutoff(horizon.close_time, stopped=False)
    touch = score.invalidation_touch
    stop_open = _exit_cutoff(touch.close_time, stopped=True) if touch else end
    slots: list[FundingSettlement] = []
    before_stop: list[FundingSettlement] = []
    for slot, settlement in _required_settlements(funding, start, end):
        slots.append(settlement)
        if slot < stop_open:
            before_stop.append(settlement)

    with localcontext(Context(prec=28)):
        fixed = _funded_return(horizon, tuple(slots), _settlement_debit(slots, entry, direction))
        stopped = (
            _funded_return(
                touch, tuple(before_stop), _settlement_debit(before_stop, entry, direction)
            )
            if touch
            else fixed
        )
    return FundedReplayRow(fixed, stopped)


def _funded_return(
    outcome: ForecastReturn, settlements: tuple[FundingSettlement, ...], funding: Decimal
) -> FundedReturn:
    cost = outcome.fee_slippage_return + funding
    return FundedReturn(settlements, funding, cost, outcome.gross_return - cost)
