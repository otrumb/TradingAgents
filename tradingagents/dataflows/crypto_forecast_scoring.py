"""Pure Decimal scoring; no collection, execution, journal, or report effects."""

from bisect import bisect_left
from datetime import datetime
from decimal import Context, Decimal, localcontext
from operator import attrgetter
from typing import assert_never

from .crypto_forecast_models import (
    AggregateScore,
    EntryAssessment,
    ForecastReturn,
    ForecastScore,
    FuturesForecast,
)
from .crypto_models import ContextContractError
from .crypto_watch_models import DURATIONS, WatchCandle, WatchSeries


def _price_return(
    forecast: FuturesForecast, entry: Decimal, exit_bar: tuple[WatchCandle, Decimal, int]
) -> ForecastReturn:
    candle, exit_price, count = exit_bar
    plan = forecast.plan
    if plan is None:
        raise ContextContractError(field="forecast directional plan")
    match forecast.direction:
        case "long":
            sign = Decimal(1)
        case "short":
            sign = Decimal(-1)
        case None:
            raise ContextContractError(field="forecast directional return")
        case unreachable:
            assert_never(unreachable)
    with localcontext(Context(prec=28)):
        gross = sign * (exit_price - entry) / entry
        fee_slippage = plan.costs.round_trip_fee + 2 * plan.costs.slippage_per_side
        funding = plan.costs.funding_debit_per_8h * Decimal(count) / 8
        cost = fee_slippage + funding
        return ForecastReturn(
            close_time=candle.close_time,
            exit_price=exit_price,
            closed_holding_bars=count,
            gross_return=gross,
            fee_slippage_return=fee_slippage,
            funding_return=funding,
            cost_return=cost,
            net_return=gross - cost,
        )


def assess_entry(
    forecast: FuturesForecast, future: WatchSeries, as_of: datetime
) -> EntryAssessment:
    """Read only exact finalized entry candle open; never scan holding outcomes."""
    if as_of.tzinfo is None or as_of.utcoffset() is None or future.interval != "1h":
        raise ContextContractError(field="forecast future scope")
    plan = forecast.plan
    start = forecast.expected_entry
    if plan is None or start is None:
        return EntryAssessment(status="wait")
    if as_of < plan.observable_at:
        raise ContextContractError(field="forecast evaluation order")
    index = bisect_left(future.candles, start, key=attrgetter("open_time"))
    if index == len(future.candles):
        return EntryAssessment(status="missing_entry", expected_open=start)
    candle = future.candles[index]
    if candle.open_time != start or candle.close_time >= as_of:
        return EntryAssessment(status="missing_entry", expected_open=start)
    entry_price = candle.open
    match forecast.direction:
        case "long":
            valid = plan.invalidation < entry_price
        case "short":
            valid = plan.invalidation > entry_price
        case None:
            raise ContextContractError(field="forecast directional entry")
        case unreachable:
            assert_never(unreachable)
    return EntryAssessment(
        status="ready" if valid else "invalid_geometry",
        expected_open=start,
        entry_price=entry_price,
    )


def score_forecast(
    forecast: FuturesForecast, future: WatchSeries, as_of: datetime
) -> ForecastScore:
    """Assess exact entry, scan contiguous finalized bars, retain both outcome axes."""
    entry = assess_entry(forecast, future, as_of)
    plan = forecast.plan
    start = entry.expected_open
    entry_price = entry.entry_price
    touch = horizon = None
    count = 0
    if (
        entry.status == "ready"
        and plan is not None
        and start is not None
        and entry_price is not None
    ):
        first = bisect_left(future.candles, start, key=attrgetter("open_time"))
        bars = future.candles[first : first + plan.expiry_closed_1h_bars]
        for index, candle in enumerate(bars):
            if candle.close_time >= as_of or candle.open_time != start + index * DURATIONS["1h"]:
                break
            count = index + 1
            match forecast.direction:
                case "long":
                    touched = candle.low <= plan.invalidation
                    exit_price = min(candle.open, plan.invalidation)
                case "short":
                    touched = candle.high >= plan.invalidation
                    exit_price = max(candle.open, plan.invalidation)
                case None:
                    raise ContextContractError(field="forecast directional touch")
                case unreachable:
                    assert_never(unreachable)
            if touch is None and touched:
                touch = _price_return(forecast, entry_price, (candle, exit_price, count))
            if count == plan.expiry_closed_1h_bars:
                horizon = _price_return(forecast, entry_price, (candle, candle.close, count))
    return ForecastScore(
        forecast=forecast,
        evaluated_as_of=as_of,
        entry=entry,
        closed_holding_bars=count,
        invalidation_touch=touch,
        horizon_close=horizon,
    )


def aggregate_forecasts(scores: tuple[ForecastScore, ...]) -> AggregateScore:
    """Select earliest finish, then entry and frozen forecast bytes; endpoints overlap."""
    if len({score.forecast for score in scores}) != len(scores):
        raise ContextContractError(field="forecast duplicate assessment")
    completed = tuple(score for score in scores if score.horizon_close is not None)
    selected: list[ForecastScore] = []
    last_end = None
    for score in sorted(
        completed,
        key=lambda score: (
            score.horizon_close.close_time if score.horizon_close else score.evaluated_as_of,
            score.entry.expected_open,
            score.forecast.model_dump_json(),
        ),
    ):
        start = score.entry.expected_open
        outcome = score.horizon_close
        if start is None or outcome is None:
            raise ContextContractError(field="forecast completed interval")
        if last_end is None or start > last_end:
            selected.append(score)
            last_end = outcome.close_time
    waits = sum(score.forecast.direction is None for score in scores)
    return AggregateScore(
        total_count=len(scores),
        wait_count=waits,
        directional_count=len(scores) - waits,
        completed_count=len(completed),
        selected=tuple(selected),
    )
