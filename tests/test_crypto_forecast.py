from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
from itertools import permutations
from typing import Literal

import pytest
from pydantic import ValidationError

from tradingagents.dataflows.crypto_forecast_models import FuturesForecast
from tradingagents.dataflows.crypto_forecast_scoring import aggregate_forecasts, score_forecast
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_watch_models import WatchCandle, WatchDecision, WatchSeries
from tradingagents.dataflows.crypto_watch_scenario_models import HypotheticalPlan, WatchCosts

STAMP = datetime(2026, 1, 1, tzinfo=UTC)
COSTS = WatchCosts(
    round_trip_fee=Decimal("0.002"),
    slippage_per_side=Decimal("0.003"),
    funding_debit_per_8h=Decimal("0.004"),
)


def forecast(
    direction: Literal["long", "short", "wait"] = "long",
    stamp: datetime = STAMP,
    observable: datetime | None = None,
) -> FuturesForecast:
    observed = observable if observable is not None else stamp
    if direction == "wait":
        decision = WatchDecision(
            asset="BTC",
            symbol="BTCUSDT",
            as_of=stamp,
            cutoff=stamp,
            observable_at=observed,
            reasons=("missing_trigger",),
            bias="long",
            setup="long",
        )
    else:
        plan = HypotheticalPlan(
            direction=direction,
            decision_as_of=stamp,
            observable_at=observed,
            invalidation=Decimal(90 if direction == "long" else 110),
            swing_start=stamp - timedelta(hours=16),
            swing_end=stamp - timedelta(hours=4),
            confirmed_at=stamp - timedelta(milliseconds=1),
            costs=COSTS,
        )
        decision = WatchDecision(
            asset="BTC",
            symbol="BTCUSDT",
            as_of=stamp,
            cutoff=stamp,
            observable_at=observed,
            bias=direction,
            setup=direction,
            trigger=direction,
            action="consider_long" if direction == "long" else "consider_short",
            hypothetical=plan,
            statuses=("ok", "ok", "ok"),
        )
    return FuturesForecast(decision=decision)


def bar(start: datetime, prices: tuple[str, str, str, str]) -> WatchCandle:
    opening, high, low, close = map(Decimal, prices)
    return WatchCandle(
        interval="1h",
        open_time=start,
        close_time=start + timedelta(hours=1, milliseconds=-1),
        open=opening,
        high=high,
        low=low,
        close=close,
        volume=Decimal(1),
    )


def series(count: int = 168, start: datetime = STAMP) -> WatchSeries:
    return WatchSeries(
        interval="1h",
        candles=tuple(
            bar(start + timedelta(hours=i), ("100", "120", "95", "120")) for i in range(count)
        ),
    )


@pytest.mark.parametrize("direction", ["long", "short", "wait"])
def test_forecast_freezes_decision_and_exact_plan(
    direction: Literal["long", "short", "wait"],
) -> None:
    item = forecast(direction)
    restored = FuturesForecast.model_validate_json(item.model_dump_json())
    assert restored == item
    assert restored.direction == (None if direction == "wait" else direction)
    assert restored.plan == item.decision.hypothetical
    with pytest.raises(ValidationError):
        item.decision.action = "wait"
    if item.plan is not None:
        with pytest.raises(ValidationError):
            item.plan.invalidation = Decimal(1)


@pytest.mark.parametrize("offset,hour", [(timedelta(0), 0), (timedelta(microseconds=1), 1)])
def test_entry_uses_ceiling_and_requires_strict_finalization(offset: timedelta, hour: int) -> None:
    item = forecast(observable=STAMP + offset)
    candles = series(2)
    expected = candles.candles[hour]
    pending = score_forecast(item, candles, expected.close_time)
    ready = score_forecast(item, candles, expected.close_time + timedelta(microseconds=1))
    assert pending.entry.status == "missing_entry"
    assert ready.entry.status == "ready"
    assert ready.entry.expected_open == STAMP + timedelta(hours=hour)
    assert ready.entry.entry_price == Decimal(100)


def test_missing_exact_entry_never_substitutes_later_bar() -> None:
    later = WatchSeries(interval="1h", candles=series(2).candles[1:])
    score = score_forecast(forecast(), later, STAMP + timedelta(hours=2))
    assert score.entry.status == "missing_entry"
    assert score.entry.entry_price is None
    assert score.horizon_close is None


@pytest.mark.parametrize(
    "direction,opening", [("long", "90"), ("long", "85"), ("short", "110"), ("short", "115")]
)
def test_invalid_entry_geometry_cannot_score(
    direction: Literal["long", "short"], opening: str
) -> None:
    candles = WatchSeries(interval="1h", candles=(bar(STAMP, (opening, "120", "80", "100")),))
    score = score_forecast(forecast(direction), candles, STAMP + timedelta(hours=1))
    assert score.entry.status == "invalid_geometry"
    assert score.closed_holding_bars == 0
    assert score.invalidation_touch is None
    assert score.horizon_close is None


@pytest.mark.parametrize(
    "direction,prices,exit_price",
    [
        ("long", ("100", "120", "90", "120"), "90"),
        ("short", ("100", "110", "80", "80"), "110"),
        ("long", ("85", "120", "80", "120"), "85"),
        ("short", ("115", "120", "80", "80"), "115"),
    ],
)
def test_touch_equality_and_adverse_gap_leave_horizon_independent(
    direction: Literal["long", "short"],
    prices: tuple[str, str, str, str],
    exit_price: str,
) -> None:
    safe = ("100", "105", "95", "100")
    bars = tuple(bar(STAMP + timedelta(hours=i), prices if i == 1 else safe) for i in range(168))
    score = score_forecast(
        forecast(direction), WatchSeries(interval="1h", candles=bars), STAMP + timedelta(hours=168)
    )
    assert score.invalidation_touch is not None
    assert score.invalidation_touch.exit_price == Decimal(exit_price)
    assert score.invalidation_touch.closed_holding_bars == 2
    assert score.invalidation_touch.funding_return == Decimal("0.001")
    assert score.horizon_close is not None
    assert score.horizon_close.exit_price == Decimal(100)
    assert score.horizon_close.net_return == Decimal("-0.092")
    assert score.strategy_exit == score.invalidation_touch
    summary = aggregate_forecasts((score,))
    assert summary.horizon_count == summary.strategy_count == 1
    assert summary.strategy_stopped_count == 1
    assert summary.strategy_mean_net_return == Decimal(
        "-0.109" if exit_price in ("90", "110") else "-0.159"
    )
    assert summary.strategy_net_win_fraction == 0


@pytest.mark.parametrize(
    "direction,prices",
    [("long", ("100", "120", "95", "120")), ("short", ("100", "105", "80", "80"))],
)
def test_168th_close_costs_and_decimal_context_are_fixed(
    direction: Literal["long", "short"],
    prices: tuple[str, str, str, str],
) -> None:
    bars = tuple(bar(STAMP + timedelta(hours=i), prices) for i in range(169))
    with localcontext() as context:
        context.prec = 3
        score = score_forecast(
            forecast(direction),
            WatchSeries(interval="1h", candles=bars),
            STAMP + timedelta(hours=169),
        )
    assert score.invalidation_touch is None
    assert score.horizon_close is not None
    assert score.horizon_close.closed_holding_bars == 168
    assert score.horizon_close.close_time == bars[167].close_time
    assert score.horizon_close.gross_return == Decimal("0.2")
    assert score.horizon_close.fee_slippage_return == Decimal("0.008")
    assert score.horizon_close.funding_return == Decimal("0.084")
    assert score.horizon_close.net_return == Decimal("0.108")
    assert score.strategy_exit == score.horizon_close
    summary = aggregate_forecasts((score,))
    assert summary.horizon_mean_net_return == summary.strategy_mean_net_return == Decimal("0.108")
    assert summary.horizon_net_win_fraction == summary.strategy_net_win_fraction == 1
    assert summary.horizon_count == summary.strategy_count == 1
    assert summary.strategy_stopped_count == 0


def test_gap_retains_known_touch_but_blocks_completed_horizon() -> None:
    bars = series().candles
    touch = bar(STAMP, ("100", "120", "90", "120"))
    score = score_forecast(
        forecast(),
        WatchSeries(interval="1h", candles=(touch, *bars[2:])),
        STAMP + timedelta(hours=168),
    )
    assert score.closed_holding_bars == 1
    assert score.invalidation_touch is not None
    assert score.horizon_close is None
    assert score.strategy_exit == score.invalidation_touch
    summary = aggregate_forecasts((score,))
    assert summary.horizon_count == summary.strategy_count == summary.strategy_stopped_count == 0
    assert summary.strategy_mean_net_return is None
    assert summary.strategy_net_win_fraction is None


def test_wait_is_recorded_and_excluded_even_with_long_bias() -> None:
    score = score_forecast(forecast("wait"), series(), STAMP + timedelta(hours=168))
    summary = aggregate_forecasts((score,))
    assert score.entry.status == "wait"
    assert summary.total_count == summary.wait_count == 1
    assert summary.directional_count == summary.completed_count == 0
    assert summary.mean_net_return is None
    assert summary.net_win_fraction is None


def test_headline_selects_completed_earliest_finish_deterministically() -> None:
    candles = series().candles
    first = score_forecast(
        forecast(),
        WatchSeries(interval="1h", candles=(bar(STAMP, ("100", "120", "90", "120")), *candles[1:])),
        STAMP + timedelta(hours=168),
    )
    tied = score_forecast(forecast("short"), series(), STAMP + timedelta(hours=168))
    second_start = STAMP + timedelta(hours=168)
    second = score_forecast(
        forecast(stamp=second_start),
        series(start=second_start),
        second_start + timedelta(hours=168),
    )
    overlapping_start = STAMP + timedelta(hours=1)
    overlapping = score_forecast(
        forecast(stamp=overlapping_start),
        series(start=overlapping_start),
        overlapping_start + timedelta(hours=168),
    )
    pending = score_forecast(
        forecast(stamp=STAMP + timedelta(hours=2)), series(1), STAMP + timedelta(hours=168)
    )
    summaries = tuple(
        aggregate_forecasts(order)
        for order in permutations((first, tied, second, overlapping, pending))
    )
    assert all(summary == summaries[0] for summary in summaries)
    result = summaries[0]
    assert result.completed_count == 4
    assert result.non_overlapping_count == 2
    assert result.selected == (first, second)
    assert result.mean_net_return == Decimal("0.108")
    assert result.net_win_fraction == Decimal(1)
    assert result.horizon_count == result.strategy_count == 2
    assert result.strategy_stopped_count == 1
    assert result.horizon_mean_net_return == Decimal("0.108")
    assert result.horizon_net_win_fraction == 1
    assert result.strategy_mean_net_return == Decimal("-0.00025")
    assert result.strategy_net_win_fraction == Decimal("0.5")
    assert all(summary.strategy_mean_net_return == Decimal("-0.00025") for summary in summaries)


def test_duplicate_forecasts_are_not_counted_as_independent_assessments() -> None:
    score = score_forecast(forecast(), series(), STAMP + timedelta(hours=168))
    with pytest.raises(ContextContractError):
        aggregate_forecasts((score, score))


def test_score_contract_rejects_incoherent_completion() -> None:
    score = score_forecast(forecast(), series(), STAMP + timedelta(hours=168))
    with pytest.raises(ValidationError):
        type(score).model_validate(score.model_dump() | {"closed_holding_bars": 167})


@pytest.mark.parametrize("stamp", [STAMP.replace(tzinfo=None), STAMP - timedelta(seconds=1)])
def test_evaluation_rejects_naive_or_pre_observation_time(stamp: datetime) -> None:
    with pytest.raises(ContextContractError):
        score_forecast(forecast(), series(), stamp)


@pytest.mark.parametrize("direction", ["long", "short"])
@pytest.mark.parametrize("touch_index,funding", [(0, "0.0005"), (7, "0.004"), (167, "0.084")])
def test_strategy_first_touch_precedes_profitable_horizon_and_includes_exit_bar_funding(
    direction: Literal["long", "short"], touch_index: int, funding: str
) -> None:
    safe = ("100", "120", "95", "120") if direction == "long" else ("100", "105", "80", "80")
    touched = ("100", "120", "90", "120") if direction == "long" else ("100", "110", "80", "80")
    bars = tuple(
        bar(STAMP + timedelta(hours=i), touched if i >= touch_index else safe) for i in range(168)
    )
    score = score_forecast(
        forecast(direction), WatchSeries(interval="1h", candles=bars), STAMP + timedelta(hours=168)
    )
    summary = aggregate_forecasts((score,))
    assert score.strategy_exit is not None
    assert score.strategy_exit.closed_holding_bars == touch_index + 1
    assert score.strategy_exit.funding_return == Decimal(funding)
    assert summary.strategy_stopped_count == 1
    assert summary.horizon_mean_net_return == summary.mean_net_return == Decimal("0.108")
    assert summary.horizon_net_win_fraction == summary.net_win_fraction == 1
    assert summary.strategy_mean_net_return == Decimal("-0.108") - Decimal(funding)
    assert summary.strategy_net_win_fraction == 0
    payload = score.model_dump()
    assert "strategy_exit" not in payload
    assert type(score).model_validate_json(score.model_dump_json()) == score
    assert payload["invalidation_touch"] != payload["horizon_close"]


@pytest.mark.parametrize("waiting", [False, True])
def test_empty_paired_cohort_has_no_returns(waiting: bool) -> None:
    scores = (
        (score_forecast(forecast("wait"), series(), STAMP + timedelta(hours=168)),)
        if waiting
        else ()
    )
    summary = aggregate_forecasts(scores)
    assert summary.horizon_count == summary.strategy_count == summary.strategy_stopped_count == 0
    assert summary.horizon_mean_net_return is summary.strategy_mean_net_return is None
    assert summary.horizon_net_win_fraction is summary.strategy_net_win_fraction is None
    assert summary.mean_net_return is summary.net_win_fraction is None


@pytest.mark.parametrize(
    "close,mean,win_fraction",
    [
        ("109.2", "0.072", "0.6666666666666666666666666667"),
        ("109.3", "0.07233333333333333333333333333", "1"),
    ],
)
def test_paired_metrics_use_precision_28_and_zero_net_is_not_win(
    close: str, mean: str, win_fraction: str
) -> None:
    scores = []
    for index in range(3):
        start = STAMP + timedelta(hours=168 * index)
        candles = series(start=start).candles
        future = (
            WatchSeries(
                interval="1h",
                candles=(
                    *candles[:-1],
                    bar(candles[-1].open_time, ("100", "120", "95", close)),
                ),
            )
            if index == 2
            else series(start=start)
        )
        scores.append(score_forecast(forecast(stamp=start), future, start + timedelta(hours=168)))
    with localcontext() as context:
        context.prec = 3
        summary = aggregate_forecasts(tuple(scores))
        assert summary.horizon_mean_net_return == summary.strategy_mean_net_return == Decimal(mean)
        assert (
            summary.horizon_net_win_fraction
            == summary.strategy_net_win_fraction
            == Decimal(win_fraction)
        )
        assert summary.horizon_count == summary.strategy_count == 3
        assert summary.strategy_stopped_count == 0
