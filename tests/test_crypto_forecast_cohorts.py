from dataclasses import replace
from datetime import datetime, timedelta
from decimal import Decimal, localcontext
from itertools import permutations
from typing import Literal

import pytest

from tests.test_crypto_forecast import STAMP, bar, forecast, series
from tradingagents.dataflows.crypto_entry_worth import classify_entry_worth
from tradingagents.dataflows.crypto_forecast_cohorts import (
    CohortRow,
    compare_matured_cohorts,
)
from tradingagents.dataflows.crypto_forecast_models import FuturesForecast
from tradingagents.dataflows.crypto_forecast_scoring import score_forecast
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_watch_models import WatchSeries
from tradingagents.dataflows.crypto_watch_scenario_models import TargetCandidate


def row(
    start: datetime = STAMP,
    target: Decimal | None = Decimal(120),
    direction: Literal["long", "short"] = "long",
) -> CohortRow:
    item = forecast(direction, start)
    payload = item.model_dump()
    payload["decision"]["latest_closes"] = (None, None, Decimal(100))
    if target is not None:
        candidate = TargetCandidate(
            symbol="BTCUSDT",
            price=target,
            open_time=start - timedelta(hours=4),
            close_time=start - timedelta(milliseconds=1),
            basis="high" if direction == "long" else "low",
        )
        payload["decision"]["hypothetical"]["target_candidate"] = candidate.model_dump()
    item = FuturesForecast.model_validate(payload)
    score = score_forecast(item, series(start=start), start + timedelta(hours=168))
    return CohortRow(
        symbol="BTCUSDT",
        forecast=item,
        entry=score.entry,
        entry_worth=classify_entry_worth(item, score.entry),
        outcome=score,
    )


def test_parent_selection_precedes_worthwhile_filter_and_is_order_independent() -> None:
    first = row(target=Decimal(110))
    overlap = row(STAMP + timedelta(hours=1))
    second = row(STAMP + timedelta(hours=168))

    for order in permutations((first, overlap, second)):
        result = compare_matured_cohorts(order, "BTCUSDT", 1)
        assert result.selected == (first.outcome, second.outcome)
        assert result.coverage.eligible_count == 3
        assert result.coverage.excluded_overlap_count == 1
        assert result.all_ready.sample == 2
        assert result.worthwhile.sample == 1
        assert result.worthwhile.horizon_mean_net_return == Decimal("0.108")


def test_same_interval_tie_uses_frozen_forecast_bytes() -> None:
    long = row(target=Decimal(110))
    short = row(target=Decimal(80), direction="short")

    for order in permutations((long, short)):
        result = compare_matured_cohorts(order, "BTCUSDT", 1)
        assert result.selected == (long.outcome,)
        assert result.worthwhile.sample == 0


def test_coverage_retains_excluded_states_without_inferred_worth() -> None:
    complete = row()
    assert complete.forecast is not None
    waiting = forecast("wait")
    wait_score = score_forecast(waiting, series(), STAMP + timedelta(hours=168))
    missing = score_forecast(
        complete.forecast, WatchSeries(interval="1h"), STAMP + timedelta(hours=168)
    )
    invalid = score_forecast(
        complete.forecast,
        WatchSeries(interval="1h", candles=(bar(STAMP, ("90", "100", "80", "95")),)),
        STAMP + timedelta(hours=1),
    )
    stopped_pending = score_forecast(
        complete.forecast,
        WatchSeries(interval="1h", candles=(bar(STAMP, ("100", "120", "90", "120")),)),
        STAMP + timedelta(hours=1),
    )
    rows = (
        complete,
        CohortRow("BTCUSDT"),
        CohortRow("BTCUSDT", waiting, wait_score.entry, outcome=wait_score),
        CohortRow("BTCUSDT", complete.forecast, missing.entry, outcome=missing),
        CohortRow("BTCUSDT", complete.forecast, invalid.entry, outcome=invalid),
        replace(complete, entry=None, entry_worth=None),
        replace(complete, entry_worth=None),
        replace(complete, outcome=None),
        replace(complete, outcome=stopped_pending),
    )

    result = compare_matured_cohorts(rows, "BTCUSDT", 1)

    assert result.coverage.total_count == 9
    assert result.coverage.missing_forecast_count == result.coverage.wait_count == 1
    assert result.coverage.missing_entry_count == 2
    assert result.coverage.invalid_entry_count == result.coverage.unfrozen_count == 1
    assert result.coverage.pending_count == 2
    assert result.coverage.eligible_count == result.coverage.selected_count == 1
    assert result.all_ready.sample == 1
    assert result.all_ready.stopped_count == 0


@pytest.mark.parametrize("count", [0, 4, 5])
def test_default_threshold_keeps_counts_and_hides_all_small_sample_metrics(count: int) -> None:
    rows = tuple(row(STAMP + timedelta(hours=168 * i)) for i in range(count))

    result = compare_matured_cohorts(rows, "BTCUSDT")

    for metrics in (result.all_ready, result.worthwhile):
        assert metrics.sample == count
        assert metrics.stopped_count == 0
        assert metrics.min_sample == 5
        assert metrics.status == ("sufficient" if count == 5 else "insufficient")
        assert metrics.stopped_fraction == (Decimal(0) if count == 5 else None)
        assert metrics.horizon_mean_net_return == (Decimal("0.108") if count == 5 else None)
        assert metrics.strategy_mean_net_return == (Decimal("0.108") if count == 5 else None)
        assert metrics.horizon_net_win_fraction == (Decimal(1) if count == 5 else None)
        assert metrics.strategy_net_win_fraction == (Decimal(1) if count == 5 else None)


def test_post_cost_axes_use_precision_28_zero_is_not_win_and_stop_count_survives_threshold() -> (
    None
):
    rows = []
    for index in range(3):
        current = row(STAMP + timedelta(hours=168 * index))
        assert current.forecast is not None
        start = current.forecast.expected_entry
        assert start is not None
        candles = series(start=start).candles
        prices = ("100", "120", "90", "120") if index == 0 else ("100", "120", "95", "120")
        last = ("100", "120", "95", "109.2" if index == 2 else "120")
        future = WatchSeries(
            interval="1h",
            candles=(bar(start, prices), *candles[1:-1], bar(candles[-1].open_time, last)),
        )
        rows.append(
            replace(
                current,
                outcome=score_forecast(current.forecast, future, start + timedelta(hours=168)),
            )
        )

    with localcontext() as context:
        context.prec = 3
        result = compare_matured_cohorts(rows, "BTCUSDT", 3)
        insufficient = compare_matured_cohorts(rows, "BTCUSDT", 4)

    assert result.all_ready.stopped_count == 1
    assert result.all_ready.stopped_fraction == Decimal("0.3333333333333333333333333333")
    assert result.all_ready.horizon_mean_net_return == Decimal("0.072")
    assert result.all_ready.horizon_net_win_fraction == Decimal("0.6666666666666666666666666667")
    assert result.all_ready.strategy_mean_net_return == Decimal(
        "-0.0001666666666666666666666666667"
    )
    assert result.all_ready.strategy_net_win_fraction == Decimal("0.3333333333333333333333333333")
    assert insufficient.all_ready.stopped_count == 1
    assert insufficient.all_ready.stopped_fraction is None


def test_worth_unavailable_is_in_parent_but_never_worthwhile() -> None:
    result = compare_matured_cohorts((row(target=None),), "BTCUSDT", 1)
    assert result.all_ready.sample == 1
    assert result.worthwhile.sample == 0


def test_symbols_are_exact_and_never_pooled() -> None:
    btc = row()
    assert btc.forecast is not None and btc.outcome is not None
    payload = btc.forecast.model_dump()
    payload["decision"].update(asset="ETH", symbol="ETHUSDT")
    payload["decision"]["hypothetical"]["target_candidate"]["symbol"] = "ETHUSDT"
    eth_forecast = FuturesForecast.model_validate(payload)
    eth_score = score_forecast(eth_forecast, series(), STAMP + timedelta(hours=168))
    eth = CohortRow(
        "ETHUSDT",
        eth_forecast,
        eth_score.entry,
        classify_entry_worth(eth_forecast, eth_score.entry),
        eth_score,
    )

    result = compare_matured_cohorts((btc, eth), "ETHUSDT", 2)

    assert result.coverage.total_count == result.all_ready.sample == 1
    assert result.selected == (eth_score,)
    assert result.all_ready.status == "insufficient"
    assert compare_matured_cohorts((btc, eth), "ethusdt", 1).coverage.total_count == 0


@pytest.mark.parametrize("minimum", [0, -1, True])
def test_invalid_min_sample_rejected(minimum: int) -> None:
    with pytest.raises(ContextContractError, match="cohort min_sample"):
        compare_matured_cohorts((), "BTCUSDT", minimum)


def test_mismatched_persisted_facts_rejected() -> None:
    current = row()
    other = row(STAMP + timedelta(hours=168))
    with pytest.raises(ContextContractError, match="cohort persisted identity"):
        replace(current, entry_worth=other.entry_worth)
    with pytest.raises(ContextContractError, match="cohort persisted identity"):
        replace(current, outcome=other.outcome)
    with pytest.raises(ContextContractError, match="cohort persisted identity"):
        replace(current, symbol="ETHUSDT")


def test_duplicate_eligible_forecasts_rejected() -> None:
    current = row()
    with pytest.raises(ContextContractError, match="forecast duplicate assessment"):
        compare_matured_cohorts((current, current), "BTCUSDT", 1)
