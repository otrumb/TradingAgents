from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from tradingagents.crypto_report import render_public_evidence
from tradingagents.dataflows.crypto_models import (
    CryptoContext,
    Metric,
    SourceFailure,
    SourceSnapshot,
)
from tradingagents.dataflows.crypto_spot_models import IntradayPrice, SpotPriceContext


@pytest.mark.parametrize(
    "value,age,quality",
    [
        (Decimal(0), 120, "fresh"),
        (Decimal(1), 121, "stale"),
        (None, 0, "missing"),
        (Decimal(1), None, "unknown"),
        (Decimal(1), -1, "future"),
    ],
)
def test_summary_quality_uses_collector_policy_and_preserves_old_sidecar(value, age, quality):
    fetched = datetime(2024, 1, 1, tzinfo=UTC)
    metric = Metric(
        name="open_interest",
        value=value,
        unit="base asset",
        observed_at=fetched - timedelta(seconds=age) if age is not None else None,
        resolution="instant",
        coverage="BTCUSDT",
    )
    snapshot = SourceSnapshot(
        source="binance",
        venue="Binance USD-M Futures",
        endpoint="https://fapi.binance.com/fapi/v1/openInterest?symbol=BTCUSDT",
        fetched_at=fetched,
        observed_at=metric.observed_at,
        resolution="instant",
        coverage="BTCUSDT",
        metrics=(metric,),
    )
    context = CryptoContext(asset="BTC", snapshots=(snapshot,))
    raw = context.render()

    restored = CryptoContext.model_validate_json(raw)
    summary = restored.summary()

    assert summary.sources[0].metrics[0].quality == quality
    assert summary.sources[0].metrics[0].value == value
    assert restored.render() == raw
    assert f"quality: {quality}" in render_public_evidence(SpotPriceContext(asset="BTC"), restored)


@pytest.mark.parametrize("failed,availability", [(False, "missing"), (True, "unavailable")])
def test_successful_empty_payload_differs_from_failure(failed, availability):
    snapshot = SourceSnapshot(
        source="deribit",
        venue="Deribit",
        endpoint="https://example.com",
        fetched_at=datetime(2024, 1, 1, tzinfo=UTC),
        observed_at=None,
        resolution="instant",
        coverage="BTC options",
        failure=SourceFailure(kind="http", detail="HTTP 503") if failed else None,
    )

    summary = CryptoContext(asset="BTC", snapshots=(snapshot,)).summary()

    assert summary.sources[0].availability == availability


def test_spot_measured_intraday_has_unknown_age_and_historical_is_not_fetched():
    spot = SpotPriceContext(
        asset="BTC",
        intraday=IntradayPrice(
            asset="BTC",
            symbol="BTCUSDT",
            retrieved_at=datetime(2024, 1, 1, tzinfo=UTC),
            server_time=None,
            price="123",
        ),
    )
    historical = SpotPriceContext(
        asset="BTC", semantics="historical_finalized", analysis_date=date(2024, 1, 1)
    )

    assert spot.summary().intraday_quality == "unknown"
    assert historical.summary().intraday_quality == "not_fetched"
    assert spot.summary().current_day_finality == "unknown"


def test_current_spot_day_eligibility_uses_recorded_server_day_and_strict_cutoff():
    from tests.test_crypto_market_tools import _spot_context

    spot = _spot_context()
    server = spot.daily_candles[-1].server_time
    assert server is not None

    summary = spot.summary()

    assert summary.current_day_finality == "not_eligible"
    assert summary.current_day_eligible_at == server.replace(
        hour=0, minute=0, second=0, microsecond=0
    ) + timedelta(days=1, milliseconds=5000)


def test_option_quality_counts_remain_bounded_and_distinguish_missing_values():
    fetched = datetime(2024, 1, 1, tzinfo=UTC)
    snapshot = SourceSnapshot(
        source="deribit",
        venue="Deribit",
        endpoint="https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency=BTC&kind=option",
        fetched_at=fetched,
        observed_at=fetched,
        resolution="instant",
        coverage="BTC options",
        metrics=tuple(
            Metric(
                name="option_mark_iv",
                value=None if index % 2 else Decimal(50),
                unit="percent",
                observed_at=fetched,
                resolution="instant",
                coverage=f"BTC-{index}",
            )
            for index in range(2000)
        ),
    )

    summary = CryptoContext(asset="BTC", snapshots=(snapshot,)).summary().sources[0]

    assert summary.metrics == ()
    assert len(summary.option_families) == 1
    assert summary.option_families[0].quality_counts == {
        "fresh": 1000,
        "stale": 0,
        "missing": 1000,
        "unknown": 0,
        "future": 0,
    }
