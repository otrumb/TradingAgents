from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import patch

import pytest

from tradingagents.agents import tools
from tradingagents.dataflows.crypto_spot_models import (
    CompletedDailyCandle,
    IntradayPrice,
    SpotPriceContext,
)
from tradingagents.dataflows.vendors import fred


@pytest.mark.parametrize(
    "prices,expected",
    [
        (("1647.39", "1681.43", "1603.23", "1656.21"), "67.75%"),
        (("1603.23", "1681.43", "1603.23", "1603.23"), "0.00%"),
        (("1647.39", "1681.43", "1603.23", "1681.43"), "100.00%"),
        (("1656.21", "1656.21", "1656.21", "1656.21"), "undefined (flat range)"),
    ],
)
def test_snapshot_close_location_uses_finalized_eth_range(
    prices: tuple[str, str, str, str], expected: str
) -> None:
    server_time = datetime(2026, 11, 30, 12, tzinfo=UTC)
    open_time = datetime(2026, 11, 29, tzinfo=UTC)
    candle = CompletedDailyCandle(
        asset="ETH",
        symbol="ETHUSDT",
        retrieved_at=server_time,
        server_time=server_time,
        cutoff=server_time - timedelta(seconds=5),
        open_time=open_time,
        close_time=open_time + timedelta(days=1, milliseconds=-1),
        open=Decimal(prices[0]),
        high=Decimal(prices[1]),
        low=Decimal(prices[2]),
        close=Decimal(prices[3]),
        volume=Decimal("1000"),
    )
    context = SpotPriceContext(
        asset="ETH",
        daily_candles=(candle,),
        intraday=IntradayPrice(
            asset="ETH",
            symbol="ETHUSDT",
            retrieved_at=server_time,
            server_time=server_time,
            price=Decimal("1604"),
        ),
    )

    report = tools.get_verified_market_snapshot.func(
        "ETH-USD",
        "2026-11-30",
        asset_type="crypto",
        crypto_market_data=context.model_dump_json(),
    )

    assert f"- Close location from low: {expected}" in report
    assert "- Close basis: finalized UTC daily candle 2026-11-29" in report
    assert f"- Close: {prices[3]}" in report
    assert "1604" not in report


@pytest.mark.parametrize(
    "dates,period",
    [
        (["2025-11-01", "2026-02-01", "2026-10-01"], "11 months; not year-on-year"),
        (["2025-10-01", "2026-10-01"], "12 months; year-on-year (YoY)"),
        (["2025-11-19", "2026-10-03"], "11 months; not year-on-year"),
        (["2025-10-25", "2026-10-02"], "12 months; year-on-year (YoY)"),
        (["2024-10-01", "2026-10-01"], "24 months; not year-on-year"),
        (["2026-10-01"], "0 months; not year-on-year"),
    ],
)
def test_monthly_fred_comparison_uses_observation_months(dates: list[str], period: str) -> None:
    meta = {"seriess": [{"title": "Consumer Price Index", "frequency": "Monthly"}]}
    observations = [{"date": day, "value": str(300 + index * 3)} for index, day in enumerate(dates)]
    observations.insert(1, {"date": "2026-01-01", "value": "."})
    with (
        patch.object(fred, "_fred_today", return_value="2026-11-30"),
        patch.object(fred, "_request", side_effect=[meta, {"observations": observations}]),
    ):
        report = tools.get_macro_indicators.func("cpi", "2026-11-30", 1000)

    assert f"Comparison period: {period}" in report
    assert "Latest observation month: 2026-10" in report
    assert "Data vintage (known as of): 2026-11-30" in report
    assert "Publication date: unavailable" in report
    assert f"Change from {dates[0]} to {dates[-1]}" in report
    assert "2026-01-01" not in report


def test_daily_fred_comparison_does_not_claim_monthly_yoy() -> None:
    meta = {"seriess": [{"title": "10-Year Treasury", "frequency": "Daily"}]}
    observations = [
        {"date": "2025-10-01", "value": "4.1"},
        {"date": "2026-10-01", "value": "4.3"},
    ]
    with (
        patch.object(fred, "_fred_today", return_value="2026-11-30"),
        patch.object(fred, "_request", side_effect=[meta, {"observations": observations}]),
    ):
        report = tools.get_macro_indicators.func("10y_treasury", "2026-11-30", 500)

    assert "Comparison period:" not in report
    assert "Change from 2025-10-01 to 2026-10-01:** +0.20 (+4.88%)" in report
