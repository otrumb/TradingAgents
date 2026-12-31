import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from tests.double_turn_fixtures import FLAT, TOP
from tradingagents.agents.schemas import PortfolioRating
from tradingagents.dataflows.crypto_pattern_runtime import classic_pattern_evidence
from tradingagents.dataflows.crypto_spot_models import CompletedDailyCandle, SpotPriceContext
from tradingagents.portfolio import PortfolioContext, Position
from tradingagents.portfolio_runtime import SpotValuationEvidence
from tradingagents.report_language import ReportLanguage
from tradingagents.report_spot_risk import render_spot_level_sensitivity
from tradingagents.spot_decision import calculate_spot_allocation, derive_spot_action


@pytest.fixture
def spot_state() -> dict[str, str]:
    now = datetime(2026, 12, 30, 12, tzinfo=UTC)
    opening = datetime(2026, 12, 29, tzinfo=UTC)
    candle = CompletedDailyCandle(
        asset="ETH",
        symbol="ETHUSDT",
        retrieved_at=now,
        server_time=now,
        cutoff=now - timedelta(seconds=5),
        open_time=opening,
        close_time=opening + timedelta(days=1, milliseconds=-1),
        open=Decimal("1540"),
        low=Decimal("1524.30"),
        high=Decimal("1587.85"),
        close=Decimal("1560"),
        volume=Decimal("100"),
    )
    book = PortfolioContext(
        currency="USDT",
        portfolio_value=10000,
        positions=(Position(ticker="ETHUSD", quantity=3.25, mark_price=1552.50),),
    )
    allocation = calculate_spot_allocation(book, "ETH-USD")
    return {
        "asset_type": "crypto",
        "company_of_interest": "ETH-USDT",
        "trade_date": "2026-12-30",
        "crypto_market_data": SpotPriceContext(
            asset="ETH", daily_candles=(candle,)
        ).model_dump_json(),
        "spot_valuation_evidence": SpotValuationEvidence(
            marks_complete=True, currency="USDT"
        ).model_dump_json(),
        "spot_allocation_data": allocation.model_dump_json(),
        "spot_action_data": derive_spot_action(allocation, PortfolioRating.HOLD).model_dump_json(),
    }


@pytest.mark.parametrize(
    "language,low,high",
    [
        ("en", "1,524.30 USDT: -91.65 USDT (-0.92%)", "1,587.85 USDT: +114.89 USDT (+1.15%)"),
        ("vi", "1.524,30 USDT: -91,65 USDT (-0,92%)", "1.587,85 USDT: +114,89 USDT (+1,15%)"),
    ],
)
def test_spot_levels_show_signed_portfolio_deltas_from_run_start(
    spot_state: dict[str, str], language: ReportLanguage, low: str, high: str
) -> None:
    before = spot_state.copy()
    (line,) = render_spot_level_sensitivity(spot_state, language)

    assert low in line and high in line
    assert spot_state == before


def test_vietnamese_spot_levels_keep_exact_prices_and_tiny_signed_changes(
    spot_state: dict[str, str],
) -> None:
    payload = json.loads(spot_state["crypto_market_data"])
    payload["daily_candles"][0].update(
        low="1552.4999", high="1552.5001", open="1552.50", close="1552.50"
    )
    spot_state["crypto_market_data"] = json.dumps(payload)

    (line,) = render_spot_level_sensitivity(spot_state, "vi")

    assert "1.552,4999 USDT: -0,000325 USDT (-0,00000325%)" in line
    assert "1.552,5001 USDT: +0,000325 USDT (+0,00000325%)" in line


@pytest.mark.parametrize(
    "key,value",
    [
        ("crypto_market_data", None),
        ("crypto_market_data", "previous Spot levels: 1524.30 and 1587.85"),
        ("crypto_market_data", '{"asset":"ETH","latest_finalized":{"low":1524.30,"high":1587.85}}'),
        ("asset_type", "stock"),
        ("company_of_interest", "BTC-USD"),
        ("trade_date", "2026-12-31"),
        ("trade_date", "undated"),
        ("spot_valuation_evidence", None),
        ("spot_valuation_evidence", '{"marks_complete":"true","currency":"USDT"}'),
        ("spot_valuation_evidence", '{"marks_complete":false,"currency":"USDT"}'),
        ("spot_valuation_evidence", '{"marks_complete":true,"currency":"EUR"}'),
        ("spot_allocation_data", None),
        (
            "spot_allocation_data",
            '{"ticker":"BTC-USD","held_quantity":"1","current_exposure":"1000","current_weight":"0.1"}',
        ),
        (
            "spot_allocation_data",
            '{"ticker":"ETH-USD","held_quantity":"3.25","current_exposure":"5045.625"}',
        ),
        (
            "spot_allocation_data",
            '{"ticker":"ETH-USD","held_quantity":"0","current_exposure":"0","current_weight":"0"}',
        ),
    ],
)
def test_spot_levels_omit_scenarios_without_matching_run_start_inputs(
    spot_state: dict[str, str], key: str, value: str | None
) -> None:
    if value is None:
        del spot_state[key]
    else:
        spot_state[key] = value

    assert render_spot_level_sensitivity(spot_state, "en") == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("venue", "Binance USD-M Futures"),
        ("finality", "provisional"),
        ("finality", None),
        ("retrieved_at", "2026-12-29T23:00:00Z"),
        ("close_time", "2026-12-29T23:00:00Z"),
        ("low", "1600"),
    ],
)
def test_spot_levels_reject_unverified_daily_candle(
    spot_state: dict[str, str], field: str, value: str | None
) -> None:
    payload = json.loads(spot_state["crypto_market_data"])
    candle = payload["daily_candles"][0]
    if value is None:
        del candle[field]
    else:
        candle[field] = value
    spot_state["crypto_market_data"] = json.dumps(payload)

    assert render_spot_level_sensitivity(spot_state, "en") == []


def test_historical_spot_levels_use_previous_day_not_analysis_day(
    spot_state: dict[str, str],
) -> None:
    payload = json.loads(spot_state["crypto_market_data"])
    previous = payload["daily_candles"][0]
    previous.update(
        analysis_date=spot_state["trade_date"],
        server_time=None,
        finality_lag_ms=0,
        cutoff="2026-12-31T00:00:00Z",
        retrieved_at="2026-12-31T12:00:00Z",
    )
    analysis_day = {
        **previous,
        "open_time": "2026-12-30T00:00:00Z",
        "close_time": "2026-12-30T23:59:59.999Z",
        "low": "1500",
        "high": "1600",
    }
    payload.update(
        semantics="historical_finalized",
        analysis_date=spot_state["trade_date"],
        daily_candles=[previous, analysis_day],
    )
    spot_state["crypto_market_data"] = json.dumps(payload)

    (line,) = render_spot_level_sensitivity(spot_state, "en")

    assert "1,524.30 USDT: -91.65 USDT" in line
    assert "1,587.85 USDT: +114.89 USDT" in line


@pytest.mark.parametrize("tampered", [False, True])
def test_structural_spot_level_requires_candle_replay(
    spot_state: dict[str, str], tampered: bool
) -> None:
    spot = SpotPriceContext.model_validate_json(spot_state["crypto_market_data"])
    prior = spot.daily_candles[0]
    rows = (FLAT,) * 147 + TOP + (("89", "90", "88", "89"), FLAT)
    candles = []
    for index, (opening, high, low, close) in enumerate(rows):
        offset = timedelta(days=len(rows) - 1 - index)
        candles.append(
            CompletedDailyCandle.model_validate(
                prior.model_dump()
                | {
                    "open_time": prior.open_time - offset,
                    "close_time": prior.close_time - offset,
                    "open": opening,
                    "high": high,
                    "low": low,
                    "close": close,
                }
            )
        )
    spot = SpotPriceContext(asset="ETH", daily_candles=tuple(candles))
    patterns = classic_pattern_evidence(
        spot, None, prior.retrieved_at, run_date=prior.retrieved_at.date()
    )
    if tampered:
        candles[152] = candles[152].model_copy(update={"low": Decimal(91)})
        spot = SpotPriceContext(asset="ETH", daily_candles=tuple(candles))
    spot_state.update(
        crypto_market_data=spot.model_dump_json(),
        crypto_pattern_evidence=patterns.model_dump_json(),
        crypto_pattern_report=patterns.summary().model_dump_json(),
    )

    prior_line, *structure = render_spot_level_sensitivity(spot_state, "en")

    assert "94.00 USDT" in prior_line and "96.00 USDT" in prior_line
    if tampered:
        assert structure == []
    else:
        (line,) = structure
        assert "90.00 USDT: -4,753.12 USDT (-47.53%)" in line
