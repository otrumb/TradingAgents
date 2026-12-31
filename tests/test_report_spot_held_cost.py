import json
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from tradingagents.dataflows.crypto_models import Asset
from tradingagents.dataflows.crypto_spot_models import IntradayPrice, SpotPriceContext
from tradingagents.portfolio import PortfolioContext, Position
from tradingagents.portfolio_runtime import SpotValuationEvidence, enrich_portfolio
from tradingagents.report_spot_risk import render_spot_risk, spot_valuation
from tradingagents.spot_decision import SpotAllocation, calculate_spot_allocation


def _spot(asset: Asset, price: str) -> SpotPriceContext:
    return SpotPriceContext(
        asset=asset,
        intraday=IntradayPrice(
            asset=asset,
            symbol=f"{asset}USDT",
            price=Decimal(price),
            retrieved_at=datetime(2026, 8, 14, 12, tzinfo=UTC),
            server_time=None,
        ),
    )


def test_canonical_usdt_holding_renders_run_start_cost_and_cash() -> None:
    ticker = "ETH-USD"
    book = PortfolioContext(
        cash=720.126,
        currency="USDT",
        positions=(Position(ticker=ticker, quantity=3.125, average_price=125.376),),
    )
    result = enrich_portfolio(book, (_spot("ETH", "100.626"),))
    valuation = result.spot_report_evidence(ticker)
    allocation = calculate_spot_allocation(result.portfolio, ticker)
    raw = valuation.model_dump_json(exclude_unset=True)
    rows = render_spot_risk(
        allocation,
        spot_valuation(raw),
        "en",
        compact=True,
    )

    cost = valuation.held_cost
    assert cost is not None
    assert (cost.ticker, cost.total_cost, cost.marked_value) == (
        ticker,
        Decimal("391.800000"),
        Decimal("314.456250"),
    )
    assert json.loads(raw) == {
        "marks_complete": True,
        "currency": "USDT",
        "cash": "720.126",
        "held_cost": {
            "ticker": ticker,
            "quantity": "3.125",
            "total_cost": "391.800000",
            "marked_value": "314.456250",
            "usd_parity": False,
        },
    }
    assert "Quantity: 3.125; Cash: 720.13 USDT" in rows[1]
    assert "314.46 USDT; portfolio weight 30.39%" in rows[1]
    assert "Weighted average cost: 125.38 USDT; reference mark: 100.63 USDT" in rows[-1]
    assert "unrealized P&L: -77.34 USDT (-19.74%)" in rows[-1]
    assert "breakeven distance from mark: +24.60% (before fees)" in rows[-1]


def test_two_canonical_lots_use_full_precision_runtime_mark() -> None:
    ticker = "ETH-USD"
    book = PortfolioContext(
        currency="USDT",
        positions=(
            Position(ticker=ticker, quantity=1, average_price=90.125),
            Position(ticker=ticker, quantity=3, average_price=110.25),
        ),
    )
    result = enrich_portfolio(book, (_spot("ETH", "100.12345678"),))
    valuation = result.spot_report_evidence(ticker)
    allocation = calculate_spot_allocation(result.portfolio, ticker)

    (row,) = render_spot_risk(allocation, valuation, "en", compact=True)
    assert allocation.current_exposure == Decimal("400.49382712")
    assert "105.22 USDT; reference mark: 100.12 USDT" in row
    assert "unrealized P&L: -20.38 USDT (-4.84%)" in row
    assert "breakeven distance from mark: +5.09%" in row


@pytest.mark.parametrize(
    "marked_value,pnl",
    [
        ("1250", "+0,00 USDT (+0,00%)"),
        ("1250.001", "+0,001 USDT (+0,00008%)"),
    ],
)
def test_vietnamese_compact_risk_preserves_quantity_and_known_cost(
    marked_value: str, pnl: str
) -> None:
    raw = f'''{{"marks_complete":true,"currency":"USDT","cash":"0","held_cost":{{
        "ticker":"ETH-USD","quantity":"0.12345678","total_cost":"1250",
        "marked_value":"{marked_value}","usd_parity":false}}}}'''
    valuation = SpotValuationEvidence.model_validate_json(raw)
    allocation = SpotAllocation(
        ticker="ETH-USD",
        held_quantity=Decimal("0.12345678"),
        current_exposure=Decimal(marked_value),
        current_weight=Decimal("0.7654321"),
    )

    _, position, shock, cost = render_spot_risk(allocation, valuation, "vi", compact=True)

    assert "0,12345678; Tiền mặt: 0,00 USDT" in position
    assert "1.250,00 USDT; tỷ trọng danh mục 76,54%" in position
    assert "125,00 USDT; danh mục giảm 7,65%" in shock
    assert pnl in cost


@pytest.mark.parametrize(
    "currency,lots,asset",
    [
        pytest.param("USDT", (("ETH-USD", 100.12345678),), "ETH", id="equal-manual-mark"),
        pytest.param("USDT", (("ETH-USD", None),), "BTC", id="wrong-asset"),
        pytest.param("USDT", (("ETHUSD", None),), "ETH", id="literal-usd"),
        pytest.param("USDT", (("ETH-USD", None), ("ETHUSDT", None)), "ETH", id="mixed-quotes"),
        pytest.param(
            "USDT", (("ETH-USD", None), ("ETH-USD", 100.12345678)), "ETH", id="mixed-sources"
        ),
        pytest.param("USD", (("ETHUSDT", None),), "ETH", id="usd-guard"),
        pytest.param("USDC", (("ETH-USD", 100.12345678),), "ETH", id="usdc-guard"),
    ],
)
def test_cross_quote_cost_requires_canonical_usdt_with_only_runtime_marks(
    currency: str, lots: tuple[tuple[str, float | None], ...], asset: Asset
) -> None:
    book = PortfolioContext(
        currency=currency,
        positions=tuple(
            Position(ticker=ticker, quantity=2, mark_price=mark, average_price=90)
            for ticker, mark in lots
        ),
    )
    result = enrich_portfolio(book, (_spot(asset, "100.12345678"),))

    assert result.spot_report_evidence("ETH-USD").held_cost is None


@pytest.mark.parametrize(
    "currency,lot",
    [
        pytest.param("USDT", Position(ticker="ETHUSDT", quantity=2, mark_price=100), id="missing"),
        pytest.param(
            "USDT",
            Position(ticker="ETHUSDT", quantity=2, mark_price=100, average_price=0),
            id="zero-basis",
        ),
        pytest.param(
            "USDT",
            Position(ticker="ETHUSDC", quantity=2, mark_price=100, average_price=90),
            id="cross-currency",
        ),
        pytest.param(
            None,
            Position(ticker="ETHUSDT", quantity=2, mark_price=100, average_price=90),
            id="unknown-currency",
        ),
        pytest.param(
            "USDT",
            Position(ticker="ETHUSDT", quantity=-1, mark_price=100, average_price=90),
            id="net-long-with-short-lot",
        ),
    ],
)
def test_compact_cost_omits_incomplete_or_inconsistent_lots(
    currency: str | None, lot: Position
) -> None:
    book = PortfolioContext(
        currency=currency,
        portfolio_value=1000,
        positions=(Position(ticker="ETH-USDT", quantity=3, mark_price=100, average_price=110), lot),
    )
    result = enrich_portfolio(book, ())
    allocation = calculate_spot_allocation(result.portfolio, "ETH-USD")
    raw = result.spot_report_evidence("ETH-USD").model_dump_json(exclude_unset=True)

    rows = render_spot_risk(allocation, spot_valuation(raw), "en", compact=True)

    assert len(rows) == 3
    assert any("Asset decline 10%" in row for row in rows)
    assert not any("breakeven" in row for row in rows)


def test_compact_cost_does_not_need_portfolio_equity() -> None:
    ticker = "ETH-USD"
    result = enrich_portfolio(
        PortfolioContext(
            currency="USD",
            positions=(Position(ticker=ticker, quantity=2, mark_price=100, average_price=120),),
        ),
        (),
    )
    allocation = calculate_spot_allocation(result.portfolio, ticker)

    (row,) = render_spot_risk(allocation, result.spot_report_evidence(ticker), "en", compact=True)

    assert "120.00 USD; reference mark: 100.00 USD" in row
    assert "unrealized P&L: -40.00 USD (-16.67%)" in row
    assert "breakeven distance from mark: +20.00%" in row
