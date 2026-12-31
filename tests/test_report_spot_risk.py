from datetime import UTC, datetime, tzinfo
from decimal import Decimal

import pytest

from tradingagents.agents.schemas import PortfolioRating
from tradingagents.dataflows.crypto_models import SourceFailure
from tradingagents.dataflows.crypto_relative_models import (
    RelativePriceContext,
    RelativePriceRequest,
)
from tradingagents.dataflows.crypto_spot_models import (
    IntradayPrice,
    SpotPriceContext,
    SpotPriceRequest,
)
from tradingagents.dataflows.crypto_watch_models import WatchRequest, WatchSeries, WatchSnapshot
from tradingagents.graph import trading_graph
from tradingagents.graph.propagation import Propagator
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.portfolio import PortfolioContext, Position
from tradingagents.portfolio_runtime import SpotValuationEvidence
from tradingagents.report_decision import decision_summary
from tradingagents.report_language import ReportLanguage
from tradingagents.spot_decision import (
    SpotAllocation,
    calculate_spot_allocation,
    derive_spot_action,
)

COMPLETE_VALUATION = SpotValuationEvidence(marks_complete=True, currency="USDT").model_dump_json()


@pytest.mark.parametrize(
    "second_mark,runtime_mark,zero_mark,available",
    [
        pytest.param(None, None, None, False, id="partial"),
        pytest.param(1500, None, None, True, id="all-marked"),
        pytest.param(None, 1500, None, True, id="runtime-filled"),
        pytest.param(None, 1600, None, False, id="runtime-conflict"),
        pytest.param(1500, None, 1600, False, id="zero-leg-sizing-conflict"),
    ],
)
def test_run_start_sensitivity_requires_marks_on_all_nonzero_legs(
    monkeypatch: pytest.MonkeyPatch,
    second_mark: int | None,
    runtime_mark: int | None,
    zero_mark: int | None,
    available: bool,
) -> None:
    now = datetime(2026, 8, 14, 12, tzinfo=UTC)
    failure = SourceFailure(kind="unavailable", detail="No test feed")
    calls: list[SpotPriceRequest] = []

    class Clock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:
            return now

    def spot(request: SpotPriceRequest) -> SpotPriceContext:
        calls.append(request)
        intraday = (
            IntradayPrice(
                asset="ETH",
                symbol="ETHUSDT",
                price=Decimal(runtime_mark),
                retrieved_at=now,
                server_time=None,
            )
            if runtime_mark is not None
            else None
        )
        return SpotPriceContext(
            asset=request.asset,
            intraday=intraday,
            daily_failure=failure,
            intraday_failure=failure if intraday is None else None,
        )

    def relative(_request: RelativePriceRequest) -> RelativePriceContext:
        return RelativePriceContext(daily_failure=failure, intraday_failure=failure)

    def watch(request: WatchRequest) -> WatchSnapshot:
        return WatchSnapshot(
            asset=request.asset,
            symbol="ETHUSDT",
            cutoff=now,
            observable_at=now,
            as_of=now,
            server_time=None,
            series=tuple(WatchSeries(interval=i) for i in ("1d", "4h", "1h")),
        )

    monkeypatch.setattr(trading_graph, "datetime", Clock)
    monkeypatch.setattr(trading_graph, "collect_spot_prices", spot)
    monkeypatch.setattr(trading_graph, "collect_relative_prices", relative)
    monkeypatch.setattr("tradingagents.graph.run_decisions.collect_watch", watch)
    graph = object.__new__(TradingAgentsGraph)
    graph.propagator = Propagator()
    monkeypatch.setattr(graph, "resolve_instrument_context", lambda *args: "")
    book = PortfolioContext(
        currency="USDT",
        portfolio_value=10000,
        positions=(
            Position(ticker="ETH-USDT", quantity=2, mark_price=1500, average_price=1200),
            Position(ticker="ETHUSDT", quantity=1, mark_price=second_mark, average_price=1800),
            Position(ticker="ETHUSD", quantity=0, mark_price=zero_mark),
        ),
    )

    state = graph.create_run_state("ETH-USD", now.date().isoformat(), "crypto", book)
    result = decision_summary(state)

    assert [request.asset for request in calls] == ["ETH"]
    if available:
        assert "4,500.00 USDT" in result
        assert "loss 450.00 USDT; portfolio decline 4.50%" in result
        assert "1,400.00 USDT; reference mark: 1,500.00 USDT" in result
        assert "unrealized P&L: +300.00 USDT (+7.14%)" in result
        assert "breakeven distance from mark: -6.67%" in result
    else:
        assert "Spot downside sensitivity: unavailable" in result
        assert "4,500.00" not in result and "450.00" not in result


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("currency", ["USD", "USDT", None])
def test_held_crypto_sensitivity_uses_run_start_allocation(
    language: ReportLanguage, currency: str | None
) -> None:
    book = PortfolioContext(
        cash=4400,
        currency=currency,
        positions=(Position(ticker="ETH-USD", quantity=4, mark_price=1400),),
    )
    allocation = calculate_spot_allocation(book, "ETH-USD")
    action = derive_spot_action(allocation, PortfolioRating.HOLD)
    state = {
        "asset_type": "crypto",
        "company_of_interest": "ETH-USD",
        "final_rating": "Hold",
        "spot_allocation_data": allocation.model_dump_json(),
        "spot_action_data": action.model_dump_json(),
        "spot_valuation_evidence": SpotValuationEvidence(
            marks_complete=True, currency=currency
        ).model_dump_json(),
        "portfolio_context": "- Cash available: 4,400.00 EUR",
    }
    before = state.copy()

    result = decision_summary(state, language)

    unit = currency or (
        "recorded exposure units" if language == "en" else "đơn vị giá trị vị thế đã ghi nhận"
    )
    rows = [line for line in result.splitlines() if line.startswith("  - ") and ": " in line]
    exposure, weight, expected = (
        (
            "5.600,00",
            "56,00%",
            [
                ("5%", "280,00", "2,80%"),
                ("10%", "560,00", "5,60%"),
                ("20%", "1.120,00", "11,20%"),
            ],
        )
        if language == "vi"
        else (
            "5,600.00",
            "56.00%",
            [
                ("5%", "280.00", "2.80%"),
                ("10%", "560.00", "5.60%"),
                ("20%", "1,120.00", "11.20%"),
            ],
        )
    )
    assert f"{exposure} {unit}" in rows[-4] and weight in rows[-4]
    for row, (shock, loss, decline) in zip(rows[-3:], expected, strict=True):
        assert shock in row and f"{loss} {unit}" in row and decline in row
    assert "Spot Action: NO TRADE;" in result
    assert state == before
    if currency is None:
        assert "USDT" not in result and " USD" not in result


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize(
    "held,exposure,weight,available,evidence",
    [
        ("0", "0", "0", True, COMPLETE_VALUATION),
        ("0", None, None, False, COMPLETE_VALUATION),
        ("4", None, "0.56", False, COMPLETE_VALUATION),
        ("4", "5600", None, False, COMPLETE_VALUATION),
        (None, "5600", "0.56", False, COMPLETE_VALUATION),
        ("0", "5600", "0.56", False, COMPLETE_VALUATION),
        ("4", "0", "0", False, COMPLETE_VALUATION),
        ("-4", "-5600", "-0.56", False, COMPLETE_VALUATION),
        pytest.param("4", "5600", "0.56", False, None, id="legacy-no-evidence"),
        pytest.param(
            "4",
            "5600",
            "0.56",
            False,
            '{"marks_complete":"true","currency":"USDT"}',
            id="invalid-evidence",
        ),
    ],
)
def test_sensitivity_requires_consistent_typed_valuation(
    language: ReportLanguage,
    held: str | None,
    exposure: str | None,
    weight: str | None,
    available: bool,
    evidence: str | None,
) -> None:
    allocation = SpotAllocation(
        ticker="ETH-USD",
        held_quantity=Decimal(held) if held is not None else None,
        current_exposure=Decimal(exposure) if exposure is not None else None,
        current_weight=Decimal(weight) if weight is not None else None,
    )
    state = {
        "asset_type": "crypto",
        "company_of_interest": "ETH-USD",
        "final_rating": "Hold",
        "spot_allocation_data": allocation.model_dump_json(),
        "spot_action_data": derive_spot_action(allocation, PortfolioRating.HOLD).model_dump_json(),
        "portfolio_context": "- Cash available: 4,400.00 USDT\n- Current exposure: 5600\n"
        "- Current weight (fraction): 0.56",
    }
    if evidence is not None:
        state["spot_valuation_evidence"] = evidence

    result = decision_summary(state, language)

    risk_rows = [line for line in result.splitlines() if line.startswith("  - ")]
    if available:
        assert len(risk_rows) == 4
        zero = "0,00" if language == "vi" else "0.00"
        assert all(f"{zero} USDT" in row and f"{zero}%" in row for row in risk_rows)
    else:
        title = "Spot downside sensitivity" if language == "en" else "Độ nhạy giảm giá Spot"
        summary = next(line for line in result.splitlines() if title in line)
        assert "unavailable" in summary
        assert not risk_rows
    assert "Spot Action: NO TRADE;" in result


def test_non_crypto_summary_has_no_spot_sensitivity() -> None:
    allocation = SpotAllocation(
        ticker="AAPL",
        held_quantity=Decimal(4),
        current_exposure=Decimal(5600),
        current_weight=Decimal("0.56"),
    )
    state = {
        "asset_type": "stock",
        "company_of_interest": "AAPL",
        "final_rating": "Hold",
        "spot_allocation_data": allocation.model_dump_json(),
        "spot_action_data": derive_spot_action(allocation, PortfolioRating.HOLD).model_dump_json(),
    }

    result = decision_summary(state)

    assert "Spot Action: NO TRADE; quantity 0" in result
    assert "Spot downside sensitivity" not in result
