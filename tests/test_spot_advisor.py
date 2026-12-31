from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.schemas import PortfolioDecision, SpotAdvisor
from tradingagents.agents.state import AgentState
from tradingagents.graph.propagation import Propagator
from tradingagents.portfolio import AdvisoryProfile, PortfolioContext, Position
from tradingagents.portfolio_runtime import SpotValuationEvidence
from tradingagents.relative_run import RelativePortfolioDecision
from tradingagents.report_spot_advisor_fallback import (
    render_held_spot_fallback,
    spot_advisor_unavailable_line,
)
from tradingagents.spot_decision import (
    SpotAllocation,
    SpotDecision,
    calculate_spot_allocation,
    calculate_spot_decision,
)


def run_pm(book: PortfolioContext | None, response: PortfolioDecision | None) -> tuple[dict, str]:
    state = Propagator().create_initial_state("ETH-USD", "2024-01-02", "crypto")
    state.update(
        investment_plan="research",
        trader_investment_plan="trader",
        portfolio_context=book.render("ETH-USD") if book else "",
        spot_allocation_data=calculate_spot_allocation(book, "ETH-USD").model_dump_json(),
    )
    llm = Mock()
    structured = llm.with_structured_output.return_value
    structured.invoke.return_value = response
    llm.invoke.return_value = SimpleNamespace(content="**Rating**: Hold\nspot_advisor: fake")
    result = create_portfolio_manager(llm)(state)
    structured.invoke.assert_called_once()
    assert llm.invoke.call_count == int(response is None)
    return result, structured.invoke.call_args.args[0]


@pytest.mark.parametrize("held", [3.125, 0])
def test_advice_tracks_validated_holding_without_sizing(held: float) -> None:
    book = PortfolioContext(
        positions=(Position(ticker="ETHUSDT", quantity=held),),
        advisory_profile=AdvisoryProfile(
            horizon="seasonal", risk="cautious", dca="on confirmation"
        ),
    )
    decision = PortfolioDecision.model_validate(
        {
            "rating": "Sell",
            "executive_summary": "Weak",
            "investment_thesis": "Outflows",
            "spot_advisor": {
                "rationale": "Outflows",
                "next_steps": "Sell 2 ETH",
                "reduction_condition": "Breakdown",
                "hold_cash_condition": "Weak demand",
            },
        }
    )

    result, prompt = run_pm(book, decision)

    assert "spot_advisor_data" in AgentState.__annotations__
    advice = SpotAdvisor.model_validate_json(result["spot_advisor_data"])
    assert advice.model_dump(exclude_none=True) == {
        "rationale": "Outflows",
        **(
            {"reduction_condition": "Breakdown"} if held else {"hold_cash_condition": "Weak demand"}
        ),
    }
    assert f"holding: {held}" in prompt and '"risk":"cautious"' in prompt
    assert (
        result["spot_action_data"]
        == calculate_spot_decision(book, "ETH-USD", decision.rating).model_dump_json()
    )


@pytest.mark.parametrize("advice", [None, {"quantity": 10}, {"rationale": []}])
def test_legacy_or_invalid_advice_keeps_rating(advice: dict | None) -> None:
    decision = PortfolioDecision.model_validate(
        {
            "rating": "Buy",
            "executive_summary": "Strong",
            "investment_thesis": "Demand",
            **({"spot_advisor": advice} if advice else {}),
        }
    )
    result, prompt = run_pm(PortfolioContext(), decision)
    assert result["final_rating"] == "Buy" and result["spot_advisor_data"] == ""
    assert result["spot_advisor_diagnostic"] == "no_usable_advice"
    assert "advisory_profile" not in prompt and "cash_floor" not in prompt


@pytest.mark.parametrize("fallback", [True, False])
def test_no_personalization_for_unknown_book_or_plain_text(fallback: bool) -> None:
    decision = PortfolioDecision.model_validate(
        {
            "rating": "Hold",
            "executive_summary": "Wait",
            "investment_thesis": "Mixed",
            "spot_advisor": {"next_steps": "Hold cash"},
        }
    )
    result, _ = run_pm(PortfolioContext() if fallback else None, None if fallback else decision)
    assert result["spot_advisor_data"] == "" and result["final_rating"] == "Hold"


def test_profile_changes_resume_key_not_policy() -> None:
    book = PortfolioContext(cash=100)
    personalized = PortfolioContext.model_validate(
        {
            "cash": 100,
            "advisory_profile": {"cash_floor": 90, "asset_cap": 0.1, "futures_style": "observe"},
        }
    )
    assert book.fingerprint() != personalized.fingerprint()
    assert calculate_spot_allocation(book, "ETH") == calculate_spot_allocation(personalized, "ETH")
    with pytest.raises(ValidationError):
        AdvisoryProfile(asset_cap=1.1)


@pytest.mark.parametrize("ticker", ["ETH-USD", "BTC-USD"])
def test_dec30_spot_outcomes_preserve_decision(ticker: str) -> None:
    # Recreate reported provenance, not the unrecorded provider failure.
    relative = ticker == "ETH-USD"
    allocation = SpotAllocation(ticker=ticker, held_quantity=Decimal(2))
    state = Propagator().create_initial_state(ticker, "2026-12-30", "crypto")
    state.update(
        investment_plan="research",
        trader_investment_plan="trader",
        spot_allocation_data=allocation.model_dump_json(),
    )
    llm = Mock()
    bound = llm.with_structured_output.return_value
    bound.invoke.return_value = (
        None
        if relative
        else PortfolioDecision.model_validate(
            {
                "rating": "Hold",
                "executive_summary": "Wait",
                "investment_thesis": "Mixed",
                "spot_advisor": {"rationale": "Demand remains mixed."},
            }
        )
    )
    llm.invoke.return_value = SimpleNamespace(
        content="**Rating**: Hold\n**Relative 7-Day Bias**: NEUTRAL\nspot_advisor: fake"
    )

    result = create_portfolio_manager(llm)(state)

    action = SpotDecision.model_validate_json(result["spot_action_data"])
    assert (result["final_rating"], action.action, action.quantity) == ("Hold", "NO TRADE", 0)
    assert action.allocation == allocation
    bound.invoke.assert_called_once()
    if relative:
        assert llm.with_structured_output.call_args.args[0] is RelativePortfolioDecision
        llm.invoke.assert_called_once()
        assert result["relative_bias_7d"] == "NEUTRAL"
        assert result["relative_bias_provenance"] == "fallback_parsed"
        assert result["spot_advisor_data"] == ""
        assert result["spot_advisor_diagnostic"] == "structured_empty"
    else:
        llm.invoke.assert_not_called()
        assert "relative_bias_provenance" not in result
        assert SpotAdvisor.model_validate_json(result["spot_advisor_data"]).rationale
        assert result["spot_advisor_diagnostic"] == "success"


def test_invalid_eth_advice_does_not_erase_structured_rating_or_bias() -> None:
    decision = RelativePortfolioDecision.model_validate(
        {
            "rating": "Underweight",
            "executive_summary": "Reduce exposure if policy allows.",
            "investment_thesis": "Weak absolute demand.",
            "relative_bias_7d": "ETH_OUTPERFORM",
            "spot_advisor": {"quantity": 42},
        }
    )

    result, _ = run_pm(PortfolioContext(), decision)

    assert result["final_rating"] == "Underweight"
    assert result["relative_bias_7d"] == "ETH_OUTPERFORM"
    assert result["relative_bias_provenance"] == "structured"
    assert result["spot_advisor_data"] == ""
    assert result["spot_advisor_diagnostic"] == "no_usable_advice"


@pytest.mark.parametrize("binding_failed", [True, False])
def test_pm_diagnostic_does_not_expose_provider_error(
    binding_failed: bool, caplog: pytest.LogCaptureFixture
) -> None:
    state = Propagator().create_initial_state("ETH-USD", "2026-12-30", "crypto")
    state.update(
        investment_plan="research",
        trader_investment_plan="trader",
        spot_allocation_data=SpotAllocation(
            ticker="ETH-USD", held_quantity=Decimal(2)
        ).model_dump_json(),
    )
    llm = Mock()
    if binding_failed:
        llm.with_structured_output.side_effect = NotImplementedError("private-token")
    else:
        llm.with_structured_output.return_value.invoke.side_effect = RuntimeError("private-token")
    llm.invoke.return_value = SimpleNamespace(content="**Rating**: Hold")

    result = create_portfolio_manager(llm)(state)

    assert result["spot_advisor_diagnostic"] == (
        "structured_unavailable" if binding_failed else "structured_failed"
    )
    assert "private-token" not in caplog.text
    assert spot_advisor_unavailable_line("private-token", "en") == spot_advisor_unavailable_line(
        None, "en"
    )


@pytest.mark.parametrize("held", [None, Decimal(0), Decimal(-1)])
def test_non_ai_fallback_requires_confirmed_long_holding(held: Decimal | None) -> None:
    allocation = SpotAllocation(ticker="ETH-USD", held_quantity=held)
    assert render_held_spot_fallback(allocation, None, "en") == []


def test_held_fallback_distinguishes_known_risk_from_missing_valuation() -> None:
    allocation = SpotAllocation(
        ticker="ETH-USD",
        held_quantity=Decimal(2),
        current_exposure=Decimal(3000),
        current_weight=Decimal("0.56"),
    )
    valuation = SpotValuationEvidence(marks_complete=True, currency="USDT")

    valued = "\n".join(render_held_spot_fallback(allocation, valuation, "en"))
    unvalued = "\n".join(render_held_spot_fallback(allocation, None, "en"))

    assert "non-AI" in valued and "non-AI" in unvalued
    assert "hypothetical downside" in valued and "hypothetical downside" not in unvalued
    assert "Verify current exposure" in unvalued
