from decimal import Decimal

import pytest
from langchain_core.messages import AIMessage

from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.managers.research_manager import create_research_manager
from tradingagents.agents.schemas import PortfolioDecision, ResearchPlan, TraderProposal
from tradingagents.agents.trader.trader import create_trader
from tradingagents.graph.propagation import Propagator
from tradingagents.reporting import write_report_tree
from tradingagents.spot_decision import SpotAllocation, SpotDecision


class PlanLLM:
    def __init__(self, structured: bool) -> None:
        self.structured = structured

    def with_structured_output(self, schema, **kwargs):
        if not self.structured:
            raise NotImplementedError
        payloads = {
            PortfolioDecision: {
                "rating": "Sell",
                "executive_summary": "Sell 1.234 units",
                "investment_thesis": "Two historical wins. Later buy 17%",
            },
            ResearchPlan: {
                "recommendation": "Sell",
                "rationale": "Bearish",
                "strategic_actions": "Later buy 17%",
            },
            TraderProposal: {
                "action": "Sell",
                "reasoning": "Later buy 17%",
                "entry_price": 123,
                "stop_loss": 456,
                "position_sizing": "1.234 units",
            },
        }
        decision = schema(**payloads[schema])

        class Bound:
            def invoke(self, *args, **kwargs):
                return decision

        return Bound()

    def invoke(self, *args, **kwargs):
        return AIMessage(
            "**Rating**: Sell\n**Recommendation**: Sell\n**Action**: Sell\n"
            "Sell 1.234 units. Later buy 17%. Two historical wins. Stop Loss: 456"
        )


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("held, policy, quantity", [(0, False, 0), (2, False, 0), (2, True, 2)])
def test_real_plans_and_saved_reports_use_only_authorized_sizes(
    tmp_path, structured: bool, held: int, policy: bool, quantity: int
) -> None:
    state = Propagator().create_initial_state("BTCUSD", "2026-01-02", "crypto")
    state["spot_allocation_data"] = SpotAllocation(
        ticker="BTC-USD", held_quantity=Decimal(held), exit_on_sell=policy
    ).model_dump_json()
    llm = PlanLLM(structured)

    state.update(create_research_manager(llm)(state))
    state.update(create_trader(llm)(state))
    state.update(create_portfolio_manager(llm)(state))
    path = write_report_tree(state, "BTCUSD", tmp_path, {"crypto_holding_period_days": 11})

    action = SpotDecision.model_validate_json(state["spot_action_data"])
    assert action.quantity == Decimal(quantity)
    assert action.action == ("SELL" if quantity else "NO TRADE")
    assert state["final_rating"] == "Sell"
    for text in (
        state["investment_plan"],
        state["trader_investment_plan"],
        state["final_trade_decision"],
        path.read_text(encoding="utf-8"),
        path.with_suffix(".html").read_text(encoding="utf-8"),
    ):
        assert "1.234" not in text
        assert "17%" not in text
        assert "Two historical wins" not in text
        assert "Stop Loss: 456" not in text
    assert "11 calendar days" in path.read_text(encoding="utf-8")


def test_report_replaces_legacy_execution_prose_but_preserves_certified_reduction(tmp_path) -> None:
    state = Propagator().create_initial_state("ETHUSD", "2026-01-02", "crypto")
    state["spot_allocation_data"] = SpotAllocation(
        ticker="ETH-USD",
        held_quantity=Decimal(4),
        current_exposure=Decimal(800),
        target_gap=Decimal(-200),
    ).model_dump_json()
    state.update(investment_plan="research", trader_investment_plan="trader")
    state.update(create_portfolio_manager(PlanLLM(False))(state))
    state["final_rating"] = "Underweight"
    from tradingagents.agents.schemas import PortfolioRating
    from tradingagents.spot_decision import derive_spot_action

    allocation = SpotAllocation.model_validate_json(state["spot_allocation_data"])
    state["spot_action_data"] = derive_spot_action(
        allocation, PortfolioRating.UNDERWEIGHT
    ).model_dump_json()
    state["final_trade_decision"] = "**Rating**: Underweight\nLater buy 17%"

    path = write_report_tree(state, "ETHUSD", tmp_path, {"crypto_holding_period_days": 13})

    text = path.read_text(encoding="utf-8")
    assert "quantity 1" in text
    assert "17%" not in text
    assert "ETH vs BTC, over 13 calendar days" in text


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize("relative", ["ETH_OUTPERFORM", "BTC_OUTPERFORM", "NEUTRAL", "REVIEW"])
def test_eth_relative_judgment_never_changes_absolute_spot_action(tmp_path, structured, relative):
    from tradingagents.relative_run import RelativePortfolioDecision

    class RelativeLLM(PlanLLM):
        def with_structured_output(self, schema, **kwargs):
            if schema is not RelativePortfolioDecision:
                return super().with_structured_output(schema, **kwargs)
            if not self.structured:
                raise NotImplementedError
            result = schema(
                rating="Sell",
                executive_summary="Bearish USD",
                investment_thesis="Independent BTC comparison",
                relative_bias_7d=relative,
            )

            class Bound:
                def invoke(self, *args, **kwargs):
                    return result

            return Bound()

        def invoke(self, *args, **kwargs):
            return AIMessage(f"**Rating**: Sell\n**Relative 7-Day Bias**: {relative}")

    state = Propagator().create_initial_state("ETHUSD", "2024-02-29", "crypto")
    state["investment_plan"] = state["trader_investment_plan"] = "analysis"
    state["spot_allocation_data"] = SpotAllocation(
        ticker="ETH-USD", held_quantity=Decimal(2), exit_on_sell=True
    ).model_dump_json()

    result = create_portfolio_manager(RelativeLLM(structured))(state)

    assert result["relative_bias_7d"] == relative
    expected_provenance = (
        ("structured_review" if relative == "REVIEW" else "structured")
        if structured
        else "fallback_parsed"
    )
    assert result["relative_bias_provenance"] == expected_provenance
    assert result["final_rating"] == "Sell"
    action = SpotDecision.model_validate_json(result["spot_action_data"])
    assert action.action == "SELL" and action.quantity == 2
    state.update(result)
    report = write_report_tree(state, "ETHUSD", tmp_path, html=False)
    assert f"Relative Bias Provenance: {expected_provenance}" in report.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "text,expected",
    [
        ("ETH_OUTPERFORM in thesis", "REVIEW"),
        ("**Relative 7-Day Bias**: NEUTRAL", "NEUTRAL"),
        ("relative_bias_7d: BTC_OUTPERFORM", "BTC_OUTPERFORM"),
        ("Relative 7-Day Bias: ETH_OUTPERFORM\nRelative 7-Day Bias: BTC_OUTPERFORM", "REVIEW"),
    ],
)
def test_relative_fallback_requires_unambiguous_explicit_label(text, expected):
    from tradingagents.relative_run import parse_relative_bias

    assert parse_relative_bias(text) == expected


def test_missing_structured_relative_bias_fails_schema():
    from pydantic import ValidationError

    from tradingagents.relative_run import RelativePortfolioDecision

    with pytest.raises(ValidationError) as error:
        RelativePortfolioDecision(
            rating="Buy", executive_summary="Absolute upside", investment_thesis="USD evidence"
        )
    assert [(e["loc"], e["type"]) for e in error.value.errors()] == [
        (("relative_bias_7d",), "missing")
    ]


@pytest.mark.parametrize("schema_failure", [False, True])
@pytest.mark.parametrize(
    "text,bias,provenance",
    [
        ("No relative call", "REVIEW", "missing_or_schema_failure"),
        (
            "Relative 7-Day Bias: ETH_OUTPERFORM\nRelative 7-Day Bias: BTC_OUTPERFORM",
            "REVIEW",
            "missing_or_schema_failure",
        ),
        ("Relative 7-Day Bias: REVIEW", "REVIEW", "fallback_parsed"),
        ("Relative 7-Day Bias: BTC_OUTPERFORM", "BTC_OUTPERFORM", "fallback_parsed"),
    ],
)
def test_relative_fallback_records_parse_or_failure_without_changing_spot(
    schema_failure, text, bias, provenance
):
    from tradingagents.relative_run import RelativePortfolioDecision

    class InvalidBound:
        def invoke(self, prompt):
            return RelativePortfolioDecision(
                rating="Buy", executive_summary="USD upside", investment_thesis="Evidence"
            )

    class FallbackLLM:
        def with_structured_output(self, schema):
            if not schema_failure:
                raise NotImplementedError
            return InvalidBound()

        def invoke(self, prompt):
            return AIMessage(f"**Rating**: Sell\n{text}")

    llm = FallbackLLM()
    state = Propagator().create_initial_state("ETHUSD", "2024-02-29", "crypto")
    state["investment_plan"] = state["trader_investment_plan"] = "analysis"
    state["spot_allocation_data"] = SpotAllocation(
        ticker="ETH-USD", held_quantity=Decimal(2), exit_on_sell=True
    ).model_dump_json()

    result = create_portfolio_manager(llm)(state)

    assert result["relative_bias_7d"] == bias
    assert result["relative_bias_provenance"] == provenance
    assert result["final_rating"] == "Sell"
    action = SpotDecision.model_validate_json(result["spot_action_data"])
    assert action.action == "SELL" and action.quantity == 2


@pytest.mark.parametrize("ticker,asset_type", [("BTCUSD", "crypto"), ("AAPL", "stock")])
@pytest.mark.parametrize("structured", [False, True])
def test_non_eth_portfolio_decisions_do_not_gain_relative_fields(ticker, asset_type, structured):
    state = Propagator().create_initial_state(ticker, "2024-02-29", asset_type)
    state["investment_plan"] = state["trader_investment_plan"] = "analysis"

    result = create_portfolio_manager(PlanLLM(structured))(state)

    assert result["final_rating"] == "Sell"
    assert "relative_bias_7d" not in result
    assert "relative_bias_provenance" not in result
