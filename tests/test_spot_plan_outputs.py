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
