"""Portfolio Manager: synthesises the risk-analyst debate into the final decision.

Uses LangChain's ``with_structured_output`` so the LLM produces a typed
``PortfolioDecision`` directly, in a single call. Its rating is the run's
``final_rating``, and the decision is rendered to markdown as
``final_trade_decision`` for the memory log, CLI display and saved reports.
When a provider does not expose structured output, the agent falls back to
free-text generation and the rating is read from that text.
"""

from __future__ import annotations

from tradingagents.agents.context import (
    get_instrument_context_from_state,
    get_language_instruction,
    get_portfolio_context_from_state,
)
from tradingagents.agents.rating import parse_rating
from tradingagents.agents.schemas import PortfolioDecision, PortfolioRating, render_pm_decision
from tradingagents.agents.structured import NO_EXTERNAL_TOOLS, bind_structured, invoke_structured
from tradingagents.relative_run import (
    RelativeBias,
    RelativeBiasProvenance,
    RelativePortfolioDecision,
    extract_relative_bias,
    is_relative_run,
    relative_prompt,
)
from tradingagents.spot_decision import SpotAllocation, derive_spot_action
from tradingagents.spot_plan import benchmark_context, render_spot_plan


def create_portfolio_manager(llm):
    structured_llm = bind_structured(llm, PortfolioDecision, "Portfolio Manager")
    relative_llm = None

    def portfolio_manager_node(state) -> dict:
        nonlocal relative_llm
        relative = is_relative_run(state)
        if relative and relative_llm is None:
            relative_llm = bind_structured(llm, RelativePortfolioDecision, "Portfolio Manager")
        instrument_context = get_instrument_context_from_state(state)
        portfolio_context = get_portfolio_context_from_state(state)

        history = state["risk_debate_state"]["history"]
        risk_debate_state = state["risk_debate_state"]
        research_plan = state["investment_plan"]
        trader_plan = state["trader_investment_plan"]

        past_context = state.get("past_context", "")
        lessons_line = (
            benchmark_context(state["company_of_interest"])
            if state.get("asset_type") == "crypto"
            else (
                f"- Lessons from prior decisions and outcomes:\n{past_context}\n"
                if past_context
                else ""
            )
        )

        prompt = f"""As the Portfolio Manager, synthesize the risk analysts' debate and deliver the final trading decision.

{instrument_context}

{portfolio_context}
{relative_prompt(state)}

---

**Rating Scale** (use exactly one):
- **Buy**: Strong conviction to enter or add to position
- **Overweight**: Favorable outlook, gradually increase exposure
- **Hold**: Maintain current position, no action needed
- **Underweight**: Reduce exposure, take partial profits
- **Sell**: Exit position or avoid entry

**Context:**
- Research Manager's investment plan: **{research_plan}**
- Trader's transaction proposal: **{trader_plan}**
{lessons_line}
**Risk Analysts Debate History:**
{history}

---

Ground every conclusion in specific evidence from the analysts. The risk debate always contains conflicting stances; deciding which is stronger is the job, so conflict alone is not a reason to Hold. Commit to the stronger case, sized by how decisively it wins. Choose Hold only when the evidence is still balanced after that weighing, or too thin to support a call; do not force a direction to appear decisive. Weigh the analysts on their merits, independent of speaking order.
Market bias is independent of holdings: a flat BTC book may still be Sell or Underweight.
Only deterministic allocation policy authorizes quantities. Unknown policy means unknown
sizing, including future scenarios. A spot reduction has no new entry stop-loss.

## Output

Write these sections, in this order, starting with the rating on its own line:

- **Rating**: exactly one of Buy / Overweight / Hold / Underweight / Sell
- **Executive Summary**: the call and how to act on it
- **Investment Thesis**: the evidence that decided it, and what would change it

{NO_EXTERNAL_TOOLS}{get_language_instruction()}"""

        # The typed rating is the decision; the rendered text only carries it.
        # Read back from text, a rating the thesis quotes could replace it.
        decision = invoke_structured(
            relative_llm if relative else structured_llm, prompt, "Portfolio Manager"
        )
        relative_bias = "REVIEW"
        relative_provenance = RelativeBiasProvenance.MISSING_OR_SCHEMA_FAILURE
        if decision is not None:
            final_trade_decision = render_pm_decision(decision)
            final_rating = decision.rating.value
            if relative and isinstance(decision, RelativePortfolioDecision):
                relative_bias = decision.relative_bias_7d.value
                relative_provenance = (
                    RelativeBiasProvenance.STRUCTURED_REVIEW
                    if decision.relative_bias_7d == RelativeBias.REVIEW
                    else RelativeBiasProvenance.STRUCTURED
                )
        else:
            final_trade_decision = llm.invoke(prompt).content
            final_rating = parse_rating(final_trade_decision)
            if relative:
                parsed_bias = extract_relative_bias(final_trade_decision)
                if parsed_bias is not None:
                    relative_bias = parsed_bias.value
                    relative_provenance = RelativeBiasProvenance.FALLBACK_PARSED

        final_trade_decision = render_spot_plan(state, final_trade_decision, "Portfolio Manager")
        if relative:
            final_trade_decision += f"\n\n**Relative 7-Day Bias**: {relative_bias}"
            final_trade_decision += f"\n**Relative Bias Provenance**: {relative_provenance.value}"

        new_risk_debate_state = {
            "history": risk_debate_state["history"],
            "aggressive_history": risk_debate_state["aggressive_history"],
            "conservative_history": risk_debate_state["conservative_history"],
            "neutral_history": risk_debate_state["neutral_history"],
            "latest_speaker": "Judge",
            "current_aggressive_response": risk_debate_state["current_aggressive_response"],
            "current_conservative_response": risk_debate_state["current_conservative_response"],
            "current_neutral_response": risk_debate_state["current_neutral_response"],
            "count": risk_debate_state["count"],
        }

        allocation_data = state.get("spot_allocation_data", "")
        spot_action_data = ""
        if allocation_data:
            allocation = SpotAllocation.model_validate_json(allocation_data)
            bias = "REVIEW" if final_rating == "REVIEW" else PortfolioRating(final_rating)
            spot_action_data = derive_spot_action(allocation, bias).model_dump_json()
        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": final_trade_decision,
            "final_rating": final_rating,
            "spot_action_data": spot_action_data,
            **(
                {
                    "relative_bias_7d": relative_bias,
                    "relative_bias_provenance": relative_provenance,
                }
                if relative
                else {}
            ),
        }

    return portfolio_manager_node
