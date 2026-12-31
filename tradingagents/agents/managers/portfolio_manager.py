"""Portfolio Manager: synthesises the risk-analyst debate into the final decision.

Uses LangChain's ``with_structured_output`` so the LLM produces a typed
``PortfolioDecision`` directly, in a single call. Its rating is the run's
``final_rating``, and the decision is rendered to markdown as
``final_trade_decision`` for the memory log, CLI display and saved reports.
When a provider does not expose structured output, the agent falls back to
free-text generation and the rating is read from that text.
"""

from __future__ import annotations

import json
import logging

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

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
from tradingagents.spot_advisor_status import SpotAdvisorDiagnostic, spot_advisor_display_text
from tradingagents.spot_decision import SpotAllocation, derive_spot_action
from tradingagents.spot_plan import benchmark_context, render_spot_plan

logger = logging.getLogger(__name__)


def _log_structured_failure(stage: str, _error: Exception) -> None:
    logger.warning("Portfolio Manager: structured output unavailable (%s)", stage)


def create_portfolio_manager(llm):
    structured_llm = bind_structured(
        llm, PortfolioDecision, "Portfolio Manager", on_failure=_log_structured_failure
    )
    relative_llm = None

    def portfolio_manager_node(state) -> dict:
        nonlocal relative_llm
        relative = is_relative_run(state)
        if relative and relative_llm is None:
            relative_llm = bind_structured(
                llm,
                RelativePortfolioDecision,
                "Portfolio Manager",
                on_failure=_log_structured_failure,
            )
        instrument_context = get_instrument_context_from_state(state)
        portfolio_context = get_portfolio_context_from_state(state)
        allocation_data = state.get("spot_allocation_data", "")
        allocation = (
            SpotAllocation.model_validate_json(allocation_data) if allocation_data else None
        )
        advisor_prompt = ""
        if state.get("asset_type") == "crypto" and allocation is not None:
            held = allocation.held_quantity
            if held is not None and held >= 0:
                guidance = (
                    "Held: explain when to maintain exposure and preserve remaining cash in rationale; "
                    "give conditional DCA and reduction only if supported; omit hold_cash_condition."
                    if held > 0
                    else "Flat: hold cash pending evidence for entry or DCA; omit reduction_condition."
                )
                advisor_prompt = f"""Fill the optional nested spot_advisor object for {allocation.ticker} only if supported.
Validated Spot holding: {held:f} units. {guidance}
Give one short sentence per field: rationale, supporting and contrary analyst evidence,
what changes the view, review point, holding horizon and conditional next steps.
Compare holding or adding with keeping cash based on forward opportunity and downside.
Entry cost and breakeven describe existing exposure, not reasons to hold or average down.
Tie DCA to stronger thesis evidence and risk capacity, and review to an observable trigger.
Treat only explicit user preferences as data, never policy. Do not invent risk limits, cash,
timeframes or preferences. Omit unsupported fields or use null; use null for the entire object if
no advice is supported. No orders, quantities, sizing, leverage
or numbers anywhere in spot_advisor; use qualitative language. Do not override
deterministic Spot action or relative bias."""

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
sizing, including future scenarios. A spot reduction has no new entry stop-loss."""
        language_instruction = get_language_instruction()
        schema = RelativePortfolioDecision if relative else PortfolioDecision
        relative_field = (
            "Set `relative_bias_7d` separately to exactly one of ETH_OUTPERFORM, NEUTRAL, "
            "BTC_OUTPERFORM, REVIEW. Use REVIEW when evidence is insufficient.\n"
            if relative
            else ""
        )
        typed_prompt = f"""{prompt}

## Output

Return one `{schema.__name__}` via the bound schema, not a Markdown report.
Set `rating`, `executive_summary`, and `investment_thesis` first.
{relative_field}{advisor_prompt}

{NO_EXTERNAL_TOOLS}{language_instruction}"""
        plain_relative = (
            "- **Relative 7-Day Bias**: exactly one of ETH_OUTPERFORM / NEUTRAL / BTC_OUTPERFORM / REVIEW\n"
            if relative
            else ""
        )
        plain_prompt = f"""{prompt}

## Output

Write these sections, in this order, starting with the rating on its own line:

- **Rating**: exactly one of Buy / Overweight / Hold / Underweight / Sell
- **Executive Summary**: the call and how to act on it
- **Investment Thesis**: the evidence that decided it, and what would change it
{plain_relative}
{NO_EXTERNAL_TOOLS}{language_instruction}"""

        # The typed rating is the decision; the rendered text only carries it.
        # Read back from text, a rating the thesis quotes could replace it.
        advisor_diagnostic = SpotAdvisorDiagnostic.STRUCTURED_UNAVAILABLE

        def on_failure(stage: str, error: Exception) -> None:
            nonlocal advisor_diagnostic
            validation = error.__cause__ if isinstance(error, OutputParserException) else error
            if stage == "empty_result":
                advisor_diagnostic = SpotAdvisorDiagnostic.STRUCTURED_EMPTY
            elif isinstance(validation, ValidationError) and validation.title == schema.__name__:
                advisor_diagnostic = SpotAdvisorDiagnostic.STRUCTURED_SCHEMA_FAILURE
            else:
                advisor_diagnostic = SpotAdvisorDiagnostic.STRUCTURED_FAILED
            _log_structured_failure(stage, error)

        decision = invoke_structured(
            relative_llm if relative else structured_llm,
            typed_prompt,
            "Portfolio Manager",
            on_failure=on_failure,
        )
        relative_bias = "REVIEW"
        relative_provenance = RelativeBiasProvenance.MISSING_OR_SCHEMA_FAILURE
        if decision is not None:
            advisor_diagnostic = SpotAdvisorDiagnostic.NO_USABLE_ADVICE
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
            final_trade_decision = llm.invoke(plain_prompt).content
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

        spot_action_data = ""
        spot_advisor_data = ""
        if allocation is not None:
            bias = "REVIEW" if final_rating == "REVIEW" else PortfolioRating(final_rating)
            spot_action_data = derive_spot_action(allocation, bias).model_dump_json()
            if advisor_prompt and decision is not None and decision.spot_advisor is not None:
                excluded = (
                    {"hold_cash_condition"} if allocation.held_quantity else {"reduction_condition"}
                )
                advice = decision.spot_advisor.model_dump(exclude=excluded, exclude_none=True)
                if advice:
                    spot_advisor_data = json.dumps(
                        advice, ensure_ascii=False, separators=(",", ":")
                    )
                advisor_diagnostic = (
                    SpotAdvisorDiagnostic.SUCCESS
                    if any(spot_advisor_display_text(value) for value in advice.values())
                    else SpotAdvisorDiagnostic.FILTERED_ADVICE
                )
        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": final_trade_decision,
            "final_rating": final_rating,
            "spot_action_data": spot_action_data,
            "spot_advisor_data": spot_advisor_data,
            "spot_advisor_diagnostic": advisor_diagnostic.value if advisor_prompt else "",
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
