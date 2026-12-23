"""Authoritative spot plans use allocation evidence, never generated amounts."""

import re
from collections.abc import Mapping

from tradingagents.agents.rating import parse_rating
from tradingagents.agents.schemas import PortfolioRating
from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.symbols import crypto_base, normalize_symbol
from tradingagents.report_spot_reduction import underweight_explanation
from tradingagents.spot_decision import SpotAllocation, derive_spot_action, render_spot_decision


def benchmark_context(ticker: str, settings: Mapping | None = None) -> str:
    """Describe journal measurement separately from the model's outlook."""
    asset = crypto_base(ticker)
    if asset not in {"BTC", "ETH", "SOL"}:
        return ""
    config = get_config() if settings is None else settings
    horizon = config.get("crypto_holding_period_days", 7)
    benchmark = "cash (zero return)" if asset == "BTC" else "BTC"
    return (
        f"Journal evaluation: {asset} vs {benchmark}, over {horizon} calendar days "
        "using finalized daily closes. This measurement window is separate from "
        "the PM outlook/holding horizon; relative outperformance is not necessarily "
        "an absolute gain. Historical memory alpha is not evidence of predictive "
        "edge; do not infer historical wins or a win count from unqualified memory."
    )


def render_spot_plan(state: Mapping, text: str, stage: str, *, appendix: bool = False) -> str:
    """Replace execution prose at the shared structured/fallback output boundary.

    No regex can reliably remove hypothetical sizes from arbitrary prose. Spot
    plans therefore publish only directional labels and certified allocation
    fields. Other instrument paths retain their existing output.
    """
    raw = state.get("spot_allocation_data")
    if not raw and state.get("asset_type") != "crypto":
        return text
    allocation = (
        SpotAllocation.model_validate_json(raw)
        if raw
        else SpotAllocation(
            ticker=normalize_symbol(state["company_of_interest"]), held_quantity=None
        )
    )
    rating = parse_rating(text.replace("**Recommendation**:", "**Rating**:"))
    if stage == "Portfolio Manager" and state.get("final_rating"):
        rating = state["final_rating"]
    if stage == "Trader":
        action_match = re.search(
            r"\*\*(?:Action|Directional Bias)\*\*:\s*(Buy|Hold|Sell)\b", text, re.IGNORECASE
        )
        action = action_match.group(1).capitalize() if action_match else "Hold"
        return (
            f"**Directional Bias**: {action}\n\n"
            "**Reasoning**: Execution deferred to deterministic PM spot decision.\n\n"
            "**Entry Price**: unknown; no new entry authorized\n\n"
            "**Invalidation**: unknown; a spot reduction has no entry stop-loss\n\n"
            "**Position Sizing**: unknown until final PM decision; future scenario sizing unknown\n\n"
            f"DIRECTIONAL BIAS: **{action.upper()}**"
        )
    label = "Recommendation" if stage == "Research Manager" else "Rating"
    lines = [f"**{label}**: {rating}"]
    if stage == "Portfolio Manager":
        bias = "REVIEW" if rating == "REVIEW" else PortfolioRating(rating)
        decision = derive_spot_action(allocation, bias)
        lines.extend(["", render_spot_decision(decision)])
        reduction_explanation = underweight_explanation(decision, "en") if appendix else []
        if reduction_explanation:
            lines.extend(reduction_explanation)
        else:
            if decision.quantity == 0:
                lines.append("Sizing: unknown or no authorized trade; no actionable amount.")
            if allocation.unknown_reasons:
                lines.append("Sizing unknown: " + "; ".join(allocation.unknown_reasons))
    lines.extend(
        [
            "",
            "Market outlook is independent of holdings: bearish with a flat book is valid.",
            "Future scenarios: sizing unknown; recalculate from policy and allocation at that time.",
            "Entry/invalidation: unknown; a spot reduction is not a new entry with a stop-loss.",
            "PM outlook/holding horizon: unknown; journal evaluation horizon is not a forecast.",
            "Generated execution narrative withheld: amounts and historical claims are uncertified.",
        ]
    )
    return "\n".join(lines)
