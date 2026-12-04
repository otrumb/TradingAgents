"""Allowlisted typed projections for consolidated reports."""

from tradingagents.crypto_pattern_report import render_patterns, validate_patterns
from tradingagents.crypto_report import render_public_evidence
from tradingagents.dataflows.crypto_models import SourceFailure
from tradingagents.dataflows.crypto_spot_models import SpotPriceContext
from tradingagents.report_decision import decision_summary
from tradingagents.report_futures_outlook import render_outlook, validated_outlook

ReportParts = list[tuple[str, str, list[tuple[str, str, str]]]]

REVIEW_LABEL = (
    "- Authority: non-authoritative\n"
    "- Execution: non-executable\n"
    "- Purpose: for review only\n"
    "- Actionable surface: Decision Summary only\n\n"
)


def structured_parts(state: dict) -> ReportParts:
    """Watch details and relative baseline already belong to Decision Summary.

    Context/derivatives renderers expose arbitrary strings and unbounded
    collections. Keep those families in exact sidecars until safe renderers exist.
    """
    parts: ReportParts = []
    summary = decision_summary(state)
    if summary:
        parts.append(
            ("Decision Summary", "0_summary", [("Deterministic Decision", "decision.md", summary)])
        )
    outlook = validated_outlook(state)
    if outlook is not None:
        parts.append(
            (
                "Futures Reference Outlook",
                "8_futures_outlook",
                [("Reference Outlook", "outlook.md", render_outlook(outlook))],
            )
        )
    patterns = validate_patterns(state)
    if patterns is not None:
        text = render_patterns(patterns.summary())
        if state.get("asset_type") == "crypto":
            text = REVIEW_LABEL + text
        parts.append(
            (
                "Classic Pattern Evidence",
                "6_patterns",
                [("Certified Observations", "patterns.md", text)],
            )
        )
    if state.get("asset_type") == "crypto" and state.get("crypto_market_data"):
        spot = SpotPriceContext.model_validate_json(state["crypto_market_data"])
        # Provider failure payloads stay exact in sidecars, outside human output.
        projection = spot.model_copy(
            update={
                name: SourceFailure(kind=failure.kind, detail="Detail retained in sidecar.")
                for name in ("daily_failure", "intraday_failure")
                if (failure := getattr(spot, name)) is not None
            }
        )
        parts.append(
            (
                "Spot Price Evidence",
                "7_spot",
                [
                    (
                        "Finality and Provenance",
                        "spot.md",
                        REVIEW_LABEL + render_public_evidence(projection),
                    )
                ],
            )
        )
    return parts
