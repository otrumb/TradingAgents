"""Bounded reference projection; canonical outlook remains in its exact sidecar."""

import re
from collections.abc import Mapping, Sequence
from html import escape
from typing import Final, assert_never

from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_watch_models import WatchCondition, WatchDecision, WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import (
    FuturesReferenceOutlook,
    prepare_outlook_input,
    validate_outlook,
)
from tradingagents.dataflows.symbols import crypto_base

MAX_CONDITIONS: Final = 6
MAX_TEXT: Final = 320
_ORDER_WORDS: Final = re.compile(
    r"\b(?:buy|sell|entry|entries|stop|targets?|orders?|leverage|execute|execution|"
    r"trade|trading|position|sizing|allocate|open|enter|exit|profit)\b",
    re.IGNORECASE,
)


def validated_outlook(state: Mapping[str, str]) -> FuturesReferenceOutlook | None:
    """Parse once before report writes; verify run identity and exact evidence citations."""
    if state.get("asset_type") != "crypto" or not state.get("crypto_futures_outlook_data"):
        return None
    outlook = FuturesReferenceOutlook.model_validate_json(state["crypto_futures_outlook_data"])
    if not state.get("crypto_futures_watch_evidence") or not state.get("crypto_futures_watch_data"):
        raise ContextContractError(field="outlook watch evidence/decision pair")
    snapshot = WatchSnapshot.model_validate_json(state["crypto_futures_watch_evidence"])
    decision = WatchDecision.model_validate_json(state["crypto_futures_watch_data"])
    evidence = prepare_outlook_input(snapshot, decision)
    if outlook.asset != crypto_base(state.get("company_of_interest", "")):
        raise ContextContractError(field="outlook run identity")
    match outlook.status:
        case "available":
            validate_outlook(outlook, evidence)
        case "unavailable":
            if (outlook.asset, outlook.symbol, outlook.as_of, outlook.watch_action) != (
                evidence.asset,
                evidence.symbol,
                evidence.as_of,
                evidence.watch_action,
            ) or outlook.missing_evidence != evidence.missing_evidence:
                raise ContextContractError(field="unavailable outlook context")
        case unreachable:
            assert_never(unreachable)
    return outlook


def _text(value: str) -> str:
    """Bound plain text; withhold unsafe prose while preserving canonical sidecar."""
    value = " ".join(value.split())
    if (
        not value.isascii()
        or _ORDER_WORDS.search(value)
        or any(char in value for char in "{}[]`<>*\\")
    ):
        return "Detail retained in sidecar."
    return escape(value[:MAX_TEXT]).replace("_", "&#95;").replace("|", "&#124;")


def _conditions(label: str, conditions: Sequence[WatchCondition]) -> list[str]:
    lines = [f"- {label}:"]
    if not conditions:
        return [f"- {label}: unavailable"]
    for condition in conditions[:MAX_CONDITIONS]:
        lines.append(
            f"  - Evidence condition: {condition.interval} {_text(condition.name)}; "
            f"observed {_text(str(condition.observed))}; "
            f"comparison {escape(condition.comparison)}; "
            f"threshold {_text(str(condition.threshold))}; "
            f"met {str(condition.met).lower()}; closed {condition.as_of.isoformat()}."
        )
    if len(conditions) > MAX_CONDITIONS:
        lines.append("  - Additional citations retained in sidecar.")
    return lines


def render_outlook(outlook: FuturesReferenceOutlook) -> str:
    """Use identical deterministic Markdown parts for standalone and HTML reports."""
    lines = [
        "- Authority: reference-only",
        "- Scope: non-executable",
        "- Threshold meaning: evidence conditions only",
        f"- Status: {outlook.status}",
        f"- Leaning: {_text(outlook.leaning)}",
        "- Narrative rationale: retained in exact sidecar; not part of the authoritative report.",
        f"- As of: {outlook.as_of.isoformat() if outlook.as_of else 'unavailable'}",
        f"- Source: {outlook.provenance.source}; {outlook.provenance.market}",
    ]
    for label, scenario in (
        ("Primary scenario", outlook.primary_scenario),
        ("Counter scenario", outlook.counter_scenario),
    ):
        if scenario is None:
            lines.append(f"- {label}: unavailable")
        else:
            lines.append(f"- {label}: {_text(scenario.leaning)}")
            lines.extend(_conditions(f"{label} citations", scenario.conditions))
    lines.extend(_conditions("Strengthening", outlook.strengthening))
    lines.extend(_conditions("Weakening / invalidation", outlook.weakening_invalidation))
    lines.append("- Missing evidence:")
    lines.extend(f"  - {_text(item)}" for item in outlook.missing_evidence[:MAX_CONDITIONS])
    if not outlook.missing_evidence:
        lines.append("  - none")
    if len(outlook.missing_evidence) > MAX_CONDITIONS:
        lines.append("  - Additional evidence gaps retained in sidecar.")
    lines.append(f"- Next review point: {_text(outlook.review_point)}")
    if outlook.unavailable_reason is not None:
        lines.append(f"- Unavailable reason: {_text(outlook.unavailable_reason)}")
    return "\n".join(lines)
