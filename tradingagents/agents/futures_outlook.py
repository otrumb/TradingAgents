"""Effectful structured-only Futures reference outlook generation boundary."""

import logging
from collections.abc import Callable
from typing import Protocol, assert_never

from pydantic import BaseModel, JsonValue, ValidationError

from tradingagents.agents.state import AgentState
from tradingagents.agents.structured import (
    NO_EXTERNAL_TOOLS,
    bind_structured,
    invoke_structured,
)
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import (
    FuturesReferenceOutlook,
    OutlookInput,
    prepare_outlook_input,
    unavailable_outlook,
    validate_outlook,
)

logger = logging.getLogger(__name__)


def log_outlook_failure(stage: str, exc: Exception) -> None:
    """Log only failure identity and allowlisted metadata already on the exception."""
    completion = getattr(exc, "completion", None)
    choices = getattr(completion, "choices", None)
    reason = None
    if isinstance(choices, (list, tuple)) and choices:
        reason = getattr(choices[0], "finish_reason", None)
    if isinstance(reason, str) and reason in (
        "stop",
        "length",
        "content_filter",
        "tool_calls",
        "function_call",
    ):
        logger.warning(
            "Futures Reference Outlook: failure stage=%s exception_class=%s finish_reason=%s",
            stage,
            type(exc).__name__,
            reason,
        )
    else:
        logger.warning(
            "Futures Reference Outlook: failure stage=%s exception_class=%s",
            stage,
            type(exc).__name__,
        )


class StructuredOutlookModel(Protocol):
    def invoke(self, prompt: str) -> BaseModel | JsonValue: ...


class OutlookModel(Protocol):
    """Accept existing constructed LLM; model/provider settings stay with caller."""

    def with_structured_output(
        self, schema: type[FuturesReferenceOutlook]
    ) -> StructuredOutlookModel | None: ...


def create_futures_outlook(
    llm: OutlookModel,
) -> Callable[[AgentState], FuturesReferenceOutlook | None]:
    """Adapt completed graph JSON evidence to the existing quick model boundary."""

    def generate(state: AgentState) -> FuturesReferenceOutlook | None:
        try:
            decision = WatchDecision.model_validate_json(state.get("crypto_futures_watch_data", ""))
        except ValidationError as exc:
            log_outlook_failure("watch_validation", exc)
            return None
        try:
            snapshot = WatchSnapshot.model_validate_json(
                state.get("crypto_futures_watch_evidence", "")
            )
        except ValidationError as exc:
            log_outlook_failure("evidence_validation", exc)
            return unavailable_outlook(decision, "validation_failed")
        return generate_futures_outlook(snapshot, decision, llm)

    return generate


def outlook_prompt(evidence: OutlookInput) -> str:
    """Serialize exact Decimal evidence without exposing hypothetical execution plans."""
    return (
        f"{NO_EXTERNAL_TOOLS}\n"
        "Produce a FuturesReferenceOutlook reference explanation only. Copy asset, symbol, "
        "as_of and watch_action exactly. Never override deterministic watch action. WAIT "
        "allows long_leaning, short_leaning or explicit balanced. Include primary and counter "
        "scenarios, strengthening and weakening/invalidation citations. Copy cited conditions "
        "exactly, including interval, name, comparison, observed, threshold, met and as_of. "
        "Thresholds are evidence conditions only. No orders, entry, stop, target, quantity, "
        "leverage or probability fields. Preserve missing_evidence reason codes. "
        "Use status available and provenance generation structured_llm.\n"
        + evidence.model_dump_json()
    )


def generate_futures_outlook(
    snapshot: WatchSnapshot, decision: WatchDecision, llm: OutlookModel
) -> FuturesReferenceOutlook:
    """One structured attempt; unavailable is terminal, with no free-text retry."""
    try:
        evidence = prepare_outlook_input(snapshot, decision)
    except ContextContractError as exc:
        log_outlook_failure("input_validation", exc)
        return unavailable_outlook(decision, "semantic_mismatch")
    try:
        structured = bind_structured(
            llm,
            FuturesReferenceOutlook,
            "Futures Reference Outlook",
            on_failure=log_outlook_failure,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        log_outlook_failure("binding", exc)
        return unavailable_outlook(decision, "generation_failed")
    if structured is None:
        return unavailable_outlook(decision, "unsupported_provider")
    prompt = outlook_prompt(evidence)
    result = invoke_structured(
        structured, prompt, "Futures Reference Outlook", on_failure=log_outlook_failure
    )
    if result is None:
        result = invoke_structured(
            structured, prompt, "Futures Reference Outlook", on_failure=log_outlook_failure
        )
    if result is None:
        return unavailable_outlook(decision, "generation_failed")
    match result:
        case BaseModel():
            payload = result.model_dump(mode="json")
        case dict() | list() | str() | int() | float() | bool() | None:
            payload = result
        case unreachable:
            assert_never(unreachable)
    try:
        outlook = FuturesReferenceOutlook.model_validate(payload)
    except ValidationError as exc:
        log_outlook_failure("validation", exc)
        return unavailable_outlook(decision, "validation_failed")
    try:
        validate_outlook(outlook, evidence)
    except ContextContractError as exc:
        log_outlook_failure("semantic_validation", exc)
        return unavailable_outlook(decision, "semantic_mismatch")
    return outlook
