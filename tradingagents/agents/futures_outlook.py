"""Effectful structured-only Futures reference outlook generation boundary."""

import logging
from collections.abc import Callable
from typing import assert_never

from langchain_core.messages import AIMessage
from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError,
)

from tradingagents.agents.outlook_diagnostics import (
    OutlookDiagnosticOutcome,
    OutlookFailureDetail as OutlookFailureDetail,
    OutlookGenerationDiagnostic as OutlookGenerationDiagnostic,
    outlook_failure_detail as _outlook_failure_detail,
)
from tradingagents.agents.outlook_structured import (
    OutlookModel as OutlookModel,
    StructuredOutlookModel as StructuredOutlookModel,
    supports_outlook_envelope,
)
from tradingagents.agents.state import AgentState
from tradingagents.agents.structured import (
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


class OutlookGenerationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    outlook: FuturesReferenceOutlook | None
    diagnostic: OutlookGenerationDiagnostic


def log_outlook_failure(stage: str, exc: Exception) -> None:
    """Log only failure identity and allowlisted metadata already on the exception."""
    _log_failure_detail(_outlook_failure_detail(stage, exc))


def _log_failure_detail(detail: OutlookFailureDetail) -> None:
    suffix = f" finish_reason={detail.finish_reason}" if detail.finish_reason is not None else ""
    if detail.tool_call_evidence is not None:
        suffix += f" tool_call_evidence={detail.tool_call_evidence}"
    if detail.validation_issues:
        suffix += " validation_issues=" + ",".join(
            f"{issue.path or '<unknown>'}:{issue.code}"
            + (f":{issue.reason}" if issue.reason is not None else "")
            for issue in detail.validation_issues
        )
    logger.warning(
        "Futures Reference Outlook: failure stage=%s exception_class=%s%s",
        detail.stage,
        detail.exception_class,
        suffix,
    )


def create_futures_outlook(
    llm: OutlookModel,
) -> Callable[[AgentState], OutlookGenerationResult]:
    """Adapt completed graph JSON evidence to the existing quick model boundary."""

    def generate(state: AgentState) -> OutlookGenerationResult:
        failures: list[OutlookFailureDetail] = []

        def record_failure(detail: OutlookFailureDetail) -> None:
            failures.append(detail)
            _log_failure_detail(detail)

        try:
            decision = WatchDecision.model_validate_json(state.get("crypto_futures_watch_data", ""))
        except ValidationError as exc:
            record_failure(_outlook_failure_detail("watch_validation", exc))
            return OutlookGenerationResult(
                outlook=None,
                diagnostic=OutlookGenerationDiagnostic(outcome="failed", failures=tuple(failures)),
            )
        try:
            snapshot = WatchSnapshot.model_validate_json(
                state.get("crypto_futures_watch_evidence", "")
            )
        except ValidationError as exc:
            record_failure(_outlook_failure_detail("evidence_validation", exc))
            outlook = unavailable_outlook(decision, "validation_failed")
        else:
            outlook = _generate_futures_outlook(snapshot, decision, llm, record_failure)
        outcome: OutlookDiagnosticOutcome = (
            "recovered"
            if failures and outlook.status == "available"
            else "failed"
            if failures
            else "no_details"
        )
        return OutlookGenerationResult(
            outlook=outlook,
            diagnostic=OutlookGenerationDiagnostic(outcome=outcome, failures=tuple(failures)),
        )

    return generate


def outlook_prompt(evidence: OutlookInput) -> str:
    """Serialize exact Decimal evidence without exposing hypothetical execution plans."""
    return (
        "Use only the evidence provided in this prompt. Do not call external data tools, "
        "search the web, or fetch market data.\n"
        "If the FuturesReferenceOutlook tool is supplied, call it with the outlook as its "
        "arguments. It only formats the output; it does not fetch data. Call no other tools. "
        "If the tool is not supplied, return only a JSON object matching the "
        "FuturesReferenceOutlook schema. Do not respond with standalone prose or Markdown.\n"
        "Return a reference-only FuturesReferenceOutlook with status=available, "
        "provenance.generation=structured_llm and unavailable_reason=null. Copy asset, symbol, "
        "as_of and watch_action exactly from evidence. as_of must be non-null.\n"
        "For wait, leaning may be long_leaning, short_leaning or balanced. For consider_long "
        "use long_leaning; for consider_short use short_leaning. Never change watch_action.\n"
        "Include primary_scenario and counter_scenario, each with at least one condition in "
        "conditions. primary_scenario.leaning must match leaning. For long_leaning or "
        "short_leaning, counter_scenario.leaning must be the opposite direction. "
        "Keep the outlook and both scenario rationales concise and nonblank.\n"
        "Include at least one condition in each of strengthening and weakening_invalidation. "
        "Copy every cited condition exactly from evidence, including interval, name, comparison, "
        "observed, threshold, met and as_of. Copy missing_evidence reason codes in order, "
        "unchanged. Choose review_point from next_1h_close, next_4h_close, next_1d_close or "
        "evidence_refresh, never unavailable.\n"
        "Thresholds are evidence conditions only. No orders, entry, stop, target, quantity, "
        "leverage or probability fields.\n" + evidence.model_dump_json()
    )


def generate_futures_outlook(
    snapshot: WatchSnapshot, decision: WatchDecision, llm: OutlookModel
) -> FuturesReferenceOutlook:
    """Run at most two structured attempts, with no free-text retry."""
    return _generate_futures_outlook(snapshot, decision, llm, _log_failure_detail)


def _generate_futures_outlook(
    snapshot: WatchSnapshot,
    decision: WatchDecision,
    llm: OutlookModel,
    record_failure: Callable[[OutlookFailureDetail], None],
) -> FuturesReferenceOutlook:
    def on_failure(stage: str, exc: Exception) -> None:
        record_failure(_outlook_failure_detail(stage, exc))

    try:
        evidence = prepare_outlook_input(snapshot, decision)
    except ContextContractError as exc:
        on_failure("input_validation", exc)
        return unavailable_outlook(decision, "semantic_mismatch")
    try:
        bind = getattr(llm, "with_structured_output", None)
        if callable(bind) and supports_outlook_envelope(bind):
            envelope = True
            structured = bind(FuturesReferenceOutlook, include_raw=True)
        else:
            envelope = False
            structured = bind_structured(
                llm,
                FuturesReferenceOutlook,
                "Futures Reference Outlook",
                on_failure=on_failure,
            )
    except NotImplementedError as exc:
        on_failure("binding", exc)
        return unavailable_outlook(decision, "unsupported_provider")
    except (AttributeError, TypeError, ValueError, RuntimeError, OSError) as exc:
        on_failure("binding", exc)
        return unavailable_outlook(decision, "generation_failed")
    if structured is None:
        return unavailable_outlook(decision, "unsupported_provider")
    prompt = outlook_prompt(evidence)
    for _ in range(2):
        result = invoke_structured(
            structured, prompt, "Futures Reference Outlook", on_failure=on_failure
        )
        if envelope:
            match result:
                case {"raw": AIMessage() | None as raw, "parsed": parsed, "parsing_error": error}:
                    if isinstance(error, Exception):
                        record_failure(_outlook_failure_detail("parse_error", error, raw=raw))
                        continue
                    if error is None:
                        result = parsed
                        if result is None:
                            stage = "no_response" if raw is None else "missing_structured_output"
                            record_failure(_outlook_failure_detail(stage, ValueError(), raw=raw))
        if result is not None:
            break
    else:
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
        on_failure("validation", exc)
        return unavailable_outlook(decision, "validation_failed")
    try:
        validate_outlook(outlook, evidence)
    except ContextContractError as exc:
        on_failure("semantic_validation", exc)
        return unavailable_outlook(decision, "semantic_mismatch")
    return outlook
