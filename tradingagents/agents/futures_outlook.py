"""Effectful structured-only Futures reference outlook generation boundary."""

import logging
import re
from collections.abc import Callable
from typing import Literal, Protocol, assert_never

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    ValidationError,
    model_serializer,
)

from tradingagents.agents.outlook_validation_diagnostics import (
    MAX_VALIDATION_ISSUES,
    OutlookValidationIssue,
    outlook_validation_issues,
)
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

OutlookFailureStage = Literal[
    "watch_validation",
    "evidence_validation",
    "input_validation",
    "binding",
    "invocation",
    "empty_result",
    "validation",
    "semantic_validation",
    "unknown",
]
OutlookFinishReason = Literal["stop", "length", "content_filter", "tool_calls", "function_call"]
OutlookDiagnosticOutcome = Literal["no_details", "recovered", "failed"]
_FAILURE_STAGES = {
    "watch_validation",
    "evidence_validation",
    "input_validation",
    "binding",
    "invocation",
    "empty_result",
    "validation",
    "semantic_validation",
}
_FINISH_REASONS = {"stop", "length", "content_filter", "tool_calls", "function_call"}
_EXCEPTION_CLASS = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


class OutlookFailureDetail(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    stage: OutlookFailureStage
    exception_class: str = Field(min_length=1, max_length=64, pattern=_EXCEPTION_CLASS.pattern)
    finish_reason: OutlookFinishReason | None = None
    validation_issues: tuple[OutlookValidationIssue, ...] = Field(
        default=(), max_length=MAX_VALIDATION_ISSUES
    )

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> JsonValue:
        data = handler(self)
        if not self.validation_issues:
            data.pop("validation_issues", None)
        return data


class OutlookGenerationDiagnostic(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    outcome: OutlookDiagnosticOutcome
    failures: tuple[OutlookFailureDetail, ...] = Field(max_length=2)


class OutlookGenerationResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    outlook: FuturesReferenceOutlook | None
    diagnostic: OutlookGenerationDiagnostic


def _outlook_failure_detail(stage: str, exc: Exception) -> OutlookFailureDetail:
    completion = getattr(exc, "completion", None)
    choices = getattr(completion, "choices", None)
    reason = None
    if isinstance(choices, (list, tuple)) and choices:
        reason = getattr(choices[0], "finish_reason", None)
    exception_class = type(exc).__name__
    return OutlookFailureDetail(
        stage=stage if stage in _FAILURE_STAGES else "unknown",
        exception_class=(
            exception_class if _EXCEPTION_CLASS.fullmatch(exception_class) else "Exception"
        ),
        finish_reason=reason if isinstance(reason, str) and reason in _FINISH_REASONS else None,
        validation_issues=(
            outlook_validation_issues(exc) if stage in {"invocation", "validation"} else ()
        ),
    )


def log_outlook_failure(stage: str, exc: Exception) -> None:
    """Log only failure identity and allowlisted metadata already on the exception."""
    _log_failure_detail(_outlook_failure_detail(stage, exc))


def _log_failure_detail(detail: OutlookFailureDetail) -> None:
    suffix = f" finish_reason={detail.finish_reason}" if detail.finish_reason is not None else ""
    if detail.validation_issues:
        suffix += " validation_issues=" + ",".join(
            f"{issue.path or '<unknown>'}:{issue.code}" for issue in detail.validation_issues
        )
    logger.warning(
        "Futures Reference Outlook: failure stage=%s exception_class=%s%s",
        detail.stage,
        detail.exception_class,
        suffix,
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
) -> Callable[[AgentState], OutlookGenerationResult]:
    """Adapt completed graph JSON evidence to the existing quick model boundary."""

    def generate(state: AgentState) -> OutlookGenerationResult:
        failures: list[OutlookFailureDetail] = []

        def record_failure(stage: str, exc: Exception) -> None:
            detail = _outlook_failure_detail(stage, exc)
            failures.append(detail)
            _log_failure_detail(detail)

        try:
            decision = WatchDecision.model_validate_json(state.get("crypto_futures_watch_data", ""))
        except ValidationError as exc:
            record_failure("watch_validation", exc)
            return OutlookGenerationResult(
                outlook=None,
                diagnostic=OutlookGenerationDiagnostic(outcome="failed", failures=tuple(failures)),
            )
        try:
            snapshot = WatchSnapshot.model_validate_json(
                state.get("crypto_futures_watch_evidence", "")
            )
        except ValidationError as exc:
            record_failure("evidence_validation", exc)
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
    return _generate_futures_outlook(snapshot, decision, llm, log_outlook_failure)


def _generate_futures_outlook(
    snapshot: WatchSnapshot,
    decision: WatchDecision,
    llm: OutlookModel,
    on_failure: Callable[[str, Exception], None],
) -> FuturesReferenceOutlook:
    try:
        evidence = prepare_outlook_input(snapshot, decision)
    except ContextContractError as exc:
        on_failure("input_validation", exc)
        return unavailable_outlook(decision, "semantic_mismatch")
    try:
        structured = bind_structured(
            llm,
            FuturesReferenceOutlook,
            "Futures Reference Outlook",
            on_failure=on_failure,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        on_failure("binding", exc)
        return unavailable_outlook(decision, "generation_failed")
    if structured is None:
        return unavailable_outlook(decision, "unsupported_provider")
    prompt = outlook_prompt(evidence)
    result = invoke_structured(
        structured, prompt, "Futures Reference Outlook", on_failure=on_failure
    )
    if result is None:
        result = invoke_structured(
            structured, prompt, "Futures Reference Outlook", on_failure=on_failure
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
        on_failure("validation", exc)
        return unavailable_outlook(decision, "validation_failed")
    try:
        validate_outlook(outlook, evidence)
    except ContextContractError as exc:
        on_failure("semantic_validation", exc)
        return unavailable_outlook(decision, "semantic_mismatch")
    return outlook
