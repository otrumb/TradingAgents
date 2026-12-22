from typing import Literal, get_args

from langchain_core.messages import AIMessage
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    SerializerFunctionWrapHandler,
    model_serializer,
)

from tradingagents.agents.outlook_validation_diagnostics import (
    MAX_VALIDATION_ISSUES,
    OutlookValidationIssue,
    outlook_validation_issues,
)

OutlookFailureStage = Literal[
    "watch_validation",
    "evidence_validation",
    "input_validation",
    "binding",
    "invocation",
    "empty_result",
    "no_response",
    "missing_structured_output",
    "parse_error",
    "validation",
    "semantic_validation",
    "unknown",
]
OutlookFinishReason = Literal["stop", "length", "content_filter", "tool_calls", "function_call"]
OutlookDiagnosticOutcome = Literal["no_details", "recovered", "failed"]
_FAILURE_STAGES = frozenset(get_args(OutlookFailureStage))
_FINISH_REASONS = frozenset(get_args(OutlookFinishReason))
_EXCEPTION_CLASSES = frozenset(
    {
        "APIConnectionError",
        "APIError",
        "APIStatusError",
        "APITimeoutError",
        "AttributeError",
        "AuthenticationError",
        "BadRequestError",
        "ClientError",
        "ConnectionError",
        "ContentFilterFinishReasonError",
        "ContextContractError",
        "InternalServerError",
        "KeyError",
        "LengthFinishReasonError",
        "ModelRefusalError",
        "NotImplementedError",
        "OSError",
        "OutputParserException",
        "RateLimitError",
        "RuntimeError",
        "TimeoutError",
        "TypeError",
        "ValidationError",
        "ValueError",
    }
)


class OutlookFailureDetail(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    stage: OutlookFailureStage
    exception_class: str = Field(
        min_length=1, max_length=64, pattern=r"^[A-Za-z_][A-Za-z0-9_]{0,63}$"
    )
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


def outlook_failure_detail(
    stage: str, exc: Exception, *, raw: AIMessage | None = None
) -> OutlookFailureDetail:
    metadata = raw.response_metadata if raw is not None else {}
    choices = getattr(getattr(exc, "completion", None), "choices", None)
    exception_reason = (
        getattr(choices[0], "finish_reason", None)
        if isinstance(choices, (list, tuple)) and choices
        else None
    )
    reason = next(
        (
            value
            for value in (
                metadata.get("finish_reason"),
                exception_reason,
                metadata.get("normalized_finish_reason"),
            )
            if isinstance(value, str) and value in _FINISH_REASONS
        ),
        None,
    )
    exception_class = type(exc).__name__
    return OutlookFailureDetail(
        stage=stage if stage in _FAILURE_STAGES else "unknown",
        exception_class=exception_class if exception_class in _EXCEPTION_CLASSES else "Exception",
        finish_reason=reason,
        validation_issues=(
            outlook_validation_issues(exc)
            if stage in {"invocation", "validation", "parse_error"}
            else ()
        ),
    )
