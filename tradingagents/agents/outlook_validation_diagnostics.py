"""Allowlisted diagnostics for the closed Futures output schema, never its input."""

from typing import Literal, Self, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    JsonValue,
    SerializerFunctionWrapHandler,
    ValidationError,
    field_validator,
    model_serializer,
    model_validator,
)

from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_watch_models import WatchCondition
from tradingagents.dataflows.futures_outlook_models import (
    AvailableContentError,
    AvailableViolation,
    FuturesReferenceOutlook,
    OutlookProvenance,
    OutlookScenario,
)

ErrorCode = Literal[
    "missing",
    "extra_forbidden",
    "literal_error",
    "value_error",
    "model_type",
    "model_attributes_type",
    "string_type",
    "string_too_short",
    "string_pattern_mismatch",
    "tuple_type",
    "too_short",
    "too_long",
    "decimal_type",
    "decimal_parsing",
    "finite_number",
    "bool_type",
    "bool_parsing",
    "datetime_type",
    "datetime_parsing",
    "datetime_from_date_parsing",
    "timezone_aware",
    "json_invalid",
]
_ERROR_CODES = frozenset(get_args(ErrorCode))
_VIOLATIONS = get_args(AvailableViolation)
MAX_VALIDATION_ISSUES = 8

OutlookValidationReason = Literal[
    "symbol_mismatch",
    "available_content",
    "unavailable_content",
    "watch_action_override",
    "counter_scenario",
]
_ROOT_REASONS: dict[str, OutlookValidationReason] = {
    "outlook symbol": "symbol_mismatch",
    "available outlook content": "available_content",
    "unavailable outlook content": "unavailable_content",
    "outlook watch action override": "watch_action_override",
    "outlook counter scenario": "counter_scenario",
}

# Full paths only. Integer positions are normalized to [] rather than persisted.
_PATHS = {
    (): "$",
    **{(field,): field for field in FuturesReferenceOutlook.model_fields},
    **{("provenance", field): f"provenance.{field}" for field in OutlookProvenance.model_fields},
}
for _scenario in ("primary_scenario", "counter_scenario"):
    for _field in OutlookScenario.model_fields:
        _PATHS[(_scenario, _field)] = f"{_scenario}.{_field}"
for _prefix in (
    ("primary_scenario", "conditions"),
    ("counter_scenario", "conditions"),
    ("strengthening",),
    ("weakening_invalidation",),
):
    _item = ".".join(_prefix) + "[]"
    _PATHS[(*_prefix, None)] = _item
    for _field in WatchCondition.model_fields:
        _PATHS[(*_prefix, None, _field)] = f"{_item}.{_field}"
_PATHS[("missing_evidence", None)] = "missing_evidence[]"
_SAFE_PATHS = frozenset(_PATHS.values())


class OutlookValidationIssue(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    code: ErrorCode
    path: str | None = None
    reason: OutlookValidationReason | None = None
    violations: tuple[AvailableViolation, ...] = ()

    @field_validator("path")
    @classmethod
    def allowed_path(cls, path: str | None) -> str | None:
        if path is not None and path not in _SAFE_PATHS:
            raise ValueError("Unrecognized outlook schema path")
        return path

    @model_validator(mode="after")
    def root_reason_only(self) -> Self:
        if self.reason is not None and (self.path, self.code) != ("$", "value_error"):
            raise ValueError("Outlook reason requires a root value error")
        if self.violations and (
            self.reason != "available_content"
            or self.violations != tuple(v for v in _VIOLATIONS if v in self.violations)
        ):
            raise ValueError("Invalid available content violations")
        return self

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> JsonValue:
        data = handler(self)
        if self.reason is None:
            data.pop("reason", None)
        if not self.violations:
            data.pop("violations", None)
        return data


def outlook_validation_issues(exc: Exception) -> tuple[OutlookValidationIssue, ...]:
    """Only direct Pydantic failures naming our output model have attributable paths."""
    if type(exc) is not ValidationError or exc.title != FuturesReferenceOutlook.__name__:
        return ()
    issues: list[OutlookValidationIssue] = []
    for error in exc.errors(include_input=False, include_context=True, include_url=False):
        code = error["type"]
        if code not in _ERROR_CODES:
            continue
        # Extra-field locations are payload keys, never schema paths.
        path = None
        if code != "extra_forbidden":
            location = tuple(None if type(part) is int else part for part in error["loc"])
            path = _PATHS.get(location)
        reason = None
        violations: tuple[AvailableViolation, ...] = ()
        if code == "value_error" and error["loc"] == ():
            cause = error.get("ctx", {}).get("error")
            if type(cause) is AvailableContentError:
                reason = "available_content"
                details = getattr(cause, "violations", None)
                if (
                    type(details) is tuple
                    and len(details) <= len(_VIOLATIONS)
                    and all(type(item) is str for item in details)
                    and details == tuple(v for v in _VIOLATIONS if v in details)
                ):
                    violations = details
            elif type(cause) is ContextContractError:
                field = getattr(cause, "field", None)
                if type(field) is str:
                    reason = _ROOT_REASONS.get(field)
        issue = OutlookValidationIssue(code=code, path=path, reason=reason, violations=violations)
        if issue not in issues:
            issues.append(issue)
        if len(issues) == MAX_VALIDATION_ISSUES:
            break
    return tuple(issues)
