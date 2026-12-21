"""Allowlisted diagnostics for the closed Futures output schema, never its input."""

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from tradingagents.dataflows.crypto_watch_models import WatchCondition
from tradingagents.dataflows.futures_outlook_models import (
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
MAX_VALIDATION_ISSUES = 8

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

    @field_validator("path")
    @classmethod
    def allowed_path(cls, path: str | None) -> str | None:
        if path is not None and path not in _SAFE_PATHS:
            raise ValueError("Unrecognized outlook schema path")
        return path


def outlook_validation_issues(exc: Exception) -> tuple[OutlookValidationIssue, ...]:
    """Only direct Pydantic failures naming our output model have attributable paths."""
    if type(exc) is not ValidationError or exc.title != FuturesReferenceOutlook.__name__:
        return ()
    issues: list[OutlookValidationIssue] = []
    for error in exc.errors(include_input=False, include_context=False, include_url=False):
        code = error["type"]
        if code not in _ERROR_CODES:
            continue
        # Extra-field locations are payload keys, never schema paths.
        path = None
        if code != "extra_forbidden":
            location = tuple(None if type(part) is int else part for part in error["loc"])
            path = _PATHS.get(location)
        issue = OutlookValidationIssue(code=code, path=path)
        if issue not in issues:
            issues.append(issue)
        if len(issues) == MAX_VALIDATION_ISSUES:
            break
    return tuple(issues)
