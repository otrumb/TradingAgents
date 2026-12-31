"""Journal extension boundary and write-once merge policy.

Unknown JSON extensions remain lossless for forward compatibility.
"""

import json
from datetime import UTC, date, datetime, time, timedelta
from typing import Final

from pydantic import ValidationError

from tradingagents.dataflows.crypto_entry_worth import EntryWorthAssessment
from tradingagents.dataflows.crypto_forecast_models import (
    EntryAssessment,
    ForecastScore,
    FuturesForecast,
)
from tradingagents.memory.journal_outcomes import JSONObject

KNOWN_EXTENSIONS: Final = frozenset(
    {
        "report_snapshot",
        "futures_forecast",
        "futures_entry_assessment",
        "futures_entry_worth",
        "futures_outcome",
    }
)
_CORE_FIELDS: Final = frozenset(
    {
        "schema",
        "version",
        "date",
        "ticker",
        "rating",
        "decision",
        "outcome",
        "reflection",
        "provenance",
    }
)
_DECISION_FIELDS: Final = frozenset({"relative_signal", "report_snapshot", "futures_forecast"})


class ExtensionError(ValueError):
    """An extension violates the storage contract."""

    def __init__(self, field: str, reason: str):
        self.field = field
        self.reason = reason
        super().__init__(f"Invalid journal extension {field}: {reason}")


def validate_extensions(extensions: JSONObject) -> JSONObject:
    """Validate known domain facts and detach all JSON from caller state."""
    from tradingagents.report_delta import ReportSnapshot

    models = {
        "report_snapshot": ReportSnapshot,
        "futures_forecast": FuturesForecast,
        "futures_entry_assessment": EntryAssessment,
        "futures_entry_worth": EntryWorthAssessment,
        "futures_outcome": ForecastScore,
    }
    validated = json.loads(json.dumps(extensions, allow_nan=False))
    for key in extensions:
        if key in _CORE_FIELDS or key == "relative_signal":
            raise ExtensionError(key, "reserved field")
        if key in models:
            try:
                value = models[key].model_validate_json(json.dumps(validated[key]))
            except ValidationError as exc:
                raise ExtensionError(key, "invalid typed facts") from exc
            validated[key] = value.model_dump(mode="json")
    return validated


def validate_extension_identity(document: JSONObject) -> None:
    from tradingagents.dataflows.symbols import crypto_base

    snapshot = document.get("report_snapshot")
    if snapshot is not None and (
        snapshot["ticker"] != document["ticker"]
        or snapshot["trade_date"] != document["date"]
        or snapshot["rating"] != document["rating"]
    ):
        raise ExtensionError("report_snapshot", "journal identity mismatch")
    forecast = document.get("futures_forecast")
    if forecast is not None and forecast["decision"]["asset"] != crypto_base(document["ticker"]):
        raise ExtensionError("futures_forecast", "journal ticker mismatch")
    if forecast is not None and forecast["decision"]["as_of"] is not None:
        decision = forecast["decision"]
        stamp = datetime.fromisoformat(decision["as_of"]).astimezone(UTC)
        trade_date = date.fromisoformat(document["date"])
        exclusive_day_end = (
            stamp.date() - trade_date == timedelta(days=1)
            and stamp.time() == time.min
            and decision["observable_at"] == decision["as_of"]
        )
        if stamp.date() != trade_date and not exclusive_day_end:
            raise ExtensionError("futures_forecast", "journal date mismatch")
    outcome = document.get("futures_outcome")
    assessment = document.get("futures_entry_assessment")
    for field in ("futures_entry_assessment", "futures_entry_worth", "futures_outcome"):
        if document.get(field) is not None and forecast is None:
            raise ExtensionError(field, "missing frozen forecast")
    worth = document.get("futures_entry_worth")
    if worth is not None and (
        assessment is None or worth["forecast"] != forecast or worth["entry"] != assessment
    ):
        raise ExtensionError("futures_entry_worth", "missing or mismatched frozen ready entry")
    if outcome is not None and (
        outcome["forecast"] != forecast
        or (assessment is not None and outcome["entry"] != assessment)
    ):
        raise ExtensionError("futures_outcome", "frozen forecast/entry mismatch")


def merge_derived(document: JSONObject, extensions: JSONObject) -> JSONObject:
    """Merge derived facts once; identical retries leave the document unchanged."""
    for key in extensions:
        if key in _DECISION_FIELDS:
            raise ExtensionError(key, "decision-time field is immutable")
    validated = validate_extensions(extensions)
    merged = {**document, **validated}
    validate_extension_identity(merged)
    if "futures_entry_worth" in validated and "futures_entry_worth" not in document:
        if "futures_outcome" in document:
            raise ExtensionError("futures_entry_worth", "outcome already exists")
        if "futures_entry_assessment" not in document:
            raise ExtensionError("futures_entry_worth", "ready entry must be persisted first")
    if (
        "futures_outcome" in validated
        and "futures_outcome" not in document
        and validated["futures_outcome"]["entry"]["status"] == "ready"
        and "futures_entry_worth" not in document
    ):
        raise ExtensionError("futures_outcome", "entry worth must be persisted first")
    for key, value in validated.items():
        if key in document and json.dumps(document[key], sort_keys=True) != json.dumps(
            value, sort_keys=True
        ):
            raise ExtensionError(key, "conflicting write-once update")
    return merged
