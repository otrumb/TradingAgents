"""Local journal extension contract, independent of market-data collectors.

Baseline v1 records ETHBTC seven-day momentum and an inclusive neutral band.
Decimal facts use plain, minimal decimal strings; no exponent or signed zero.
Unknown fields remain available for forward-compatible metadata.
"""

from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Final

from tradingagents.memory.journal_outcomes import JSONObject, JSONValue

DIRECTIONS: Final = {"ETH_OUTPERFORM": 1, "BTC_OUTPERFORM": -1, "NEUTRAL": None, "REVIEW": None}


class RelativeBiasProvenance(StrEnum):
    STRUCTURED = "structured"
    STRUCTURED_REVIEW = "structured_review"
    FALLBACK_PARSED = "fallback_parsed"
    MISSING_OR_SCHEMA_FAILURE = "missing_or_schema_failure"


class RelativeSignalError(ValueError):
    def __init__(self, field: str):
        self.field = field
        super().__init__(f"Invalid relative_signal: {field}")


def decimal_fact(value: JSONValue) -> Decimal:
    """Reject noncanonical or nonfinite wire decimal facts."""
    if not isinstance(value, str):
        raise RelativeSignalError("decimal string")
    try:
        number = Decimal(value)
    except InvalidOperation as error:
        raise RelativeSignalError("decimal string") from error
    if not number.is_finite():
        raise RelativeSignalError("finite decimal")
    canonical = format(number, "f")
    if "." in canonical:
        canonical = canonical.rstrip("0").rstrip(".")
    if number == 0:
        canonical = "0"
    if value != canonical:
        raise RelativeSignalError("canonical decimal")
    return number


def validate_relative_signal(value: JSONValue, rating: str) -> JSONObject:
    """Validate reserved facts without rewriting decision-time metadata."""
    if not isinstance(value, dict) or value.get("absolute_bias") != rating:
        raise RelativeSignalError("absolute_bias")
    bias = value.get("relative_bias_7d")
    if not isinstance(bias, str) or bias not in DIRECTIONS:
        raise RelativeSignalError("relative_bias_7d")
    if "relative_bias_provenance" in value:
        try:
            provenance = RelativeBiasProvenance(value["relative_bias_provenance"])
        except (ValueError, TypeError) as error:
            raise RelativeSignalError("relative_bias_provenance") from error
        if (provenance == RelativeBiasProvenance.STRUCTURED and bias == "REVIEW") or (
            provenance
            in {
                RelativeBiasProvenance.STRUCTURED_REVIEW,
                RelativeBiasProvenance.MISSING_OR_SCHEMA_FAILURE,
            }
            and bias != "REVIEW"
        ):
            raise RelativeSignalError("relative_bias_provenance/bias")
    baseline = value.get("baseline")
    if not isinstance(baseline, dict):
        raise RelativeSignalError("baseline")
    if baseline.get("method") == "ethbtc-ema-momentum":
        if (
            type(baseline.get("version")) is not int
            or baseline["version"] != 1
            or type(baseline.get("lookback_days")) is not int
            or baseline["lookback_days"] != 7
        ):
            raise RelativeSignalError("baseline method")
        if baseline.get("bias") == "UNAVAILABLE":
            if any(
                baseline.get(key) is not None for key in ("ema20", "ema50", "return_7d")
            ) or baseline.get("unavailable_reason") not in {
                "insufficient_history",
                "noncontiguous_history",
            }:
                raise RelativeSignalError("unavailable baseline")
            return value
        ema20 = decimal_fact(baseline.get("ema20"))
        ema50 = decimal_fact(baseline.get("ema50"))
        momentum = decimal_fact(baseline.get("return_7d"))
        expected = "NEUTRAL"
        if ema20 > ema50 and momentum > 0:
            expected = "ETH_OUTPERFORM"
        if ema20 < ema50 and momentum < 0:
            expected = "BTC_OUTPERFORM"
        if (
            ema20 <= 0
            or ema50 <= 0
            or baseline.get("bias") != expected
            or baseline.get("unavailable_reason") is not None
        ):
            raise RelativeSignalError("baseline bias")
        return value
    if (
        baseline.get("method") != "ethbtc-momentum"
        or type(baseline.get("version")) is not int
        or baseline.get("version") != 1
        or type(baseline.get("lookback_days")) is not int
        or baseline.get("lookback_days") != 7
    ):
        raise RelativeSignalError("baseline method")
    momentum = decimal_fact(baseline.get("return_7d"))
    threshold = decimal_fact(baseline.get("neutral_threshold"))
    if threshold < 0:
        raise RelativeSignalError("neutral_threshold")
    expected = "NEUTRAL"
    if momentum > threshold:
        expected = "ETH_OUTPERFORM"
    elif momentum < -threshold:
        expected = "BTC_OUTPERFORM"
    if baseline.get("bias") != expected:
        raise RelativeSignalError("baseline bias")
    return value
