from datetime import UTC, date, datetime

import pytest
from pydantic import JsonValue, ValidationError

from tradingagents.dataflows.crypto_pattern_catalog_v2 import load_pattern_catalog_v2
from tradingagents.dataflows.crypto_pattern_models import (
    CryptoPatternEvidence,
    CryptoPatternSummary,
    PatternEvent,
    PatternScanCoverage,
    PatternScanError,
    PatternStreamEvidence,
    PatternStreamSummary,
)

IDS = tuple(
    entry.id for entry in load_pattern_catalog_v2().entries if entry.implementation == "talib"
)
STAMP = datetime(2026, 1, 10, tzinfo=UTC)


@pytest.fixture
def event_payload() -> dict[str, JsonValue]:
    return {
        "asset": "BTC",
        "market": "spot",
        "timeframe": "1d",
        "pattern_id": IDS[0],
        "status": "confirmed",
        "raw_signal": -200,
        "event_type": "talib",
        "output_encoding": "bull_bear_sign",
        "directional_semantics": "directional",
        "direction": "bearish",
        "signal_at": STAMP.isoformat(),
        "confirmation_at": STAMP.isoformat(),
        "observable_at": STAMP.isoformat(),
    }


@pytest.mark.parametrize(
    "signal,direction", [(1, "bullish"), (100, "bullish"), (-200, "bearish"), (17, "bullish")]
)
def test_exact_nonzero_signal_survives_json(event_payload, signal, direction):
    event = PatternEvent.model_validate(
        event_payload | {"raw_signal": signal, "direction": direction}
    )
    restored = PatternEvent.model_validate_json(event.model_dump_json())
    assert (restored.raw_signal, restored.direction) == (signal, direction)


@pytest.mark.parametrize(
    "patch",
    [
        {"raw_signal": 0},
        {"raw_signal": True},
        {"raw_signal": -1.5},
        {"raw_signal": "-100"},
        {"direction": "bullish"},
        {"pattern_id": "chart.double_bottom"},
        {"pattern_id": "double_bottom"},
        {"bar_state": "realtime_confirmed"},
        {"pivot_at": None},
        {"extreme_at": None},
        {"anchor_status": "not_applicable"},
        {"status": "forming"},
        {"status": "failed"},
        {"confirmation_at": "2026-01-09T00:00:00Z"},
        {"observable_at": "2026-01-09T00:00:00Z"},
    ],
)
def test_invalid_talib_event_rejected(event_payload, patch):
    with pytest.raises(ValidationError):
        PatternEvent.model_validate(event_payload | patch)


@pytest.mark.parametrize("field", ["action", "rating", "order", "size", "forecast", "candles"])
def test_event_forbids_decision_fields(event_payload, field):
    with pytest.raises(ValidationError, match="Extra inputs"):
        PatternEvent.model_validate(event_payload | {field: "forbidden"})


def test_partition_distinguishes_detected_absent_error():
    coverage = PatternScanCoverage.model_validate(
        {
            "detected": IDS[:1],
            "scanned_absent": IDS[1:60],
            "error": [{"pattern_id": IDS[60], "error_type": "ValueError"}],
        },
        context={"scanner_ids": IDS},
    )
    assert coverage.detected == IDS[:1]
    assert coverage.scanned_absent == IDS[1:60]
    assert coverage.error == (PatternScanError(pattern_id=IDS[60], error_type="ValueError"),)


@pytest.mark.parametrize(
    "patch",
    [
        {"scanned_absent": IDS[1:]},
        {"detected": IDS[:1], "scanned_absent": IDS},
        {"scanned_absent": tuple(reversed(IDS))},
        {"scanned_absent": IDS[:-1] + IDS[:1]},
        {"scanned_absent": IDS[:-1] + ("chart.fake",)},
        {"scanned_absent": IDS[:-1] + ("candles.unknown",)},
    ],
)
def test_invalid_partition_rejected_at_catalog_boundary(patch):
    with pytest.raises(ValidationError):
        PatternScanCoverage.model_validate(patch, context={"scanner_ids": IDS})


def test_catalog_boundary_rejects_unknown_candle_event(event_payload):
    with pytest.raises(ValidationError, match="scanner ID"):
        PatternEvent.model_validate(
            event_payload | {"pattern_id": "candles.unknown"}, context={"scanner_ids": IDS}
        )


@pytest.fixture
def stream_payload(event_payload):
    stream = {
        "asset": "BTC",
        "market": "spot",
        "timeframe": "1d",
        "status": "ok",
        "bar_state": "realtime_confirmed",
        "bar_count": 1,
        "required_bars": 1,
        "first_bar_at": STAMP,
        "last_bar_at": STAMP,
        "events": [event_payload],
        "scan_coverage": {"detected": IDS[:1], "scanned_absent": IDS[1:]},
        "chart_coverage": {"scanned_absent": ("chart.double_bottom", "chart.double_top")},
        "provenance": {
            "endpoint": "/klines",
            "retrieved_at": STAMP,
            "runner_version": "1",
            "dependency_version": "0.8.4",
            "catalog_digest": "fixture",
            "semantics_registry_version": "fixture",
            "semantics_registry_digest": "fixture",
            "chart_detector_version": "native-double-turn-v1",
        },
    }
    return stream


@pytest.mark.parametrize("model", [CryptoPatternEvidence, CryptoPatternSummary])
@pytest.mark.parametrize("historical", [True, False])
def test_run_rejects_wrong_stream_bar_state(stream_payload, model, historical):
    stream = stream_payload
    if model is CryptoPatternSummary:
        stream = PatternStreamEvidence.model_validate(stream).model_dump()
        stream["latest_events"] = stream.pop("events")
        stream["event_count"] = 1
    payload = {
        "asset": "BTC",
        "run_date": date(2026, 1, 10),
        "analysis_date": date(2026, 1, 10) if historical else None,
        "catalog": {},
        "streams": [
            stream | {"bar_state": "realtime_confirmed" if historical else "historical_confirmed"}
        ],
    }
    with pytest.raises(ValidationError, match="run bar state"):
        model.model_validate(payload)
    expected = "historical_confirmed" if historical else "realtime_confirmed"
    evidence = model.model_validate(payload | {"streams": [stream | {"bar_state": expected}]})
    assert evidence.streams[0].bar_state == expected


@pytest.mark.parametrize("state", ["open", "forming", "failed", None])
def test_stream_rejects_unconfirmed_bar_state(stream_payload, state):
    with pytest.raises(ValidationError):
        PatternStreamEvidence.model_validate(stream_payload | {"bar_state": state})


@pytest.mark.parametrize(
    "patch",
    [
        {"error_type": ""},
        {"error_type": "x" * 129},
        {"error_type": "ValueError: secret exception detail"},
        {"detail": "secret"},
        {"message": "secret"},
        {"exception": "secret"},
        {"pattern_id": "chart.fake"},
    ],
)
def test_scan_error_rejects_invalid_identifiers_and_exception_details(patch):
    with pytest.raises(ValidationError):
        PatternScanError.model_validate({"pattern_id": IDS[1], "error_type": "ValueError"} | patch)


@pytest.mark.parametrize(
    "errors",
    [
        [IDS[60]],
        [{"pattern_id": IDS[59], "error_type": "ValueError"}],
        [{"pattern_id": IDS[60], "error_type": "ValueError"}] * 2,
        [{"pattern_id": IDS[60], "error_type": "ValueError", "detail": "secret"}],
    ],
)
def test_typed_error_partition_rejects_strings_overlap_duplicates_and_details(errors):
    with pytest.raises(ValidationError):
        PatternScanCoverage.model_validate(
            {"scanned_absent": IDS[:60], "error": errors}, context={"scanner_ids": IDS}
        )


def test_typed_execution_error_survives_evidence_and_summary(stream_payload):
    coverage = {
        "detected": IDS[:1],
        "scanned_absent": IDS[1:60],
        "error": [{"pattern_id": IDS[60], "error_type": "ValueError"}],
    }
    evidence = CryptoPatternEvidence.model_validate(
        {
            "asset": "BTC",
            "run_date": date(2026, 1, 10),
            "catalog": {},
            "streams": [stream_payload | {"status": "execution_error", "scan_coverage": coverage}],
        },
        context={"scanner_ids": IDS},
    )
    summary = CryptoPatternSummary.model_validate_json(evidence.summary().model_dump_json())
    assert summary.streams[0].scan_coverage.error == (
        PatternScanError(pattern_id=IDS[60], error_type="ValueError"),
    )


@pytest.mark.parametrize("field", ["detector_errors", "error", "error_detail"])
def test_stream_rejects_string_error_fields(stream_payload, field):
    with pytest.raises(ValidationError, match="Extra inputs"):
        PatternStreamEvidence.model_validate(stream_payload | {field: ["secret message"]})


@pytest.mark.parametrize("model", [PatternStreamEvidence, PatternStreamSummary])
@pytest.mark.parametrize(
    "status,coverage",
    [
        (
            "ok",
            {
                "detected": IDS[:1],
                "scanned_absent": IDS[1:60],
                "error": [{"pattern_id": IDS[60], "error_type": "ValueError"}],
            },
        ),
        ("execution_error", {"detected": IDS[:1], "scanned_absent": IDS[1:]}),
    ],
)
def test_summary_and_evidence_require_errors_only_for_execution_error(
    stream_payload, model, status, coverage
):
    payload = stream_payload | {"status": status, "scan_coverage": coverage}
    if model is PatternStreamSummary:
        payload["latest_events"] = payload.pop("events")
        payload["event_count"] = 1
    with pytest.raises(ValidationError):
        model.model_validate(payload)
