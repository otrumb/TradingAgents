from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest
import talib
from pydantic import TypeAdapter, ValidationError

from tests.double_turn_fixtures import FLAT, TOP, inputs, reflect
from tradingagents.dataflows import crypto_chart_runtime
from tradingagents.dataflows.crypto_chart_models import CHART_IDS, ChartPatternEvent
from tradingagents.dataflows.crypto_double_turn import detect_double_turns
from tradingagents.dataflows.crypto_pattern_events import PatternEvidenceEvent
from tradingagents.dataflows.crypto_pattern_models import CryptoPatternEvidence, PatternStreamKey
from tradingagents.dataflows.crypto_pattern_runtime import ClosedPatternStream, evaluate_stream
from tradingagents.dataflows.crypto_pattern_semantics import load_pattern_semantics


def chart_stream(rows):
    data = inputs((FLAT,) * 147 + rows)
    return ClosedPatternStream(
        PatternStreamKey(asset="BTC", market="perpetual", timeframe="1d"),
        data.candles,
        data.as_of,
        "/fapi/v1/klines",
    )


@pytest.mark.parametrize("rows", [TOP, reflect(TOP)])
def test_family_selection_preserves_combined_detector_output(rows):
    data = inputs(rows)
    combined = detect_double_turns(data).events
    for family in CHART_IDS:
        assert detect_double_turns(data, kind=family).events == tuple(
            event for event in combined if event.geometry.kind == family
        )


@pytest.mark.parametrize(
    "name,raw,direction",
    [
        ("CDLDOJI", 100, None),
        ("CDLSPINNINGTOP", -100, None),
        ("CDLSPINNINGTOP", 100, None),
        ("CDLENGULFING", -80, "bearish"),
        ("CDLENGULFING", 100, "bullish"),
    ],
)
def test_runtime_uses_reviewed_semantics_and_retains_raw_integer(monkeypatch, name, raw, direction):
    monkeypatch.setattr(talib, name, lambda *args: np.full(len(args[0]), raw, dtype=np.int32))
    result = evaluate_stream(chart_stream(TOP))
    event = next(event for event in result.events if event.pattern_id == f"candles.{name}")
    assert event.raw_signal == raw and event.direction == direction
    reviewed = load_pattern_semantics().by_function[name]
    assert (event.output_encoding, event.directional_semantics) == (
        reviewed.output_encoding,
        reviewed.directional_semantics,
    )


def test_v4_roundtrip_keeps_causal_lifecycle_and_separate_61_plus_2_coverage():
    stream = evaluate_stream(chart_stream(TOP + (("89", "90", "88", "89"),)))
    charts = [event for event in stream.events if event.event_type == "chart"]
    assert [(event.pattern_id, event.status, event.reason) for event in charts] == [
        ("chart.double_top", "forming", "formed"),
        ("chart.double_top", "confirmed", "crossing"),
    ]
    assert charts[0].formed_at < charts[1].confirmation_at == charts[1].signal_at
    assert len(stream.scan_coverage.detected + stream.scan_coverage.scanned_absent) == 61
    assert stream.chart_coverage.detected == ("chart.double_top",)
    assert stream.chart_coverage.scanned_absent == ("chart.double_bottom",)
    evidence = CryptoPatternEvidence(
        asset="BTC", run_date=stream.provenance.retrieved_at.date(), catalog={}, streams=(stream,)
    )
    restored = CryptoPatternEvidence.model_validate_json(evidence.model_dump_json())
    assert restored == evidence and restored.schema_version == "4"
    assert restored.summary().streams[0].latest_events[-1] == charts[-1]
    assert stream.provenance.runner_version == "classic-finalized-v4"
    assert (
        stream.provenance.semantics_registry_digest == "sha256:" + load_pattern_semantics().digest
    )


@pytest.mark.parametrize(
    "field", ["raw_signal", "direction", "action", "probability", "target", "order", "size"]
)
def test_chart_contract_forbids_talib_and_decision_fields(field):
    event = next(e for e in evaluate_stream(chart_stream(TOP)).events if e.event_type == "chart")
    with pytest.raises(ValidationError, match="Extra inputs"):
        ChartPatternEvent.model_validate(event.model_dump() | {field: 100})


@pytest.mark.parametrize(
    "patch",
    [
        {"reason": "crossing"},
        {"confirmation_at": "2024-06-01T00:00:00Z"},
        {"first_index": 159},
        {"neckline": 101},
        {"event_type": "talib"},
    ],
)
def test_chart_union_rejects_noncausal_geometry_and_wrong_discriminator(patch):
    event = next(e for e in evaluate_stream(chart_stream(TOP)).events if e.event_type == "chart")
    with pytest.raises(ValidationError):
        TypeAdapter(PatternEvidenceEvent).validate_python(event.model_dump() | patch)


@pytest.mark.parametrize("broken", CHART_IDS)
def test_chart_family_failure_preserves_sibling_and_talib_evidence(monkeypatch, broken):
    detector = crypto_chart_runtime.detect_double_turns

    def selective(data, *, kind):
        if kind == broken:
            raise RuntimeError("SECRET")
        return detector(data, kind=kind)

    monkeypatch.setattr(crypto_chart_runtime, "detect_double_turns", selective)
    stream = evaluate_stream(chart_stream(TOP))
    assert stream.status == "execution_error"
    assert [(e.pattern_id, e.error_type) for e in stream.chart_coverage.error] == [
        (broken, "RuntimeError")
    ]
    assert len(stream.scan_coverage.detected + stream.scan_coverage.scanned_absent) == 61
    if broken == "chart.double_bottom":
        assert stream.chart_coverage.detected == ("chart.double_top",)
    else:
        assert stream.chart_coverage.scanned_absent == ("chart.double_bottom",)
    assert "SECRET" not in stream.model_dump_json()


def test_runtime_chart_prefix_unchanged_by_future_suffix():
    prefix = chart_stream(TOP)
    before = evaluate_stream(prefix)
    future = chart_stream(TOP + (("89", "90", "88", "89"),))
    after = evaluate_stream(future)
    expected = tuple(e for e in before.events if e.event_type == "chart")
    retained = tuple(
        e.model_copy(update={"observable_at": prefix.observed_at})
        for e in after.events
        if e.event_type == "chart" and e.signal_at <= prefix.candles[-1].close_time
    )
    assert retained == expected
    assert (
        evaluate_stream(
            replace(prefix, observed_at=prefix.observed_at + timedelta(days=10))
        ).chart_coverage
        == before.chart_coverage
    )


def test_full_evidence_rejects_terminal_without_formation():
    stream = evaluate_stream(chart_stream(TOP + (("89", "90", "88", "89"),)))
    payload = {
        "asset": "BTC",
        "run_date": stream.provenance.retrieved_at.date(),
        "catalog": {},
        "streams": [
            stream.model_dump()
            | {"events": tuple(event for event in stream.events if event.status != "forming")}
        ],
    }
    with pytest.raises(ValidationError, match="terminal without matching formation"):
        CryptoPatternEvidence.model_validate(payload)


@pytest.mark.parametrize(
    "patch",
    [
        {
            "output_encoding": "bull_bear_sign",
            "directional_semantics": "directional",
            "direction": "bullish",
        },
        {"direction": "bullish"},
        {"direction": "bearish"},
    ],
)
def test_doji_contract_rejects_forged_semantics_or_direction(monkeypatch, patch):
    monkeypatch.setattr(talib, "CDLDOJI", lambda *args: np.full(len(args[0]), 100, dtype=np.int32))
    event = next(
        e for e in evaluate_stream(chart_stream(TOP)).events if e.pattern_id == "candles.CDLDOJI"
    )
    with pytest.raises(ValidationError):
        TypeAdapter(PatternEvidenceEvent).validate_python(event.model_dump() | patch)
