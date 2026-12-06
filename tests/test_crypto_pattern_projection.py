from datetime import timedelta

import pytest

from tests.double_turn_fixtures import FLAT, TOP
from tests.test_crypto_pattern_schema4 import chart_stream
from tradingagents.crypto_pattern_report import render_patterns
from tradingagents.dataflows.crypto_pattern_models import CryptoPatternEvidence, PatternEvent
from tradingagents.dataflows.crypto_pattern_runtime import evaluate_stream


@pytest.mark.parametrize("terminal", [False, True])
def test_report_keeps_earlier_chart_state_but_suppresses_old_talib(terminal):
    suffix = (("89", "90", "88", "89"),) if terminal else ()
    stream = evaluate_stream(chart_stream(TOP + suffix + (FLAT,) * 2))
    chart_events = tuple(e for e in stream.events if e.event_type == "chart")
    stamp = chart_events[0].signal_at
    old = PatternEvent(
        asset="BTC",
        market="perpetual",
        timeframe="1d",
        pattern_id="candles.CDLENGULFING",
        output_encoding="bull_bear_sign",
        directional_semantics="directional",
        raw_signal=100,
        direction="bullish",
        signal_at=stamp,
        confirmation_at=stamp,
        observable_at=stream.provenance.retrieved_at,
    )
    raw = stream.model_dump() | {
        "events": (*chart_events, old),
        "scan_coverage": {
            "detected": (old.pattern_id,),
            "scanned_absent": tuple(
                sorted(
                    set(stream.scan_coverage.detected + stream.scan_coverage.scanned_absent)
                    - {old.pattern_id}
                )
            ),
        },
    }
    evidence = CryptoPatternEvidence.model_validate(
        {
            "asset": "BTC",
            "run_date": stream.provenance.retrieved_at.date(),
            "catalog": {},
            "streams": (raw,),
        }
    )
    summary = evidence.summary()
    selected = next(e for e in summary.streams[0].latest_events if e.event_type == "chart")
    assert selected == chart_events[-1] and selected.signal_at < stream.last_bar_at
    report = render_patterns(summary)
    line = next(
        line for line in report.splitlines() if line.startswith("- Pattern chart.double&#95;top;")
    )
    assert f"status {'confirmed' if terminal else 'forming'};" in line
    assert f"first {selected.first_at}" in line and f"second {selected.second_at}" in line
    assert f"formed {selected.formed_at}" in line
    assert f"confirmation {selected.confirmation_at if terminal else 'not_applicable'}" in line
    assert "- Pattern candles.CDLENGULFING;" not in report
    assert not any(word in line for word in ("target", "action", "probability", "order"))


def test_summary_selects_newest_candidate_before_latest_transition_time():
    stream = evaluate_stream(chart_stream(TOP + (FLAT,) * 10))
    first = next(e for e in stream.events if e.event_type == "chart")
    second = type(first).model_validate(
        first.model_dump()
        | {
            name: getattr(first, name) + timedelta(days=2)
            for name in ("first_at", "second_at", "neckline_at", "formed_at", "signal_at")
        }
        | {
            name: getattr(first, name) + 2
            for name in ("first_index", "second_index", "neckline_index")
        }
    )
    terminal = type(first).model_validate(
        first.model_dump()
        | {
            "status": "invalidated",
            "reason": "superseded",
            "signal_at": first.signal_at + timedelta(days=3),
        }
    )
    raw = stream.model_dump() | {
        "events": (first, second, terminal),
        "scan_coverage": {
            "scanned_absent": tuple(
                sorted(stream.scan_coverage.detected + stream.scan_coverage.scanned_absent)
            )
        },
    }
    evidence = CryptoPatternEvidence.model_validate(
        {
            "asset": "BTC",
            "run_date": stream.provenance.retrieved_at.date(),
            "catalog": {},
            "streams": (raw,),
        }
    )
    assert evidence.summary().streams[0].latest_events == (second,)


@pytest.mark.parametrize(
    "name,encoding,semantics",
    [
        ("CDLDOJI", "boolean_presence", "non_directional"),
        ("CDLDRAGONFLYDOJI", "boolean_presence", "context_dependent"),
    ],
)
def test_report_exposes_reviewed_semantics_without_direction(name, encoding, semantics):
    stream = evaluate_stream(chart_stream(TOP))
    stamp = stream.last_bar_at
    event = PatternEvent(
        asset="BTC",
        market="perpetual",
        timeframe="1d",
        pattern_id=f"candles.{name}",
        output_encoding=encoding,
        directional_semantics=semantics,
        raw_signal=100,
        direction=None,
        signal_at=stamp,
        confirmation_at=stamp,
        observable_at=stream.provenance.retrieved_at,
    )
    ids = set(stream.scan_coverage.detected + stream.scan_coverage.scanned_absent)
    raw = stream.model_dump() | {
        "events": (event,),
        "scan_coverage": {
            "detected": (event.pattern_id,),
            "scanned_absent": tuple(sorted(ids - {event.pattern_id})),
        },
        "chart_coverage": {"scanned_absent": ("chart.double_bottom", "chart.double_top")},
    }
    evidence = CryptoPatternEvidence.model_validate(
        {
            "asset": "BTC",
            "run_date": stamp.date(),
            "catalog": {},
            "streams": (raw,),
        }
    )
    line = next(
        line
        for line in render_patterns(evidence.summary()).splitlines()
        if line.startswith("- Pattern ")
    )
    assert f"output_encoding {encoding};" in line
    assert f"directional_semantics {semantics};" in line
    assert "direction not_applicable;" in line and "raw signal 100;" in line
    assert "bullish" not in line and "None" not in line
