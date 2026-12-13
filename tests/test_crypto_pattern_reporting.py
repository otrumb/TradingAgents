import json
import re
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from tradingagents.crypto_pattern_report import validate_patterns
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_pattern_catalog_v2 import load_pattern_catalog_v2
from tradingagents.dataflows.crypto_pattern_models import CryptoPatternEvidence
from tradingagents.dataflows.crypto_pattern_semantics import load_pattern_semantics
from tradingagents.portfolio import PortfolioContext
from tradingagents.report_decision import decision_summary, observed_sources
from tradingagents.reporting import write_report_tree
from tradingagents.spot_decision import calculate_spot_allocation

NOW = datetime(2026, 1, 10, tzinfo=UTC)
IDS = tuple(
    entry.id for entry in load_pattern_catalog_v2().entries if entry.implementation == "talib"
)


@pytest.fixture
def evidence() -> CryptoPatternEvidence:
    return CryptoPatternEvidence.model_validate(
        {
            "asset": "BTC",
            "run_date": NOW.date(),
            "analysis_date": "2026-01-10",
            "catalog": {},
            "streams": [
                {
                    "asset": "BTC",
                    "market": "spot",
                    "timeframe": "1d",
                    "status": "ok",
                    "bar_state": "historical_confirmed",
                    "scan_coverage": {"detected": IDS[:1], "scanned_absent": IDS[1:]},
                    "chart_coverage": {
                        "scanned_absent": ("chart.double_bottom", "chart.double_top")
                    },
                    "bar_count": 30,
                    "required_bars": 20,
                    "first_bar_at": NOW - timedelta(days=30),
                    "last_bar_at": NOW,
                    "provenance": {
                        "source": "binance",
                        "endpoint": "/api/v3/klines",
                        "retrieved_at": NOW,
                        "runner_version": "1",
                        "dependency_version": "0.8.4",
                        "catalog_digest": "sha256:fixture",
                        "semantics_registry_version": "fixture",
                        "semantics_registry_digest": "fixture",
                        "chart_detector_version": "native-double-turn-v1",
                    },
                    "events": [
                        {
                            "asset": "BTC",
                            "market": "spot",
                            "timeframe": "1d",
                            "pattern_id": IDS[0],
                            "event_type": "talib",
                            "output_encoding": "bull_bear_sign",
                            "directional_semantics": "directional",
                            "status": "confirmed",
                            "raw_signal": 17,
                            "direction": "bullish",
                            "confirmation_at": NOW,
                            "signal_at": NOW,
                            "observable_at": NOW,
                        }
                    ],
                }
            ],
        }
    )


def state_for(evidence: CryptoPatternEvidence) -> dict[str, str]:
    return {
        "company_of_interest": "BTC-USD",
        "asset_type": "crypto",
        "trade_date": "2026-01-10",
        "crypto_pattern_evidence": evidence.model_dump_json(),
        "crypto_pattern_report": evidence.summary().model_dump_json(),
    }


def test_sidecar_roundtrip_and_stale_removal(evidence, tmp_path):
    state = state_for(evidence)
    write_report_tree(state, "BTC-USD", tmp_path)
    sidecar = tmp_path / "evidence/crypto_patterns.json"
    saved = sidecar.read_text(encoding="utf-8")
    assert CryptoPatternEvidence.model_validate_json(saved) == evidence
    assert saved == json.dumps(
        json.loads(state["crypto_pattern_evidence"]), sort_keys=True, indent=2
    )

    write_report_tree({}, "BTC-USD", tmp_path)
    assert not sidecar.exists()
    assert not (tmp_path / "6_patterns/patterns.md").exists()
    assert "Classic Pattern Evidence" not in (tmp_path / "complete_report.html").read_text()


@pytest.mark.parametrize("field", ["crypto_pattern_evidence", "crypto_pattern_report"])
@pytest.mark.parametrize("raw", ["{", '{"unexpected":1}', "null", "", None])
def test_malformed_or_unpaired_state_rejected(evidence, tmp_path, field, raw):
    state = state_for(evidence) | {field: raw}
    with pytest.raises((ValidationError, ContextContractError)):
        write_report_tree(state, "BTC-USD", tmp_path)
    assert not (tmp_path / "complete_report.md").exists()


@pytest.mark.parametrize(
    "patch",
    [
        {"asset_type": "stock"},
        {"company_of_interest": "ETH-USD"},
        {"trade_date": "2026-01-11"},
    ],
)
def test_wrong_run_rejected(evidence, tmp_path, patch):
    with pytest.raises(ContextContractError):
        write_report_tree(state_for(evidence) | patch, "BTC-USD", tmp_path)


def test_valid_but_mismatched_summary_rejected(evidence, tmp_path):
    summary = evidence.summary().model_dump(mode="json")
    summary["streams"][0]["bar_count"] = 31
    state = state_for(evidence) | {"crypto_pattern_report": json.dumps(summary)}
    with pytest.raises(ContextContractError, match="consistency"):
        write_report_tree(state, "BTC-USD", tmp_path)


@pytest.mark.parametrize("boundary", ["both", "compact"])
@pytest.mark.parametrize("group", ["detected", "scanned_absent", "error"])
def test_report_rejects_61_unknown_scanner_ids(evidence, boundary, group):
    raw = evidence.model_dump()
    row = raw["streams"][0]
    row["events"] = (
        [event_for(row["events"][0], pattern_id) for pattern_id in IDS]
        if group == "detected"
        else []
    )
    row["status"] = "execution_error" if group == "error" else "ok"
    row["scan_coverage"] = {
        group: (
            [{"pattern_id": pattern_id, "error_type": "ValueError"} for pattern_id in IDS]
            if group == "error"
            else IDS
        )
    }
    state = state_for(CryptoPatternEvidence.model_validate(raw))
    fields = (
        ("crypto_pattern_evidence", "crypto_pattern_report")
        if boundary == "both"
        else ("crypto_pattern_report",)
    )
    for field in fields:
        for index, pattern_id in enumerate(IDS):
            state[field] = state[field].replace(f'"{pattern_id}"', f'"candles.Fake{index:02d}"')

    with pytest.raises(ValidationError, match="pattern coverage scanner IDs"):
        validate_patterns(state)


def test_latest_only_compact_section_and_unchanged_decision(evidence, tmp_path):
    raw = evidence.model_dump()
    older = raw["streams"][0]["events"][0] | {
        "confirmation_at": NOW - timedelta(days=1),
        "signal_at": NOW - timedelta(days=1),
    }
    raw["streams"][0]["events"] += (older,)
    expanded = CryptoPatternEvidence.model_validate(raw)
    state = state_for(expanded)
    state["spot_allocation_data"] = calculate_spot_allocation(
        PortfolioContext(), "BTC-USD"
    ).model_dump_json()
    baseline_state = {k: v for k, v in state.items() if not k.startswith("crypto_pattern")}
    baseline = decision_summary(baseline_state)
    baseline_dir = tmp_path / "baseline"
    write_report_tree(baseline_state, "BTC-USD", baseline_dir)

    path = write_report_tree(state, "BTC-USD", tmp_path)
    section = (tmp_path / "6_patterns/patterns.md").read_text()
    assert decision_summary(state) == baseline
    assert (tmp_path / "0_summary/decision.md").read_text() == (
        baseline_dir / "0_summary/decision.md"
    ).read_text()
    assert section.count("- Pattern ") == 1
    assert (
        "136 total; 61 TA-Lib candlestick patterns scannable; 75 chart patterns taxonomy-only"
        in section
    )
    assert "detected 1; absent 60; errors 0 (61 scannable)" in section
    assert "Bar lifecycle: historical_confirmed" in section
    assert f"{IDS[0]}; direction bullish; raw signal 17" in section
    assert f"signal {NOW}" in section and f"observable {NOW}" in section
    assert "Evidence only" in section and "Missing conditions: none" in section
    assert not re.search(
        r"\b(buy|sell|hold|order|forecast|probability|score|rating|portfolio|journal)\b",
        section,
        re.I,
    )
    for forbidden in ('"events"', '"latest_events"', '"candles"', '"open"', '"close"'):
        assert forbidden not in path.read_text()
        assert forbidden not in (tmp_path / "complete_report.html").read_text()


@pytest.mark.parametrize(
    "status",
    [
        "unavailable",
        "insufficient_history",
        "missing_bars",
        "execution_error",
    ],
)
def test_failures_exposed_without_exception_payload(evidence, tmp_path, status):
    raw = evidence.model_dump()
    row = raw["streams"][0]
    row.update(status=status, events=(), bar_count=0, first_bar_at=None, last_bar_at=None)
    row["scan_coverage"] = None
    row["chart_coverage"] = None
    if status == "execution_error":
        row["chart_coverage"] = {"scanned_absent": ("chart.double_bottom", "chart.double_top")}
        row["scan_coverage"] = {
            "scanned_absent": IDS[:60],
            "error": [{"pattern_id": IDS[60], "error_type": "ValueError"}],
        }
    if status == "unavailable":
        row["failure"] = {"kind": "transport", "detail": "SECRET " * 1000}
    state = state_for(CryptoPatternEvidence.model_validate(raw))

    write_report_tree(state, "BTC-USD", tmp_path)
    section = (tmp_path / "6_patterns/patterns.md").read_text()
    assert f"Status: {status}" in section
    assert "No certified latest-bar pattern evidence" in section
    if status == "execution_error":
        assert "detected 0; absent 60; errors 1 (61 scannable)" in section
        assert "Detector errors: ValueError: 1" in section
    else:
        assert "Scan coverage: not scanned" in section
    assert "SECRET" not in section
    assert len(section) < 1800
    assert observed_sources(state) == ""


def test_bounded_event_count_and_provenance(evidence, tmp_path):
    raw = evidence.model_dump()
    row = raw["streams"][0]
    row["events"] = [event_for(row["events"][0], pattern_id) for pattern_id in IDS]
    row["scan_coverage"] = {"detected": IDS}
    row["provenance"]["endpoint"] = "<script>\n" * 1000
    write_report_tree(state_for(CryptoPatternEvidence.model_validate(raw)), "BTC-USD", tmp_path)
    section = (tmp_path / "6_patterns/patterns.md").read_text()
    assert section.count("- Pattern ") == 18
    assert "Additional latest events omitted: 43" in section
    assert len(section) < 7000
    assert "<script>" not in section


@pytest.mark.parametrize(
    "source,market,expected",
    [
        ("binance", "spot", "Binance Spot"),
        ("binance", "perpetual", "Binance USD-M"),
        ("deribit", "perpetual", ""),
    ],
)
def test_observed_source_uses_validated_provenance(evidence, tmp_path, source, market, expected):
    raw = evidence.model_dump()
    row = raw["streams"][0]
    row["market"] = market
    row["events"] = ()
    row["scan_coverage"] = {"scanned_absent": IDS}
    row["provenance"]["source"] = source
    state = state_for(CryptoPatternEvidence.model_validate(raw))
    write_report_tree(state, "BTC-USD", tmp_path)
    assert observed_sources(state) == expected
    for name in ("complete_report.md", "complete_report.html"):
        text = (tmp_path / name).read_text()
        assert ("Observed evidence" in text) == bool(expected)
        if expected:
            assert expected in text


def test_markdown_html_deterministic_with_fixed_clock(evidence, tmp_path, monkeypatch):
    monkeypatch.setattr("tradingagents.reporting.datetime", type("Clock", (), {"now": lambda: NOW}))
    monkeypatch.setattr(
        "tradingagents.report_html.datetime", type("Clock", (), {"now": lambda: NOW})
    )
    state = state_for(evidence)
    write_report_tree(state, "BTC-USD", tmp_path)
    before = {
        name: (tmp_path / name).read_bytes()
        for name in ("complete_report.md", "complete_report.html")
    }
    write_report_tree(state, "BTC-USD", tmp_path)
    assert before == {name: (tmp_path / name).read_bytes() for name in before}
    assert b"Classic Pattern Evidence" in before["complete_report.html"]


def test_historical_events_do_not_claim_latest_bar_evidence(evidence, tmp_path):
    raw = evidence.model_dump()
    raw["streams"][0]["events"][0].update(
        confirmation_at=NOW - timedelta(days=1), signal_at=NOW - timedelta(days=1)
    )
    write_report_tree(state_for(CryptoPatternEvidence.model_validate(raw)), "BTC-USD", tmp_path)
    section = (tmp_path / "6_patterns/patterns.md").read_text()
    assert "No certified latest-bar pattern evidence" in section
    assert "- Pattern " not in section


def event_for(template, pattern_id):
    semantics = load_pattern_semantics().by_function[pattern_id.removeprefix("candles.")]
    return template | {
        "pattern_id": pattern_id,
        "output_encoding": semantics.output_encoding,
        "directional_semantics": semantics.directional_semantics,
        "direction": "bullish" if semantics.directional_semantics == "directional" else None,
    }
