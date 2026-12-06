import json

import pytest
from pydantic import ValidationError

from tradingagents.crypto_pattern_report import validate_patterns
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_pattern_catalog_v2 import load_pattern_catalog_v2
from tradingagents.dataflows.crypto_pattern_legacy import LegacyPatternEvidence
from tradingagents.report_decision import decision_summary, observed_sources
from tradingagents.reporting import write_report_tree

LEGACY = """{ "schema_version": "2", "asset": "BTC", "analysis_date": "2026-01-10",
"catalog": {"catalog_version": "classic-crypto-v1", "total_count": 300,
"dispositions": [{"disposition": "available", "count": 6}]},
"streams": [{"events": [{"pattern_id": "chart.double_bottom", "status": "forming"}],
"detector_errors": ["SECRET exception message"]}] }
"""


def legacy_state() -> dict[str, str]:
    return {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "trade_date": "2026-01-10",
        "crypto_pattern_evidence": LEGACY,
    }


@pytest.mark.parametrize("with_summary", [False, True])
@pytest.mark.parametrize("language", ["English", "Vietnamese"])
@pytest.mark.parametrize("version", ["2", "3"])
def test_legacy_checkpoint_state_renders_without_rewriting_evidence(
    tmp_path, with_summary, language, version
):
    state = legacy_state()
    archive = LEGACY
    if version == "3":
        archive = LEGACY.replace('"2"', '"3"').replace("classic-crypto-v1", "classic-crypto-v2")
        state["crypto_pattern_evidence"] = archive
    if with_summary:
        state["crypto_pattern_report"] = json.dumps(json.loads(archive) | {"streams": []})
    baseline = decision_summary(
        {k: v for k, v in state.items() if not k.startswith("crypto_pattern")}
    )

    write_report_tree(state, "BTC-USD", tmp_path, settings={"output_language": language})

    assert (tmp_path / "evidence/crypto_patterns.json").read_bytes() == archive.encode("utf-8")
    assert isinstance(validate_patterns(state), LegacyPatternEvidence)
    assert decision_summary(state) == baseline
    assert observed_sources(state) == ""
    for name in ("6_patterns/patterns.md", "complete_report.md", "complete_report.html"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert f"legacy schema-v{version}" in text and "not rescanned" in text
        assert f"300 total (classic-crypto-v{int(version) - 1})" in text
        assert "61 TA-Lib" not in text and "SECRET" not in text
        assert "chart.double_bottom" not in text


@pytest.mark.parametrize(
    "patch",
    [
        {"trade_date": "2026-01-11"},
        {"company_of_interest": "ETH-USD"},
        {"asset_type": "stock"},
        {"crypto_pattern_report": "{"},
        {"crypto_pattern_report": json.dumps(json.loads(LEGACY) | {"schema_version": "3"})},
        {"crypto_pattern_report": json.dumps(json.loads(LEGACY) | {"asset": "ETH"})},
    ],
)
def test_legacy_wrong_run_or_malformed_summary_rejected_before_write(tmp_path, patch):
    with pytest.raises((ValidationError, ContextContractError)):
        write_report_tree(legacy_state() | patch, "BTC-USD", tmp_path)
    assert not (tmp_path / "complete_report.md").exists()


def test_reusing_legacy_report_directory_removes_stale_sidecar(tmp_path):
    write_report_tree(legacy_state(), "BTC-USD", tmp_path)
    write_report_tree({}, "AAPL", tmp_path)
    assert not (tmp_path / "evidence/crypto_patterns.json").exists()
    assert not (tmp_path / "6_patterns/patterns.md").exists()


@pytest.mark.parametrize("group", ["detected", "scanned_absent", "error"])
def test_v3_report_rejects_taxonomy_only_ids_in_scan_sets(tmp_path, group):
    ids = tuple(
        entry.id for entry in load_pattern_catalog_v2().entries if entry.implementation == "talib"
    )
    coverage = {"scanned_absent": list(ids)}
    if group == "scanned_absent":
        coverage[group][-1] = "chart.double_bottom"
    else:
        coverage["scanned_absent"].pop()
        coverage[group] = (
            [{"pattern_id": "chart.double_bottom", "error_type": "ValueError"}]
            if group == "error"
            else ["chart.double_bottom"]
        )
    raw = json.dumps(
        {
            "schema_version": "4",
            "asset": "BTC",
            "run_date": "2026-01-10",
            "catalog": {},
            "streams": [
                {
                    "asset": "BTC",
                    "market": "spot",
                    "timeframe": "1d",
                    "status": "execution_error",
                    "bar_state": "realtime_confirmed",
                    "bar_count": 0,
                    "required_bars": 1,
                    "scan_coverage": coverage,
                    "provenance": {
                        "endpoint": "/klines",
                        "retrieved_at": "2026-01-10T00:00:00Z",
                        "runner_version": "1",
                        "dependency_version": "0.8.4",
                        "catalog_digest": "fixture",
                    },
                }
            ],
        }
    )
    state = legacy_state() | {"crypto_pattern_evidence": raw, "crypto_pattern_report": raw}
    with pytest.raises(ValidationError, match="candles"):
        write_report_tree(state, "BTC-USD", tmp_path)
    assert not (tmp_path / "complete_report.md").exists()
