from datetime import UTC

import pytest

from tests.test_report_futures_mark import _context, _snapshot, _state
from tradingagents.report_composition import structured_parts
from tradingagents.report_futures_scenarios import scenario_heading
from tradingagents.report_language import ReportLanguage


@pytest.mark.parametrize(
    ("language", "cutoff_display"),
    [("en", "2024-05-01 01:20 UTC"), ("vi", "2024-05-01 08:20 ICT")],
)
def test_futures_headline_uses_compact_cutoff_and_keeps_exact_timing_in_detail(
    language: ReportLanguage, cutoff_display: str
) -> None:
    source = _snapshot("BTC")
    assert source.cutoff is not None
    state = _state(source, None)

    summary = structured_parts(state, language)[0][2][0][2]

    headline = next(line for line in summary.splitlines() if line.startswith("- Futures Watch:"))
    exact_cutoff = source.cutoff.astimezone(UTC).isoformat()
    assert headline.startswith("- Futures Watch: wait;")
    assert cutoff_display in headline and exact_cutoff not in headline
    assert exact_cutoff in summary.split(headline, 1)[1]


@pytest.mark.parametrize("language", ["en", "vi"])
def test_compact_observation_leaves_full_mark_quote_and_provenance_in_scenario_detail(
    language: ReportLanguage,
) -> None:
    source = _snapshot("BTC")
    context = _context(source)
    state = _state(source, context)
    mark = context.snapshots[0].metrics[0]
    assert mark.observed_at is not None
    stamp = mark.observed_at.astimezone(UTC).isoformat()

    summary = structured_parts(state, language)[0][2][0][2]

    detail = summary.split(scenario_heading(language), 1)[1]
    assert summary.count(stamp) == 1
    assert stamp in detail and "46374.60 USDT" in detail and "/fapi/v1/premiumIndex" in detail
