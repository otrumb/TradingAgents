from copy import deepcopy
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from tests.test_futures_outlook import snapshot
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.memory import TradingMemoryLog
from tradingagents.report_delta import ReportSnapshot, WatchDetails
from tradingagents.report_language import ReportLanguage
from tradingagents.report_measurements import report_context
from tradingagents.report_runs import ReportRunMetadata
from tradingagents.reporting import write_report_tree


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("asset", ["BTC", "ETH"])
@pytest.mark.parametrize("baseline", ["journal", "saved report", "unavailable"])
def test_top_summary_explains_conflict_and_selected_baseline(
    tmp_path: Path, language: ReportLanguage, asset: str, baseline: str
) -> None:
    short, long = snapshot(wait=False), snapshot(direction=1, wait=False)
    source = short.model_copy(
        update={
            "asset": asset,
            "symbol": f"{asset}USDT",
            "series": (short.series[0], long.series[1], short.series[2]),
        }
    )
    watch = evaluate_watch(source)
    assert (watch.action, watch.bias, watch.setup, watch.reasons) == (
        "wait",
        "short",
        "long",
        ("timeframe_conflict",),
    )
    state = {
        "asset_type": "crypto",
        "company_of_interest": f"{asset}USDT",
        "trade_date": "2026-12-12",
        "final_rating": "Hold",
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": watch.model_dump_json(),
    }
    previous = ReportSnapshot(
        ticker=f"{asset}USDT",
        trade_date=date(2026, 12, 11),
        rating="Buy",
        watch_action="consider_short",
        watch_details=WatchDetails.from_decision(evaluate_watch(short)),
    )
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    if baseline != "unavailable":
        journal.store_decision(
            f"{asset}USDT",
            "2026-12-11",
            "Rating: Buy",
            extensions={"report_snapshot": previous.model_dump(mode="json")},
        )
    prior = (
        ReportRunMetadata(
            schema_version=1,
            ticker=f"{asset}USDT",
            trade_date=previous.trade_date,
            created_at=datetime(2026, 12, 11, 15, tzinfo=UTC),
            snapshot=previous,
        )
        if baseline == "saved report"
        else None
    )
    context = report_context(journal, state, prior_run=prior)
    before = deepcopy(state)

    write_report_tree(
        state,
        f"{asset}USDT",
        tmp_path / "report",
        html=False,
        settings={"output_language": "Vietnamese" if language == "vi" else "English"},
        report_context=context,
    )

    text = (tmp_path / "report/0_summary/decision.md").read_text(encoding="utf-8")
    explanation = next(line for line in text.splitlines() if "WAIT:" in line)
    assert "1d short" in explanation and "4h long" in explanation
    assert ("chưa đồng thuận" if language == "vi" else "not aligned") in explanation
    assert ("đủ điều kiện" if language == "vi" else "eligible") in explanation.lower()
    baseline_line = next(
        line
        for line in text.splitlines()
        if line.startswith("- Mốc so sánh:" if language == "vi" else "- Comparison baseline:")
    )
    if baseline == "unavailable":
        assert "unavailable" in baseline_line
        assert "2026-12-11" not in baseline_line
    else:
        assert (
            "nhật ký"
            if baseline == "journal" and language == "vi"
            else "báo cáo đã lưu"
            if language == "vi"
            else baseline
        ) in baseline_line
        assert "2026-12-11" in baseline_line
        assert ("15:00:00+00:00 (UTC)" in baseline_line) == (baseline == "saved report")
        assert "Buy" in text and "Hold" in text
        assert "4h: short -> long" in text
    assert ("Nhịp quan sát" if language == "vi" else "Observation cadence") in text
    assert state == before
