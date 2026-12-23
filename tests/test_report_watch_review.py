import json
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from typing import Literal, assert_never

import pytest

from tests.test_futures_outlook import payload, snapshot
from tests.test_report_explanation_clarity import btc_missing_setup
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.futures_outlook_models import unavailable_outlook
from tradingagents.report_language import ReportLanguage
from tradingagents.reporting import write_report_tree


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize(
    ("direction", "bias", "reason"),
    [(-1, "short", "timeframe_conflict"), (0, "neutral", "neutral_bias")],
)
def test_wait_leads_watch_even_with_long_setup_and_ai_leaning(
    tmp_path: Path, language: ReportLanguage, direction: int, bias: str, reason: str
) -> None:
    source = snapshot(direction=direction)
    long_setup = snapshot(direction=1, wait=False).series[1]
    source = source.model_copy(update={"series": (source.series[0], long_setup, source.series[2])})
    watch = evaluate_watch(source)
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": watch.model_dump_json(),
        "crypto_futures_outlook_data": json.dumps(payload(source, "long_leaning")),
    }

    write_report_tree(
        state,
        "BTC-USD",
        tmp_path,
        html=False,
        settings={"output_language": "Vietnamese" if language == "vi" else "English"},
    )

    summary = (tmp_path / "0_summary/decision.md").read_text(encoding="utf-8")
    heading = "Theo dõi Futures (Futures Watch)" if language == "vi" else "Futures Watch"
    watch_lines = summary.split(f"#### {heading}\n", 1)[1].splitlines()
    first = next(line for line in watch_lines if not line.startswith("- Thẩm quyền:"))
    no_entry = (
        "chưa có tín hiệu vào lệnh được xác nhận"
        if language == "vi"
        else "no validated entry signal"
    )
    assert first.startswith("- Futures Watch: wait;") and no_entry in first
    start = watch_lines.index(first)
    labels = (
        ("Xu hướng 1d", "Thiết lập/nhịp hồi 4h", "Kích hoạt 1h")
        if language == "vi"
        else ("1d trend", "4h setup/rebound", "1h trigger")
    )
    assert watch_lines[start + 1 : start + 4] == [
        f"- {label}: {signal}"
        for label, signal in zip(labels, (bias, "long", "neutral"), strict=True)
    ]
    status = "Trạng thái 1d/4h/1h" if language == "vi" else "Watch status (1d/4h/1h)"
    reasons = "Lý do chờ" if language == "vi" else "Watch reasons"
    assert f"- {status}: ok/ok/ok" in watch_lines
    assert f"- {reasons}: {reason}" in watch_lines
    assert "unscored" in first
    assert "long_leaning" not in summary
    assert "Saved Watch changes:" not in summary and "Thay đổi Watch đã lưu:" not in summary
    outlook = (tmp_path / "8_futures_outlook/outlook.md").read_text(encoding="utf-8")
    assert "reference-only" in outlook and "non-executable" in outlook
    ai_leaning = (
        "Thiên hướng AI tham khảo (Leaning): long_leaning"
        if language == "vi"
        else "AI reference leaning: long&#95;leaning"
    )
    assert f"- {ai_leaning}" in outlook.splitlines()


@pytest.mark.parametrize("language", ["vi", "en"])
@pytest.mark.parametrize("failed_outlook", [True, False])
def test_missing_setup_reviews_watch_at_4h_without_ai_review(
    tmp_path: Path, language: ReportLanguage, failed_outlook: bool
) -> None:
    source = btc_missing_setup()
    watch = evaluate_watch(source)
    assert (watch.action, watch.reasons, watch.statuses) == (
        "wait",
        ("missing_setup",),
        ("ok", "ok", "ok"),
    )
    outlook = unavailable_outlook(watch, "generation_failed")
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": watch.model_dump_json(),
    }
    if failed_outlook:
        state["crypto_futures_outlook_data"] = outlook.model_dump_json()
    before = deepcopy(state)

    write_report_tree(
        state,
        "BTC-USD",
        tmp_path,
        html=False,
        settings={"output_language": "Vietnamese" if language == "vi" else "English"},
    )

    text = (tmp_path / "0_summary/decision.md").read_text(encoding="utf-8")
    label = (
        "Lần xem xét thiết lập Watch theo quy tắc"
        if language == "vi"
        else "Rule-based Watch setup review"
    )
    review = next(line for line in text.splitlines() if line.startswith(f"- {label}:"))
    assert "next_4h_close" in review
    cadence_label = "Nhịp quan sát" if language == "vi" else "Observation cadence"
    cadence = next(line for line in text.splitlines() if line.startswith(f"- {cadence_label}:"))
    assert "next_1h_close" in cadence
    if language == "vi":
        assert "- Lần xem xét kịch bản: chưa có dữ liệu (unavailable)" in text
    if failed_outlook:
        outlook_text = (tmp_path / "8_futures_outlook/outlook.md").read_text(encoding="utf-8")
        ai_label = "Lần xem xét tiếp theo" if language == "vi" else "Next review point"
        ai_review = next(
            line for line in outlook_text.splitlines() if line.startswith(f"- {ai_label}:")
        )
        assert "unavailable" in ai_review and "next_4h_close" not in ai_review
        assert json.loads(
            (tmp_path / "evidence/crypto_futures_outlook.json").read_text()
        ) == outlook.model_dump(mode="json")
    assert state == before


@pytest.mark.parametrize("language", ["vi", "en"])
@pytest.mark.parametrize(
    "case",
    [
        "absent",
        "unavailable",
        "insufficient_history",
        "stale",
        "missing_trigger",
        "timeframe_conflict",
        "neutral_bias",
        "actionable",
    ],
)
def test_ineligible_watch_has_no_rule_based_setup_review(
    tmp_path: Path,
    language: ReportLanguage,
    case: Literal[
        "absent",
        "unavailable",
        "insufficient_history",
        "stale",
        "missing_trigger",
        "timeframe_conflict",
        "neutral_bias",
        "actionable",
    ],
) -> None:
    source = btc_missing_setup()
    match case:
        case "absent":
            pass
        case "unavailable" | "insufficient_history":
            four = source.series[1].model_copy(
                update={"candles": source.series[1].candles[: 0 if case == "unavailable" else 1]}
            )
            source = source.model_copy(
                update={"series": (source.series[0], four, source.series[2])}
            )
        case "stale":
            assert source.cutoff is not None
            cutoff = source.cutoff + timedelta(days=3)
            source = source.model_copy(
                update={"cutoff": cutoff, "as_of": cutoff, "observable_at": cutoff}
            )
        case "missing_trigger":
            source = snapshot()
        case "timeframe_conflict":
            long = snapshot(direction=1, wait=False)
            source = source.model_copy(
                update={"series": (source.series[0], long.series[1], source.series[2])}
            )
        case "neutral_bias":
            source = snapshot(direction=0)
        case "actionable":
            source = snapshot(wait=False)
        case unreachable:
            assert_never(unreachable)
    state = {"asset_type": "crypto", "company_of_interest": "BTC-USD"}
    if case != "absent":
        watch = evaluate_watch(source)
        assert watch.reasons == (() if case == "actionable" else (case,))
        state.update(
            crypto_futures_watch_evidence=source.model_dump_json(),
            crypto_futures_watch_data=watch.model_dump_json(),
        )

    write_report_tree(
        state,
        "BTC-USD",
        tmp_path,
        html=False,
        settings={"output_language": "Vietnamese" if language == "vi" else "English"},
    )

    text = (tmp_path / "complete_report.md").read_text(encoding="utf-8")
    assert "next_4h_close" not in text
