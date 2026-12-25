from datetime import datetime, timedelta
from decimal import Decimal
from typing import Literal, assert_never

import pytest

from tests.double_turn_fixtures import Row, inputs
from tradingagents.report_futures_reactions import FixedReference, render_recent_reactions
from tradingagents.report_language import ReportLanguage


@pytest.mark.parametrize(
    ("row", "event"),
    [
        (("99", "101", "97", "98"), "rejection"),
        (("101", "103", "99", "102"), "bounce"),
        (("101", "103", "97", "99"), "cross down"),
        (("99", "103", "97", "101"), "cross up"),
        (("99", "100", "97", "100"), "close at level"),
        (("100", "103", "97", "100"), "close at level"),
        (("100", "100", "97", "99"), "open at level"),
        (("100", "103", "97", "101"), "open at level"),
        (("99", "100", "97", "98"), "exact touch"),
        (("101", "103", "100", "102"), "exact touch"),
    ],
)
def test_finalized_bar_counts_once_and_names_its_observed_event(row: Row, event: str) -> None:
    bars = inputs((row,), "1h").candles
    reference = FixedReference(Decimal(100), "fixed", bars[0].open_time)

    report = render_recent_reactions(reference, bars, "en")

    assert report.partition("): ")[2].count("1 ") == 1
    assert f"1 {event} (" in report
    assert f"T08:00+07:00 ICT, {event}," in report


@pytest.mark.parametrize("language", ["en", "vi"])
def test_btc_49580_counts_two_strict_rejections_and_latest_cross(language: ReportLanguage) -> None:
    rejection: Row = ("49560", "49600", "49520", "49550")
    cross_down: Row = ("49600", "49700", "49500", "49550")
    quiet: Row = ("49520", "49560", "49500", "49550")
    bars = inputs((rejection, rejection, rejection, cross_down, quiet), "1h").candles
    reference = FixedReference(Decimal("49580"), "BTC fixed level", bars[0].open_time)

    report = render_recent_reactions(reference, bars, language)

    if language == "vi":
        assert "2 lần bị từ chối" in report
        assert "1 lần cắt xuống" in report
        assert "T11:00+07:00 ICT, cắt xuống, đóng dưới mốc" in report
    else:
        assert "2 rejections" in report
        assert "1 cross down" in report
        assert "T11:00+07:00 ICT, cross down, closed below level" in report


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("coverage", ["unknown", "waiting", "missing", "trailing_gap", "zero"])
def test_finalization_and_coverage_distinguish_waiting_missing_and_zero(
    language: ReportLanguage,
    coverage: Literal["unknown", "waiting", "missing", "trailing_gap", "zero"],
) -> None:
    quiet: Row = ("99", "99", "97", "98")
    history = inputs((quiet, quiet, quiet), "1h").candles
    start: datetime | None = history[1].open_time
    first_close = history[1].close_time
    match coverage:
        case "unknown":
            start = None
            bars, cutoff = history, history[-1].close_time + timedelta(milliseconds=1)
        case "waiting":
            bars, cutoff = history[:1], first_close
        case "missing":
            bars, cutoff = history[:1], first_close + timedelta(milliseconds=1)
        case "trailing_gap":
            bars, cutoff = history[:2], history[-1].close_time + timedelta(milliseconds=1)
        case "zero":
            bars, cutoff = history[:2], first_close + timedelta(milliseconds=1)
        case unreachable:
            assert_never(unreachable)
    reference = FixedReference(Decimal(100), "fixed", start)

    report = render_recent_reactions(reference, bars, language, cutoff=cutoff)

    match coverage:
        case "zero":
            assert (
                "không ghi nhận sự kiện" if language == "vi" else "no events observed"
            ) in report
            assert ("0 lần bị từ chối" if language == "vi" else "0 rejections") in report
        case "waiting":
            assert (
                "đang chờ nến 1h" if language == "vi" else "waiting for the first finalized 1h"
            ) in report
        case "unknown" | "missing" | "trailing_gap":
            assert ("không có dữ liệu" if language == "vi" else "data unavailable") in report
        case unreachable:
            assert_never(unreachable)
    assert ("sự kiện mới nhất" if language == "vi" else "latest event") not in report
