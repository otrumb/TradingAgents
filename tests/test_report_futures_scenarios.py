from decimal import Decimal
from pathlib import Path
from typing import Literal

import pytest

from tests.test_futures_outlook import snapshot
from tests.test_report_explanation_clarity import btc_missing_setup
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchSnapshot
from tradingagents.report_decision import decision_summary
from tradingagents.report_language import ReportLanguage
from tradingagents.reporting import write_report_tree


def _wait_state(source: WatchSnapshot) -> dict[str, str]:
    watch = evaluate_watch(source)
    assert watch.action == "wait"
    return {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": watch.model_dump_json(),
    }


@pytest.mark.parametrize(
    "language,locale,met,not_met",
    [("en", "English", "met", "not met"), ("vi", "Vietnamese", "đã đạt", "chưa đạt")],
)
def test_wait_report_shows_both_exact_price_checks_without_ai(
    tmp_path: Path, language: ReportLanguage, locale: str, met: str, not_met: str
) -> None:
    source = btc_missing_setup()
    daily, four, hour = source.series
    bars = list(hour.candles)
    bars[-21] = bars[-21].model_copy(update={"high": Decimal("195.0000001")})
    hour = hour.model_copy(update={"candles": tuple(bars)})
    state = _wait_state(source.model_copy(update={"series": (daily, four, hour)}))

    write_report_tree(state, "BTC-USD", tmp_path, html=False, settings={"output_language": locale})

    report = (tmp_path / "0_summary/decision.md").read_text(encoding="utf-8")
    assert "Futures Watch: wait;" in report
    assert "BTCUSDT" in report
    assert "2024-05-01T00:00:00+00:00" in report
    close_label = "Reference 1h close" if language == "en" else "Giá đóng cửa 1h tham chiếu"
    assert f"{close_label}: 154 (2024-04-30T23:59:59.999000+00:00)" in report
    long, short = [
        line for line in report.splitlines() if line.startswith(("- Long —", "- Short —"))
    ]
    assert f"> 195.0000001 ({not_met})" in long and "<= 195.0000001" in long
    assert f"< 155 ({met})" in short and ">= 155" in short
    distance_label = "distance from close" if language == "en" else "khoảng cách từ giá đóng cửa"
    room_label = "room from breakout level" if language == "en" else "khoảng giá từ mức phá vỡ"
    assert f"{distance_label}: 41.0000001;" in long
    assert f"{distance_label}: 1;" in short
    assert f"{room_label}: 2." in report
    assert "Pullback observation" not in report and "Quan sát nhịp hồi về đáy" not in report


@pytest.mark.parametrize("stale", ["4h", "1h"])
def test_stale_watch_series_never_supply_scenario_prices(stale: Literal["4h", "1h"]) -> None:
    source = snapshot()
    series = tuple(
        item.model_copy(update={"candles": item.candles[:-3]}) if item.interval == stale else item
        for item in source.series
    )

    report = decision_summary(_wait_state(source.model_copy(update={"series": series})))

    if stale == "4h":
        assert report.count("  - 4h reference: unavailable") == 2
        assert "> 201 (not met)" in report and "< 199 (not met)" in report
        assert "Watch did not evaluate its trigger" in report
    else:
        assert "  - 4h reference:" not in report
        assert "unavailable (1h: stale)" in report
        assert "- Long —" not in report and "- Short —" not in report


def test_4h_reference_uses_nearest_strict_extreme_inside_last_20() -> None:
    source = snapshot(direction=0)
    daily, four, hour = source.series
    bars = list(four.candles)
    bars[-21] = bars[-21].model_copy(update={"high": Decimal("201.01"), "low": Decimal("198.99")})
    bars[-20] = bars[-20].model_copy(update={"high": Decimal("202.0000001")})
    bars[-1] = bars[-1].model_copy(update={"high": Decimal("203")})
    four = four.model_copy(update={"candles": tuple(bars)})

    report = decision_summary(
        _wait_state(source.model_copy(update={"series": (daily, four, hour)}))
    )

    references = [line for line in report.splitlines() if line.startswith("  - 4h reference:")]
    assert [line.split()[3] for line in references] == ["202.0000001", "unavailable;"]
    assert "room from breakout level: 1.0000001." in references[0]


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("close", ["200.25", "201", "199", "202"])
def test_range_observations_require_close_strictly_inside_prior_range(
    language: ReportLanguage, close: str
) -> None:
    source = snapshot()
    daily, four, hour = source.series
    price = Decimal(close)
    last = hour.candles[-1].model_copy(
        update={"close": price, "high": max(price, Decimal(201)), "low": min(price, Decimal(199))}
    )
    hour = hour.model_copy(update={"candles": (*hour.candles[:-1], last)})
    state = _wait_state(source.model_copy(update={"series": (daily, four, hour)}))

    report = decision_summary(state, language)

    pullback = "Pullback observation" if language == "en" else "Quan sát nhịp hồi về đáy"
    rebound = "Rebound observation" if language == "en" else "Quan sát nhịp hồi lên đỉnh"
    observations = [line for line in report.splitlines() if pullback in line or rebound in line]
    if close == "200.25":
        long, short = observations
        distance_label = (
            "distance from close" if language == "en" else "khoảng cách từ giá đóng cửa"
        )
        assert f"199; {distance_label}: 1.25" in long
        assert f"201; {distance_label}: 0.75" in short
        countertrend = "countertrend vs 1d" if language == "en" else "ngược chiều 1d"
        assert countertrend in long and countertrend not in short
    else:
        assert observations == []
