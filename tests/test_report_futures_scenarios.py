from decimal import Decimal
from pathlib import Path
from typing import Literal

import pytest

from tests.test_futures_outlook import snapshot
from tests.test_report_explanation_clarity import btc_missing_setup
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchSnapshot
from tradingagents.report_decision import decision_summary
from tradingagents.report_futures_scenarios import render_wait_scenarios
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
    assert "reaction /" not in report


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
        assert "4h neutral (stale)" in report
        assert "1d/4h not both aligned with this side" in report
    else:
        assert "  - 4h reference:" not in report
        assert "unavailable (1h: stale)" in report
        assert "- Long —" not in report and "- Short —" not in report
        assert "reaction /" not in report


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
@pytest.mark.parametrize("close", ["200.25", "199.25", "201", "199", "202", "198"])
def test_range_observations_require_close_strictly_inside_prior_range(
    language: ReportLanguage, close: str
) -> None:
    source = snapshot(direction=0 if close == "198" else -1)
    daily, four, hour = source.series
    price = Decimal(close)
    last = hour.candles[-1].model_copy(
        update={"close": price, "high": max(price, Decimal(201)), "low": min(price, Decimal(199))}
    )
    hour = hour.model_copy(update={"candles": (*hour.candles[:-1], last)})
    state = _wait_state(source.model_copy(update={"series": (daily, four, hour)}))

    report = decision_summary(state, language)

    observations = [line for line in report.splitlines() if "reaction /" in line]
    if close in ("200.25", "199.25"):
        first, second = observations
        assert first.startswith("  - Short" if close == "200.25" else "  - Long")
        assert second.startswith("  - Long" if close == "200.25" else "  - Short")
        distance_label = (
            "distance from close" if language == "en" else "khoảng cách từ giá đóng cửa"
        )
        expected = ("201", "0.75", "0.3745") if close == "200.25" else ("199", "0.25", "0.1255")
        assert f": {expected[0]}; {distance_label}: {expected[1]} (≈{expected[2]}%)" in first
        assert "1d short (ok), 4h short (ok)" in first
        structural = (
            "Structural breakout checks" if language == "en" else "Kiểm tra cấu trúc phá vỡ"
        )
        assert report.index(first) < report.index(second) < report.index(structural)
    else:
        assert observations == []


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize(
    "high,low,side,check,anchor",
    [
        (
            "202",
            "199.5",
            "Short",
            "touched this side and closed back inside",
            "202 (rejection candle high)",
        ),
        (
            "200.5",
            "198",
            "Long",
            "touched this side and closed back inside",
            "198 (bounce candle low)",
        ),
        (
            "201",
            "199.5",
            "Short",
            "touched this side and closed back inside",
            "no distinct extreme beyond this level",
        ),
        (
            "200.5",
            "199",
            "Long",
            "touched this side and closed back inside",
            "no distinct extreme beyond this level",
        ),
        (
            "201",
            "199",
            "Short",
            "both touched — ambiguous",
            "no distinct extreme beyond this level",
        ),
        ("202", "198", "Long", "both touched — ambiguous", "no distinct extreme beyond this level"),
        (
            "200.5",
            "199.5",
            "Short",
            "resistance not touched",
            "no distinct extreme beyond this level",
        ),
        (
            "200.5",
            "199.5",
            "Long",
            "support not touched",
            "no distinct extreme beyond this level",
        ),
    ],
)
def test_latest_candle_reaction_and_risk_anchor_do_not_change_wait(
    high: str, low: str, side: str, check: str, anchor: str, language: ReportLanguage
) -> None:
    source = snapshot(direction=0)
    daily, four, hour = source.series
    last = hour.candles[-1].model_copy(update={"high": Decimal(high), "low": Decimal(low)})
    hour = hour.model_copy(update={"candles": (*hour.candles[:-1], last)})
    source = source.model_copy(update={"series": (daily, four, hour)})
    watch = evaluate_watch(source)
    before = watch.model_dump_json()

    report = "\n".join(render_wait_scenarios(source, watch, language))

    block = report.split(f"  - {side} reaction /", 1)[1].split("\n- ", 1)[0].split("\n  - ", 1)[0]
    if language == "vi":
        expected = {
            "touched this side and closed back inside": "chạm biên này và đóng lại bên trong",
            "both touched — ambiguous": "chạm cả hai biên — mơ hồ",
            "resistance not touched": "Chưa chạm cản",
            "support not touched": "Chưa chạm hỗ trợ",
        }[check]
        extreme = f"đỉnh nến {high}" if side == "Short" else f"đáy nến {low}"
        assert f"Kiểm tra nến 1h đã đóng mới nhất: {expected} — {extreme};" in block
        assert "đóng cửa 200" in block
        assert watch.model_dump_json() == before
        assert watch.action == "wait" and watch.hypothetical is None
        return
    assert f"Latest finalized 1h check: {check}" in block
    extreme = f"candle high {high}" if side == "Short" else f"candle low {low}"
    assert extreme in block and "close 200" in block
    assert f"Hypothetical risk anchor: {anchor}; not a stop or actual entry." in block
    assert "1d neutral (ok), 4h neutral (ok)" in block
    assert "1d/4h not both aligned with this side" in block
    level = "201" if side == "Short" else "199"
    relation = ">" if side == "Short" else "<"
    assert (
        f"Only after an unambiguous reaction: watch a retest near {level} from inside the range"
        in block
    )
    assert f"1h closes {relation} {level} and a retest holds outside" in block
    assert "Skip if price runs away" in block
    assert "earlier reactions and retests are not tracked" in report
    assert watch.model_dump_json() == before
    assert watch.action == "wait" and watch.hypothetical is None


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("mirror", [False, True])
def test_untouched_boundary_gap_uses_observed_extreme(
    language: ReportLanguage, mirror: bool
) -> None:
    source = snapshot(direction=0)
    daily, four, hour = source.series
    bars = tuple(
        bar.model_copy(
            update={
                "open": Decimal("46000"),
                "close": Decimal("46000"),
                "high": Decimal("47269.70"),
                "low": Decimal("44730.30"),
            }
        )
        for bar in hour.candles[:-1]
    )
    last = hour.candles[-1].model_copy(
        update={
            "open": Decimal("46000"),
            "close": Decimal("46000"),
            "high": Decimal("46500") if mirror else Decimal("46956.20"),
            "low": Decimal("45043.80") if mirror else Decimal("45500"),
        }
    )
    hour = hour.model_copy(update={"candles": (*bars, last)})
    source = source.model_copy(update={"series": (daily, four, hour)})

    report = "\n".join(render_wait_scenarios(source, evaluate_watch(source), language))

    expected = (
        (
            "support not touched — candle low 45043.80; gap from low 313.50",
            "Chưa chạm hỗ trợ — đáy nến 45043.80; còn cách 313.50",
        )
        if mirror
        else (
            "resistance not touched — candle high 46956.20; gap from high 313.50",
            "Chưa chạm cản — đỉnh nến 46956.20; còn cách 313.50",
        )
    )
    assert expected[0 if language == "en" else 1] in report


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("close", ["201", "202", "199", "198"])
@pytest.mark.parametrize("both", [False, True])
def test_equal_or_outside_close_shows_boundary_touch_without_return(
    language: ReportLanguage, close: str, both: bool
) -> None:
    source = snapshot(direction=0)
    daily, four, hour = source.series
    price = Decimal(close)
    high, low = (
        (max(price, Decimal("201")), Decimal("199.5"))
        if price >= 201
        else (Decimal("200.5"), min(price, Decimal("199")))
    )
    if both:
        high, low = max(high, Decimal("201")), min(low, Decimal("199"))
    last = hour.candles[-1].model_copy(update={"close": price, "high": high, "low": low})
    hour = hour.model_copy(update={"candles": (*hour.candles[:-1], last)})
    source = source.model_copy(update={"series": (daily, four, hour)})

    report = "\n".join(render_wait_scenarios(source, evaluate_watch(source), language))

    observed = [line for line in report.splitlines() if line.startswith("  - 1h")]
    assert len(observed) == 2
    touched, untouched = observed if price >= 201 else observed[::-1]
    if both:
        ambiguous = "both touched — ambiguous" if language == "en" else "chạm cả hai biên — mơ hồ"
        assert all(ambiguous in line for line in observed)
    else:
        assert (
            "touched this side; close has not returned inside"
            if language == "en"
            else "đã chạm biên này; giá đóng cửa chưa trở lại bên trong"
        ) in touched
        assert ("not touched" if language == "en" else "Chưa chạm") in untouched
    assert f"{'close' if language == 'en' else 'đóng cửa'} {close}" in touched
    assert f"{'candle high' if language == 'en' else 'đỉnh nến'} {high}" in observed[0]
    assert f"{'candle low' if language == 'en' else 'đáy nến'} {low}" in observed[1]
    assert "reaction /" not in report
