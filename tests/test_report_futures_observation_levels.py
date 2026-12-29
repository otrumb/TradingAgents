from decimal import Decimal
from typing import Literal

import pytest

from tests.double_turn_fixtures import FLAT, TOP, inputs, reflect
from tests.test_report_futures_mark import _context, _snapshot, _state
from tradingagents.dataflows.crypto_models import Asset
from tradingagents.dataflows.crypto_pattern_models import (
    CryptoPatternEvidence,
    PatternCatalogEvidence,
)
from tradingagents.dataflows.crypto_pattern_runtime import evaluate_stream, watch_stream
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchSnapshot
from tradingagents.report_composition import structured_parts
from tradingagents.report_futures_observation import ObservationEvidence, render_observation_group
from tradingagents.report_language import ReportLanguage


@pytest.fixture(params=["BTC", "ETH"])
def threshold_snapshot(request: pytest.FixtureRequest) -> WatchSnapshot:
    asset: Asset = request.param
    source = _snapshot(asset)
    daily, four, hour = source.series
    previous, next_low, close, high = map(
        Decimal,
        ("48428", "48419.10", "48450.00000000", "48500")
        if asset == "BTC"
        else ("1555", "1555", "1558", "1560"),
    )
    bars = tuple(
        bar.model_copy(update={"open": close, "close": close, "low": previous, "high": high})
        for bar in hour.candles
    )
    hour = hour.model_copy(
        update={"candles": (*bars[:-1], bars[-1].model_copy(update={"low": next_low}))}
    )
    return source.model_copy(update={"series": (daily, four, hour)})


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("mark_case", ["opposite", "mark_equal", "close_equal", "missing"])
def test_projects_thresholds_without_neckline_and_groups_strict_mark_levels(
    threshold_snapshot: WatchSnapshot,
    language: ReportLanguage,
    mark_case: Literal["opposite", "mark_equal", "close_equal", "missing"],
) -> None:
    snapshot = threshold_snapshot
    btc = snapshot.asset == "BTC"
    high, evaluated, projected = ("48500", "48428", "48419.10") if btc else ("1560", "1555", "1555")
    if mark_case == "close_equal":
        daily, four, hour = snapshot.series
        last = hour.candles[-1].model_copy(update={"close": Decimal(evaluated)})
        hour = hour.model_copy(update={"candles": (*hour.candles[:-1], last)})
        snapshot = snapshot.model_copy(update={"series": (daily, four, hour)})
    price = projected if mark_case == "mark_equal" else "48298.10000000" if btc else "1554.56999999"
    mark = _context(snapshot).snapshots[0].metrics[0].model_copy(update={"value": Decimal(price)})
    watch = evaluate_watch(snapshot)

    report = render_observation_group(
        snapshot,
        ObservationEvidence(watch, None, None, mark if mark_case != "missing" else None),
        language,
    )

    typed, next_line = (
        ("Evaluated 1h Watch", "Next projected 1h thresholds")
        if language == "en"
        else ("Watch 1h đã đánh giá", "Ngưỡng 1h dự phóng kế tiếp")
    )
    lines = report.splitlines()
    assert f"Long > {high}; Short < {evaluated}." in next(line for line in lines if typed in line)
    projection = next(line for line in lines if next_line in line)
    assert f"Long > {high}; Short < {projected}." in projection
    assert ("not a signal" if language == "en" else "không phải tín hiệu") in projection
    assert ("premiumIndex" in report) == (mark_case != "missing")
    marker = "on opposite sides" if language == "en" else "ở hai phía"
    comparisons = [line for line in lines if marker in line]
    if mark_case == "missing" or (not btc and mark_case != "opposite"):
        assert not comparisons
        return
    (comparison,) = comparisons
    assert comparison.count(evaluated) == (0 if mark_case == "close_equal" else 1)
    if btc:
        assert comparison.count(projected) == (0 if mark_case == "mark_equal" else 1)
        if mark_case == "opposite":
            assert "(+22 USDT)" in comparison
            assert "(−129.9 USDT)" in comparison
            assert "(−121 USDT)" in comparison
    else:
        assert " / Short " in comparison
        assert "(−0.43000001 USDT)" in comparison


@pytest.mark.parametrize("typed", [True, False])
def test_uses_typed_threshold_without_filling_missing_side_unless_legacy(typed: bool) -> None:
    snapshot = _snapshot("BTC")
    watch = evaluate_watch(snapshot)
    condition = next(c for c in watch.conditions if c.name == "short:close_below_prior_20_low")
    condition = condition.model_copy(update={"threshold": Decimal("46556.41")})
    watch = watch.model_copy(update={"conditions": (condition,) if typed else ()})

    report = render_observation_group(snapshot, ObservationEvidence(watch, None, None, None), "en")

    levels = next(line for line in report.splitlines() if "prior 20 closed bars" in line)
    if typed:
        assert "Long unavailable; Short < 46556.41." in levels
    else:
        assert "price checks only" in levels
        assert "Long > 47470.60; Short < 46556.40." in levels


@pytest.mark.parametrize("damage", ["gap", "cutoff", "window", "short", "forming", "stale"])
def test_omits_levels_with_ineligible_hour_window(damage: str) -> None:
    snapshot = _snapshot("BTC")
    watch = evaluate_watch(snapshot)
    daily, four, hour = snapshot.series
    bars = hour.candles
    match damage:
        case "cutoff":
            snapshot = snapshot.model_copy(update={"cutoff": bars[-1].close_time})
        case "gap":
            bars = (*bars[:-2], bars[-1])
        case "window":
            hour = hour.model_copy(update={"decision_window_start": bars[-20].open_time})
        case "short":
            bars = bars[-20:]
        case "forming":
            bars = (*bars[:-1], bars[-1].model_copy(update={"finality": "open"}))
        case "stale":
            bars = bars[:-2]
    snapshot = snapshot.model_copy(
        update={"series": (daily, four, hour.model_copy(update={"candles": bars}))}
    )

    assert (
        render_observation_group(snapshot, ObservationEvidence(watch, None, None, None), "en") == ""
    )


@pytest.mark.parametrize("valid", [True, False])
def test_nearby_4h_reference_uses_matching_closed_condition_without_reactions(valid: bool) -> None:
    snapshot = _snapshot("BTC")
    watch = evaluate_watch(snapshot)
    condition = next(
        c
        for c in watch.conditions
        if c.interval == "4h" and c.name == "short:close_below_previous_low"
    )
    condition = condition.model_copy(
        update={"as_of": condition.as_of if valid else snapshot.cutoff}
    )
    watch = watch.model_copy(update={"conditions": (condition,)})

    report = render_observation_group(snapshot, ObservationEvidence(watch, None, None, None), "en")

    if valid:
        assert f"previous candle low {condition.threshold:f}" in report
        assert "not a frozen level, rolling threshold, or stop" in report
    else:
        assert "Nearby 4h reference" not in report
    assert "Recent reactions" not in report


@pytest.mark.parametrize(
    ("asset", "raw_ema", "display"),
    [
        ("BTC", "48892.67716364989900025372283", "≈48892.68"),
        ("ETH", "1563.490429568707639932183066", "≈1563.49"),
        ("ETH", "1563.49000000", "1563.49"),
    ],
)
def test_nearby_4h_ema_marks_rounding_only_when_value_changes(
    asset: Asset, raw_ema: str, display: str
) -> None:
    snapshot = _snapshot(asset)
    watch = evaluate_watch(snapshot)
    condition = next(
        c for c in watch.conditions if c.interval == "4h" and c.name == "long:close_above_ema20"
    )
    condition = condition.model_copy(update={"threshold": Decimal(raw_ema)})
    watch = watch.model_copy(update={"conditions": (condition,)})

    report = render_observation_group(snapshot, ObservationEvidence(watch, None, None, None), "en")

    (line,) = [line for line in report.splitlines() if "Nearby 4h reference" in line]
    assert f"EMA20 {display} (" in line
    assert watch.model_dump(mode="json")["conditions"][0]["threshold"] == raw_ema


@pytest.mark.parametrize("language", ["en", "vi"])
def test_nearer_eth_4h_reference_is_visible_alongside_confirmed_neckline(
    language: ReportLanguage,
) -> None:
    source = _snapshot("ETH")
    daily, four, hour = source.series
    rows = (*reflect((FLAT,) * 147 + TOP), ("111", "112", "109", "111"), ("113",) * 4)
    pattern = inputs(rows, "1h").candles
    shift = hour.candles[-1].open_time - pattern[-1].open_time
    bars = tuple(
        bar.model_copy(
            update={
                "open_time": bar.open_time + shift,
                "close_time": bar.close_time + shift,
                "open": bar.open * 13 + Decimal("100.02"),
                "high": bar.high * 13 + Decimal("100.02"),
                "low": bar.low * 13 + Decimal("100.02"),
                "close": bar.close * 13 + Decimal("100.02"),
            }
        )
        for bar in pattern
    )
    prior, last = four.candles[-2:]
    four = four.model_copy(
        update={
            "candles": (
                *four.candles[:-2],
                prior.model_copy(
                    update={
                        "open": Decimal(1575),
                        "high": Decimal(1600),
                        "low": Decimal("1566.35"),
                        "close": Decimal(1575),
                    }
                ),
                last,
            )
        }
    )
    hour = hour.model_copy(update={"candles": bars})
    snapshot = source.model_copy(update={"series": (daily, four, hour)})
    observed = snapshot.observable_at
    assert observed is not None
    evidence = CryptoPatternEvidence(
        asset="ETH",
        run_date=observed.date(),
        catalog=PatternCatalogEvidence(),
        streams=(evaluate_stream(watch_stream("ETH", hour, observed)),),
    )
    state = _state(snapshot, None)
    state["trade_date"] = observed.date().isoformat()
    state["crypto_pattern_evidence"] = evidence.model_dump_json()
    state["crypto_pattern_report"] = evidence.summary().model_dump_json()

    report = structured_parts(state, language)[0][2][0][2]

    neckline = "neckline 1530.02" if language == "en" else "đã xác nhận 1530.02"
    nearby = "Nearby 4h reference" if language == "en" else "Mốc tham chiếu 4h gần nhất"
    assert neckline in report
    (line,) = [line for line in report.splitlines() if nearby in line]
    assert ("previous candle low 1566.35" if language == "en" else "đáy nến trước 1566.35") in line
    assert ("observation only" if language == "en" else "chỉ quan sát") in line
