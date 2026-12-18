import json
from copy import deepcopy
from decimal import Decimal
from html import unescape
from pathlib import Path

import pytest

from tests.test_futures_outlook import snapshot
from tradingagents.agents.schemas import PortfolioRating
from tradingagents.dataflows.crypto_watch_diagnostics import ema
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.futures_outlook_models import unavailable_outlook
from tradingagents.report_language import ReportLanguage
from tradingagents.reporting import write_report_tree
from tradingagents.spot_decision import SpotAllocation, derive_spot_action


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("outlook_present", [False, True])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("asset", ["BTC", "ETH"])
def test_missing_setup_renders_only_failed_bias_side_four_hour_tests(
    tmp_path: Path,
    language: ReportLanguage,
    outlook_present: bool,
    direction: int,
    asset: str,
) -> None:
    source = snapshot(direction=direction, wait=False)
    four = source.series[1]
    candles = list(four.candles)
    if asset == "BTC":
        boundary = "high" if direction < 0 else "low"
        candles[-2] = candles[-2].model_copy(
            update={boundary: candles[-2].close + (1 if direction < 0 else -1)}
        )
        failed = [
            "max_pullback_high_minus_own_ema20"
            if direction < 0
            else "min_pullback_low_minus_own_ema20"
        ]
    else:
        candles = [
            candle.model_copy(
                update={
                    "open": Decimal(200),
                    "close": Decimal(200),
                    "high": Decimal(201),
                    "low": Decimal(199),
                }
            )
            for candle in candles
        ]
        failed = [
            "close_below_ema20" if direction < 0 else "close_above_ema20",
            "close_below_previous_low" if direction < 0 else "close_above_previous_high",
        ]
    source = source.model_copy(
        update={
            "asset": asset,
            "symbol": f"{asset}USDT",
            "series": (
                source.series[0],
                four.model_copy(update={"candles": tuple(candles)}),
                source.series[2],
            ),
        }
    )
    watch = evaluate_watch(source)
    assert watch.reasons == ("missing_setup",)
    state = {
        "asset_type": "crypto",
        "company_of_interest": f"{asset}-USD",
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": watch.model_dump_json(),
    }
    if outlook_present:
        state["crypto_futures_outlook_data"] = unavailable_outlook(
            watch, "generation_failed"
        ).model_dump_json()
    before = deepcopy(state)

    write_report_tree(
        state,
        f"{asset}-USD",
        tmp_path,
        settings={"output_language": "Vietnamese" if language == "vi" else "English"},
    )

    text = (tmp_path / "0_summary/decision.md").read_text(encoding="utf-8")
    heading = "Thiết lập còn thiếu" if language == "vi" else "Missing setup"
    summary = next(line for line in text.splitlines() if line.startswith(f"- {heading}:"))
    bias = "short" if direction < 0 else "long"
    assert "missing_setup" in summary
    assert ("chưa đạt" if language == "vi" else "failed") in summary
    assert [c.name for c in watch.conditions if c.interval == "4h" and c.name in summary] == [
        f"{bias}:{name}" for name in failed
    ]
    for condition in watch.conditions:
        if condition.interval == "4h" and condition.name in summary and asset != "BTC":
            if condition.name.endswith("_ema20"):
                assert f"close {condition.comparison} EMA20" in summary
                continue
            observed_label = "quan sát" if language == "vi" else "observed"
            required_label = "ngưỡng yêu cầu" if language == "vi" else "required threshold"
            assert (
                f"{observed_label}={condition.observed}; "
                f"{required_label} {condition.comparison} {condition.threshold}"
            ) in summary
            assert (
                f"{condition.observed} {condition.comparison} {condition.threshold}" not in summary
            )
    if asset == "BTC":
        assert ("3 nến 4h trước" if language == "vi" else "previous three 4h candles") in summary
    assert summary.removeprefix("- ") in unescape(
        (tmp_path / "complete_report.html").read_text(encoding="utf-8")
    )
    assert state == before


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize(
    ("gap", "display"),
    [("1027.77508", "1027.78"), ("20.5564", "20.56"), ("0.004", "<0.01"), ("0.005", "0.01")],
)
def test_rendered_pullback_gap_uses_own_ema20_distance_without_rounding_to_zero(
    tmp_path: Path, language: ReportLanguage, direction: int, gap: str, display: str
) -> None:
    source = snapshot(direction=direction, wait=False)
    four = source.series[1]
    candles = [
        c.model_copy(
            update={field: getattr(c, field) * 1000 for field in ("open", "high", "low", "close")}
        )
        for c in four.candles
    ]
    averages = ema(tuple(c.close for c in candles), 20)
    boundary = "high" if direction < 0 else "low"
    for index in range(len(candles) - 4, len(candles) - 1):
        candles[index] = candles[index].model_copy(
            update={
                boundary: averages[index] + Decimal(gap) * direction,
            }
        )
    source = source.model_copy(
        update={
            "series": (
                source.series[0],
                four.model_copy(update={"candles": tuple(candles)}),
                source.series[2],
            )
        }
    )
    watch = evaluate_watch(source)
    name = (
        "short:max_pullback_high_minus_own_ema20"
        if direction < 0
        else "long:min_pullback_low_minus_own_ema20"
    )
    condition = next(c for c in watch.conditions if c.interval == "4h" and c.name == name)
    assert condition.observed == Decimal(gap) * direction
    assert not condition.met
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": watch.model_dump_json(),
    }
    before = deepcopy(state)

    write_report_tree(
        state,
        "BTC-USD",
        tmp_path,
        settings={
            "output_language": "Vietnamese" if language == "vi" else "English",
        },
    )

    expected = {
        ("en", -1): "closest high below its own EMA20",
        ("en", 1): "closest low above its own EMA20",
        ("vi", -1): "đỉnh gần nhất còn dưới EMA20 của chính nến đó",
        ("vi", 1): "đáy gần nhất còn trên EMA20 của chính nến đó",
    }[language, direction]
    summary = (tmp_path / "0_summary/decision.md").read_text(encoding="utf-8")
    assert f"{expected} {display} USDT" in summary
    assert f"[{name}]" in summary
    assert f"{expected} {display} USDT" in unescape(
        (tmp_path / "complete_report.html").read_text(encoding="utf-8")
    )
    for key, filename in (
        ("crypto_futures_watch_evidence", "crypto_futures_watch.json"),
        ("crypto_futures_watch_data", "crypto_futures_watch_decision.json"),
    ):
        assert (tmp_path / "evidence" / filename).read_text(encoding="utf-8") == json.dumps(
            json.loads(before[key]),
            sort_keys=True,
            indent=2,
        )
    assert state == before


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("held", [None, "-1", "0", "2"])
def test_sell_flat_report_explains_nothing_to_sell_without_guessing_unknown_holding(
    tmp_path: Path, language: ReportLanguage, held: str | None
) -> None:
    allocation = SpotAllocation(
        ticker="BTC-USD", held_quantity=Decimal(held) if held is not None else None
    )
    decision = derive_spot_action(allocation, PortfolioRating.SELL)
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "final_rating": "Sell",
        "spot_allocation_data": allocation.model_dump_json(),
        "spot_action_data": decision.model_dump_json(),
    }

    write_report_tree(
        state,
        "BTC-USD",
        tmp_path,
        settings={"output_language": "Vietnamese" if language == "vi" else "English"},
    )

    text = (tmp_path / "0_summary/decision.md").read_text(encoding="utf-8")
    explanation = "không có gì để bán" if language == "vi" else "nothing to sell"
    assert "Spot Action: NO TRADE;" in text
    assert (explanation in text) == (held == "0")
    assert "Underweight NO TRADE" not in text
