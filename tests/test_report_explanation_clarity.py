import json
import re
from copy import deepcopy
from decimal import Decimal
from html import unescape
from pathlib import Path
from typing import Literal

import pytest

from tests.test_crypto_relative import evidence
from tests.test_futures_outlook import snapshot
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import unavailable_outlook
from tradingagents.report_summary_facts import FuturesSummaryFacts, WatchDataStatus
from tradingagents.reporting import write_report_tree


def sections(markdown: str) -> dict[str, dict[str, str]]:
    result: dict[str, dict[str, str]] = {}
    current: dict[str, str] = {}
    for line in markdown.splitlines():
        if line.startswith("#### "):
            current = {}
            result[line[5:]] = current
        elif line.startswith("- ") and ": " in line:
            key, value = line[2:].split(": ", 1)
            current[key] = value
    return result


def btc_missing_setup() -> WatchSnapshot:
    source = snapshot(wait=False)
    four = source.series[1]
    candles = list(four.candles)
    candles[-2] = candles[-2].model_copy(update={"high": candles[-2].close + 1})
    return source.model_copy(
        update={
            "series": (
                source.series[0],
                four.model_copy(update={"candles": tuple(candles)}),
                source.series[2],
            )
        }
    )


@pytest.mark.parametrize(
    "statuses,expected",
    [
        (("ok", "ok", "ok"), "sufficient"),
        (("ok", "stale", "ok"), "stale"),
        (("stale", "insufficient_history", "ok"), "insufficient_history"),
        (("insufficient_history", "stale", "unavailable"), "unavailable"),
    ],
)
def test_watch_data_status_uses_status_precedence_not_wait_reasons(
    statuses: tuple[Literal["ok", "unavailable", "insufficient_history", "stale"], ...],
    expected: WatchDataStatus,
) -> None:
    raw = evaluate_watch(snapshot()).model_dump(mode="json")
    raw["statuses"] = statuses
    raw["reasons"] = ["missing_setup"]
    watch = WatchDecision.model_validate(raw)

    assert FuturesSummaryFacts(watch, None).watch_data_status == expected
    assert FuturesSummaryFacts(watch, None).watch_setup_review_point == (
        "next_4h_close" if expected == "sufficient" else "unavailable"
    )


def test_absent_watch_has_unavailable_data_status() -> None:
    assert FuturesSummaryFacts(None, None).watch_data_status == "unavailable"


@pytest.mark.parametrize("asset", ["BTC", "ETH"])
def test_complete_watch_keeps_data_sufficiency_separate_from_failed_ai(
    tmp_path: Path, asset: str
) -> None:
    source = (
        btc_missing_setup()
        if asset == "BTC"
        else snapshot().model_copy(update={"asset": "ETH", "symbol": "ETHUSDT"})
    )
    watch = evaluate_watch(source)
    assert watch.reasons == (("missing_setup",) if asset == "BTC" else ("missing_trigger",))
    outlook = unavailable_outlook(watch, "generation_failed")
    state = {
        "asset_type": "crypto",
        "company_of_interest": f"{asset}USD",
        "trade_date": "2024-02-29",
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": watch.model_dump_json(),
        "crypto_futures_outlook_data": outlook.model_dump_json(),
    }
    if asset == "ETH":
        state["crypto_relative_evidence"] = evidence(
            Decimal(p) for p in range(1, 51)
        ).model_dump_json()
    before = deepcopy(state)

    write_report_tree(state, f"{asset}USD", tmp_path, settings={"output_language": "Vietnamese"})

    parsed = sections((tmp_path / "0_summary/decision.md").read_text(encoding="utf-8"))
    futures = parsed["Theo dõi Futures (Futures Watch)"]
    assert re.findall(r"\((\w+)\)", futures["Dữ liệu Watch"]) == ["sufficient"]
    assert futures["Lý do chờ"] == watch.reasons[0]
    assert re.findall(r"\((\w+)\)", futures["Diễn giải AI"]) == ["generation_failed"]
    if asset == "BTC":
        assert re.findall(r"\((\w+)\)", futures["Thiết lập còn thiếu"]) == ["missing_setup"]
    assert (
        futures["Futures Watch"].split(";", 1)[0],
        futures["Xu hướng 1d"],
        futures["Thiết lập/nhịp hồi 4h"],
        futures["Kích hoạt 1h"],
    ) == ("wait", watch.bias, watch.setup, watch.trigger)
    condition = next(c for c in watch.conditions if c.name == "short:close_below_prior_20_low")
    observation = futures["Quan sát 1h"]
    assert "cần đóng dưới ngưỡng" in observation
    if condition.met:
        assert (
            f"giá đóng cửa {condition.observed} dưới ngưỡng short {condition.threshold}"
            in observation
        )
        assert "điều kiện short 1h đã đạt" in observation
    else:
        assert (
            f"giá đóng cửa {condition.observed} trên ngưỡng short {condition.threshold}"
            in observation
        )
        assert "điều kiện short 1h chưa đạt" in observation
        assert "dưới ngưỡng short" not in observation
    if asset == "BTC":
        assert condition.met
        assert condition.observed == Decimal("154")
        assert condition.threshold == Decimal("155")
        assert "Futures Watch vẫn WAIT vì thiết lập 4h chưa đạt" in observation
    else:
        assert "Thiết lập còn thiếu" not in futures
        assert "Futures Watch vẫn WAIT vì thiết lập 4h chưa đạt" not in observation
    assert not any(key.startswith("ETHBTC") for key in futures)
    if asset == "ETH":
        relative = parsed["Tương quan ETH/BTC"]
        assert relative["ETHBTC Close"] == "50"
        assert list(parsed).index("Tương quan ETH/BTC") < list(parsed).index(
            "Theo dõi Futures (Futures Watch)"
        )
    outlook_fields = dict(
        line[2:].split(": ", 1)
        for line in (tmp_path / "8_futures_outlook/outlook.md")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.startswith("- ") and ": " in line
    )
    assert outlook_fields["Lý do chưa có diễn giải AI"] == "generation_failed"
    assert unescape(outlook_fields["Điều kiện Watch chưa đạt"]) == watch.reasons[0]
    for filename, expected in (
        ("crypto_futures_outlook.json", outlook),
        ("crypto_futures_watch_decision.json", watch),
    ):
        assert json.loads((tmp_path / "evidence" / filename).read_text()) == expected.model_dump(
            mode="json"
        )
    assert state == before


@pytest.mark.parametrize(
    ("observed", "threshold", "relation"),
    [
        ("1413.42", "1406.21", "trên"),
        ("1400", "1406.21", "dưới"),
        ("1406.21", "1406.21", "bằng"),
    ],
)
def test_vietnamese_watch_trigger_describes_observed_relation(
    observed: str,
    threshold: str,
    relation: str,
) -> None:
    from tradingagents.report_decision import _vietnamese_relation

    assert _vietnamese_relation(Decimal(observed), Decimal(threshold)) == relation


@pytest.mark.parametrize(
    ("bias_direction", "trigger_direction", "four_direction", "expected_relation"),
    [(-1, 1, 0, "trên"), (1, -1, 0, "dưới")],
)
def test_vietnamese_conflicting_trigger_reports_actual_threshold_and_four_hour_state(
    tmp_path: Path,
    bias_direction: int,
    trigger_direction: int,
    four_direction: int,
    expected_relation: str,
) -> None:
    daily = snapshot(direction=bias_direction, wait=False)
    four = snapshot(direction=four_direction, wait=False)
    hour = snapshot(direction=trigger_direction, wait=False)
    if trigger_direction < 0:
        candles = list(hour.series[2].candles)
        candles[-1] = candles[-1].model_copy(
            update={
                "open": Decimal("100"),
                "high": Decimal("101"),
                "low": Decimal("99"),
                "close": Decimal("100"),
            }
        )
        hour = hour.model_copy(
            update={
                "series": (
                    hour.series[0],
                    hour.series[1],
                    hour.series[2].model_copy(update={"candles": tuple(candles)}),
                )
            }
        )
    else:
        candles = list(hour.series[2].candles)
        candles[-1] = candles[-1].model_copy(
            update={
                "open": Decimal("500"),
                "high": Decimal("501"),
                "low": Decimal("499"),
                "close": Decimal("500"),
            }
        )
        hour = hour.model_copy(
            update={
                "series": (
                    hour.series[0],
                    hour.series[1],
                    hour.series[2].model_copy(update={"candles": tuple(candles)}),
                )
            }
        )
    source = daily.model_copy(update={"series": (daily.series[0], four.series[1], hour.series[2])})
    watch = evaluate_watch(source)
    assert (watch.bias, watch.setup, watch.trigger, watch.reasons) == (
        "short" if bias_direction < 0 else "long",
        "neutral",
        "long" if trigger_direction > 0 else "short",
        ("timeframe_conflict",),
    )
    condition = next(
        item
        for item in watch.conditions
        if item.interval == "1h"
        and item.name
        == (
            "long:close_above_prior_20_high"
            if watch.trigger == "long"
            else "short:close_below_prior_20_low"
        )
    )
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": watch.model_dump_json(),
    }

    write_report_tree(
        state,
        "BTC-USD",
        tmp_path,
        html=False,
        settings={"output_language": "Vietnamese"},
    )

    text = (tmp_path / "0_summary/decision.md").read_text(encoding="utf-8")
    observation = next(line for line in text.splitlines() if line.startswith("- Quan sát 1h:"))
    assert (
        f"giá đóng cửa {condition.observed} {expected_relation} ngưỡng "
        f"{watch.trigger} {condition.threshold}"
    ) in observation
    assert f"điều kiện {watch.trigger} 1h đã đạt" in observation
    assert "Thiết lập 4h neutral (trung tính)" in observation
    assert "Futures Watch vẫn WAIT vì timeframe_conflict" in observation
