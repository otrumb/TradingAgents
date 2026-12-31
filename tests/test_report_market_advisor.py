import json
from datetime import UTC, datetime
from decimal import Decimal
from html import unescape
from pathlib import Path

import pytest

from tests.test_futures_outlook import snapshot
from tests.test_report_futures_outlook import state_for_outlook
from tradingagents import reporting
from tradingagents.agents.schemas import PortfolioRating, SpotAdvisor
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WATCH_SAFETY_LAG
from tradingagents.graph.run_reports import RunReports
from tradingagents.memory import TradingMemoryLog
from tradingagents.portfolio_runtime import SpotValuationEvidence
from tradingagents.report_measurements import report_context
from tradingagents.report_prior_call import PriorCallReview
from tradingagents.report_prior_levels import observe_prior_levels
from tradingagents.reporting import write_report_tree
from tradingagents.spot_decision import SpotAllocation, derive_spot_action


@pytest.mark.parametrize("vietnamese,held", [(False, Decimal(0)), (True, Decimal(2))])
def test_saved_advisor_integrates_localized_prose_without_promoting_it(
    tmp_path: Path, vietnamese: bool, held: Decimal
) -> None:
    state = state_for_outlook()
    state["trade_date"] = "2024-04-30"
    allocation = SpotAllocation(
        ticker="BTC-USD",
        held_quantity=held,
        current_exposure=held * 250,
        current_weight=held / 10,
    )
    state["spot_valuation_evidence"] = SpotValuationEvidence(
        marks_complete=bool(held), currency="USD"
    ).model_dump_json()
    state["spot_allocation_data"] = allocation.model_dump_json()
    state["spot_action_data"] = derive_spot_action(
        allocation, PortfolioRating.HOLD
    ).model_dump_json()
    state["final_rating"] = "Hold"
    spot = "Áp lực bán chưa lắng xuống." if vietnamese else "Demand remains patchy."
    futures = (
        "EMA20 và EMA50 cho tín hiệu trái chiều; RSI, ATR14 và MA20 cần xác nhận."
        if vietnamese
        else "EMA20 and EMA50 conflict; watch RSI, ATR14 and MA20 for confirmation."
    )
    counter = "Lực mua có thể quay lại." if vietnamese else "Demand could reappear."
    opportunity = (
        "Phục hồi nếu lực bán dịu đi."
        if vietnamese
        else "A recovery is plausible if selling fades."
    )
    near = "Chờ nến đóng phá biên." if vietnamese else "Range unless a closed breakout holds."
    state["spot_advisor_data"] = SpotAdvisor(
        rationale=spot,
        next_steps="<img src=x onerror=alert()>",
        contrary_evidence="Risk if demand fades.",
        hold_cash_condition="Demand fails to improve.",
        reduction_condition="Sellers regain control.",
    ).model_dump_json()
    data = json.loads(state["crypto_futures_outlook_data"])
    data["rationale"] = futures
    data["primary_scenario"]["rationale"] = opportunity
    data["counter_scenario"]["rationale"] = counter
    session = (
        "Cần lực nối tiếp trong phiên."
        if vietnamese
        else "Follow-through still needs confirmation."
    )
    swing = "Xu hướng ngày còn yếu." if vietnamese else "Daily regime remains fragile."
    data["horizons"] = {"near_1_4h": near, "session_4_24h": session, "swing_1_7d": swing}
    location = (
        "Cản gần giới hạn dư địa hồi."
        if vietnamese
        else "Nearby resistance limits room for recovery."
    )
    data["opportunity"] = {
        "quality": "conditional",
        "priority": "long",
        "scenario": "breakout_long",
        "rationale": location,
    }
    state["crypto_futures_outlook_data"] = json.dumps(data)
    state["market_report"] = "Distinct research narrative about liquidity."
    context = report_context(
        TradingMemoryLog({"memory_log_path": str(tmp_path / "empty.md")}), state
    )
    assert context is not None
    review = PriorCallReview(
        symbol="BTCUSDT",
        created_at=datetime(2024, 4, 29, tzinfo=UTC),
        completed_at=None,
        previous="balanced",
        current="short_leaning",
        review_point="next_4h_close",
        prices=None,
    )
    context = context.model_copy(update={"prior_call_review": review})
    language = "Vietnamese" if vietnamese else "English"
    output = tmp_path / "report"

    saved = write_report_tree(
        state, "BTCUSDT", output, settings={"output_language": language}, report_context=context
    )

    assert saved == output / "complete_report.md"
    for suffix in ("md", "html"):
        main = unescape((output / f"complete_report.{suffix}").read_text(encoding="utf-8"))
        full = (output / f"full_research.{suffix}").read_text(encoding="utf-8")
        assert main.count("Spot Action: NO TRADE") == 1
        assert main.index("Spot Action: NO TRADE") < main.index(spot)
        assert all(
            text in main
            for text in (spot, futures, opportunity, counter, near, session, swing, "WAIT")
        )
        assert ("Giữ nguyên vị thế hiện có" if held else "No current holding; stay flat") in main
        assert ("Sellers regain control." if held else "Demand fails to improve.") in main
        assert ("Demand fails to improve." if held else "Sellers regain control.") not in main
        assert ("không chấm đúng sai" if vietnamese else "not a forecast verdict") in main
        assert ("không phải kỳ dự báo" if vietnamese else "not forecast duration") in main
        assert location in main
        assert (
            "Cơ hội theo AI (chỉ tham khảo): cần xác nhận; Long khi phá kháng cự"
            if vietnamese
            else "AI opportunity (reference only): conditional; watch breakout Long"
        ) in main
        assert (
            "Kịch bản Futures thay thế / điều kiện đổi nhận định"
            if vietnamese
            else "Alternative Futures scenario / what changes the view"
        ) in main
        assert "999999" not in main and "onerror" not in main
        assert all(f"{level}{',00' if vietnamese else '.00'} USDT" in main for level in (199, 201))
        assert ("Mốc tham chiếu 4h gần nhất" if vietnamese else "Nearby 4h reference") in main
        if held:
            assert "500.00 USD" in main and "20.00%" in main
            assert "Tài sản giảm 10%: tổn thất 50.00 USD; danh mục giảm 2.00%" in main
            assert "Tài sản giảm 5%" not in main and "Tài sản giảm 20%" not in main
        else:
            assert "Spot downside sensitivity" not in main
        assert "Distinct research narrative" not in main and "Distinct research narrative" in full
        assert "prior_20" not in main and "non-executable" in full
    assert (output / "0_details" / "decision.md").is_file()


def test_missing_or_invalid_advice_and_legacy_outlook_restore_full_summary(tmp_path: Path) -> None:
    state = state_for_outlook()
    state["spot_advisor_data"] = SpotAdvisor(rationale="Regime remains mixed.").model_dump_json()
    enriched = json.loads(state["crypto_futures_outlook_data"])
    enriched["horizons"] = {
        "near_1_4h": "EMA20 at 999999",
        "session_4_24h": None,
        "swing_1_7d": None,
    }
    state["crypto_futures_outlook_data"] = json.dumps(enriched)
    write_report_tree(state, "BTCUSDT", tmp_path)
    for suffix in ("md", "html"):
        assert "999999" not in (tmp_path / f"complete_report.{suffix}").read_text(encoding="utf-8")
    legacy = json.loads(state["crypto_futures_outlook_data"])
    del legacy["horizons"]
    state["crypto_futures_outlook_data"] = json.dumps(legacy)
    state["spot_advisor_data"] = "{"

    write_report_tree(state, "BTCUSDT", tmp_path)

    assert not (tmp_path / "0_details" / "decision.md").exists()
    for suffix in ("md", "html"):
        main = (tmp_path / f"complete_report.{suffix}").read_text(encoding="utf-8")
        assert "AI Market Advisor" not in main
        assert "Futures Reference Outlook" in main and "Deterministic Decision" in main
    del state["crypto_futures_outlook_data"]
    del state["spot_advisor_data"]
    write_report_tree(state, "BTCUSDT", tmp_path)
    assert not (tmp_path / "8_futures_outlook" / "outlook.md").exists()


def test_saved_advisor_keeps_dec30_futures_prose_with_unsupported_sentences_omitted(
    tmp_path: Path,
) -> None:
    state = state_for_outlook()
    data = json.loads(state["crypto_futures_outlook_data"])
    approved_rationale = (
        "Chờ xác nhận: nến ngày và 4h đóng dưới EMA20 nhưng nến 4h chưa đóng dưới đáy "
        "trước, nến 1h vẫn trong biên 20 nến trước. Rủi ro lớn nhất là phá đáy theo xu hướng "
        "giảm khung ngày. Khi nến 1h tiếp theo đóng, kiểm tra cả hai biên."
    )
    unsupported = (
        "Bối cảnh thu thập sau thời điểm đánh giá: OI tăng trong 4 giờ đến 04:00 UTC ngày "
        "30/12, không cho biết hướng; lúc 04:35 UTC, số tài khoản long nhiều hơn short, "
        "không phản ánh giá trị danh nghĩa. Riêng ETHBTC giao ngay giảm trong ngày 29/12 UTC."
    )
    near = "Nếu nến 1h đóng ngoài biên 20 nến trước, cân bằng ngắn hạn bị phá vỡ."
    counter = (
        "Nến ngày đóng dưới EMA20, EMA20 dưới EMA50 và nến 4h đóng dưới EMA20. Nếu nến 1h "
        "đóng dưới đáy 20 nến trước rồi nến 4h đóng dưới đáy trước, nhận định cân bằng mất "
        "hiệu lực vì cả hai khung xác nhận xu hướng giảm của khung ngày."
    )
    data["rationale"] = f"{approved_rationale} {unsupported}"
    data["primary_scenario"]["rationale"] = (
        "Mức giá chưa kiểm chứng "
        + "có thể thay đổi " * 21
        + "ở 999999.99 USDT. Khi đó lực mua có thể quay lại. <img src=x onerror=alert()>"
    )
    data["counter_scenario"]["rationale"] = counter
    data["horizons"] = {"near_1_4h": near, "session_4_24h": None, "swing_1_7d": None}
    state["crypto_futures_outlook_data"] = json.dumps(data)
    state["spot_advisor_data"] = SpotAdvisor(
        rationale="Spot xét biên 20 nến trước."
    ).model_dump_json()

    write_report_tree(state, "BTC-USD", tmp_path, settings={"output_language": "Vietnamese"})

    for suffix in ("md", "html"):
        text = unescape((tmp_path / f"complete_report.{suffix}").read_text(encoding="utf-8"))
        for prose in (approved_rationale, near, counter):
            assert prose in text
        assert "Cơ hội có điều kiện: chưa có nhận định hiển thị" in text
        for withheld in (
            "04:35 UTC",
            "29/12 UTC",
            "Mức giá chưa kiểm chứng",
            "Khi đó lực mua có thể quay lại.",
            "999999.99",
            "onerror",
            "Spot xét biên",
        ):
            assert withheld not in text
    assert "Kịch bản chính / bằng chứng" in (tmp_path / "full_research.md").read_text(
        encoding="utf-8"
    )
    assert json.loads((tmp_path / "evidence/crypto_futures_outlook.json").read_bytes()) == data


def test_saved_advisor_keeps_only_evidence_matched_closed_candle_clocks(tmp_path: Path) -> None:
    state = state_for_outlook()
    data = json.loads(state["crypto_futures_outlook_data"])
    approved = "The 1h candle closed at 00:00 UTC within the prior 20 bars."
    localized = "Nến 4h đóng lúc 07:00 ICT."
    data["horizons"] = {
        "near_1_4h": (
            f"{approved} {localized} The 1h candle closed at 00:37 UTC. "
            "That close confirms the breakout. The 4h candle closed at 07:00 UTC. "
            "The range spans the prior 21 bars."
        ),
        "session_4_24h": "The 4h candle closed at 07:00 UTC.",
        "swing_1_7d": "The range spans the prior 21 bars.",
    }
    state["crypto_futures_outlook_data"] = json.dumps(data)
    state["spot_advisor_data"] = SpotAdvisor(rationale=approved).model_dump_json()

    saved = write_report_tree(state, "BTC-USD", tmp_path)

    text = saved.read_text(encoding="utf-8")
    assert text.count(approved) == 1
    assert localized in text
    assert "That close confirms the breakout." not in text
    assert "00:37 UTC" not in text and "07:00 UTC" not in text and "prior 21 bars" not in text


@pytest.mark.parametrize(
    "blocked",
    [
        "Recovery needs confirmation, e.g. a close above 98765 USDT.",
        "Recovery is possible only if <em>demand holds</em>.",
        "Recovery needs " + "sustained demand and " * 14 + "follow-through.",
    ],
    ids=["inline-number", "inline-markup", "remaining-budget"],
)
def test_saved_advisor_stops_at_first_unsafe_or_unfit_sentence(
    tmp_path: Path, blocked: str
) -> None:
    state = state_for_outlook()
    data = json.loads(state["crypto_futures_outlook_data"])
    lead = "Liquidity remains weak and sellers still control the market."
    tail = "Only then would the rebound be confirmed."
    data["rationale"] = f"{lead} {blocked} {tail}"
    state["crypto_futures_outlook_data"] = json.dumps(data)
    state["spot_advisor_data"] = SpotAdvisor(
        rationale="Spot demand remains patchy."
    ).model_dump_json()

    saved = write_report_tree(state, "BTC-USD", tmp_path)

    line = next(line for line in saved.read_text(encoding="utf-8").splitlines() if lead in line)
    assert line == f"- Futures view: {lead}"


def test_normal_results_root_contains_saved_market_advisor_report(tmp_path: Path) -> None:
    state = state_for_outlook()
    state["trade_date"] = "2024-04-30"
    state["spot_advisor_data"] = SpotAdvisor(rationale="Depth remains limited.").model_dump_json()

    class SavedRun(RunReports):
        config = {"results_dir": str(tmp_path)}
        selected_analysts: tuple[str, ...] = ()
        memory_log = TradingMemoryLog({"memory_log_path": str(tmp_path / "absent.md")})

    report = SavedRun().save_reports(state, "BTCUSDT")

    assert report.parent.parent == tmp_path / "reports"
    assert "AI Market Advisor" in report.read_text(encoding="utf-8")
    assert (report.parent / "complete_report.html").is_file()


def test_saved_late_advisor_keeps_frozen_candle_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cutoff = datetime(2024, 5, 1, 0, 10, tzinfo=UTC)
    observed = cutoff + WATCH_SAFETY_LAG

    class LateClock(datetime):
        @classmethod
        def now(cls, tz=None) -> datetime:
            return datetime(2024, 5, 1, 1, 5, tzinfo=UTC).astimezone(tz)

    monkeypatch.setattr(reporting, "datetime", LateClock)
    source = snapshot().model_copy(
        update={
            "as_of": None,
            "cutoff": cutoff,
            "observable_at": observed,
            "server_time": observed,
        }
    )
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "trade_date": "2024-05-01",
        "spot_advisor_data": SpotAdvisor(rationale="Liquidity remains shallow.").model_dump_json(),
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": evaluate_watch(source).model_dump_json(),
    }

    write_report_tree(state, "BTC-USD", tmp_path)

    for suffix in ("md", "html"):
        text = (tmp_path / f"complete_report.{suffix}").read_text(encoding="utf-8")
        assert text.count("Candle freshness warning:") == 1
        assert "2024-05-01 01:00 UTC was due by report creation" in text
        assert "Candle availability was not checked" in text
        assert "the 1h trigger is unconfirmed" in text


def test_spot_only_advisor_saves_without_watch_or_decision(tmp_path: Path) -> None:
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "spot_advisor_data": SpotAdvisor(
            rationale="Pressure is easing. Consider recovery only if <em>demand holds</em>. "
            "That would confirm it."
        ).model_dump_json(),
    }

    saved = write_report_tree(state, "BTC-USD", tmp_path)

    text = saved.read_text(encoding="utf-8")
    assert "Pressure is easing." in text and "Spot Action: unavailable" in text
    assert "Consider recovery" not in text and "That would confirm it." not in text
    assert "Candle freshness warning:" not in text


def test_advisor_reports_verified_close_above_prior_frozen_resistance(tmp_path: Path) -> None:
    source = snapshot()
    daily, four, hourly = source.series
    prior_cutoff = datetime(2024, 4, 30, 23, tzinfo=UTC)
    prior = source.model_copy(
        update={
            "as_of": prior_cutoff,
            "cutoff": prior_cutoff,
            "observable_at": prior_cutoff,
            "series": (
                daily.model_copy(update={"candles": daily.candles[:-1]}),
                four.model_copy(update={"candles": four.candles[:-1]}),
                hourly.model_copy(update={"candles": hourly.candles[:-1]}),
            ),
        }
    )
    latest = hourly.candles[-1].model_copy(update={"close": Decimal(203), "high": Decimal(204)})
    current = source.model_copy(
        update={
            "series": (
                daily,
                four,
                hourly.model_copy(update={"candles": (*hourly.candles[:-1], latest)}),
            )
        }
    )
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "trade_date": "2024-04-30",
        "spot_advisor_data": SpotAdvisor(rationale="Liquidity remains shallow.").model_dump_json(),
        "crypto_futures_watch_evidence": current.model_dump_json(),
        "crypto_futures_watch_data": evaluate_watch(current).model_dump_json(),
    }
    context = report_context(
        TradingMemoryLog({"memory_log_path": str(tmp_path / "empty.md")}), state
    )
    assert context is not None
    context = context.model_copy(
        update={"prior_level_observation": observe_prior_levels(prior, current)}
    )

    saved = write_report_tree(state, "BTC-USD", tmp_path, report_context=context)

    text = saved.read_text(encoding="utf-8")
    assert "frozen prior resistance 201.00 USDT; close above (+2.00 USDT)" in text
    assert "Nearby 4h reference" not in text
