import json
from datetime import date, timedelta
from decimal import Decimal

import pytest

from tests.crypto_watch_fixtures import watch_wire as watch_wire, wire_rows
from tests.test_crypto_forecast import STAMP
from tests.test_forecast_integration import state as measurement_state
from tests.test_run_decisions import snapshot
from tradingagents.agents.schemas import PortfolioRating
from tradingagents.dataflows.crypto_watch import collect_watch
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import DURATIONS, WatchCondition, WatchRequest
from tradingagents.memory import TradingMemoryLog
from tradingagents.report_delta import ReportSnapshot, WatchDetails, compare_prior_report
from tradingagents.report_measurements import report_context
from tradingagents.reporting import _report_parts, write_report_tree
from tradingagents.spot_decision import SpotAllocation, derive_spot_action


def fields(text):
    return dict(
        line[2:].split(": ", 1)
        for line in text.splitlines()
        if line.startswith("- ") and ": " in line
    )


@pytest.mark.parametrize("ticker,held", [("BTC-USD", 0), ("ETH-USD", 2)])
def test_no_trade_summary_owns_authority_and_prose_cannot_supply_levels(tmp_path, ticker, held):
    allocation = SpotAllocation(ticker=ticker, held_quantity=Decimal(held))
    action = derive_spot_action(allocation, PortfolioRating.SELL)
    watch = snapshot(ticker.split("-")[0])
    decision = evaluate_watch(watch)
    prose = "Conditional buy above 98765; stop 87654; target 99999."
    state = {
        "asset_type": "crypto",
        "company_of_interest": ticker,
        "final_rating": "Sell",
        "spot_allocation_data": allocation.model_dump_json(),
        "spot_action_data": action.model_dump_json(),
        "crypto_futures_watch_evidence": watch.model_dump_json(),
        "crypto_futures_watch_data": decision.model_dump_json(),
        "market_report": "Volume remains weak.\n\n" + prose,
        "investment_debate_state": {"bull_history": prose, "bear_history": prose},
        "investment_plan": "**Recommendation**: Sell\n" + prose,
        "trader_investment_plan": "**Action**: Sell\n" + prose,
        "risk_debate_state": {"neutral_history": prose},
        "final_trade_decision": "**Rating**: Sell\n" + prose,
    }

    parts = _report_parts(state)
    summary = parts[0][2][0][2]
    parsed = fields(summary)
    assert parts[0][0] == "Decision Summary"
    assert parsed["Authority"] == "authoritative"
    assert parsed["Actionable surface"] == parts[0][0] + " only"
    assert parsed["Spot review authority"] == "non-executable"
    assert parsed["Spot review levels"].split()[0] == "unavailable"
    assert parsed["Futures authority"] == "watch-only"
    assert parsed["Spot Action"].split("; ") == [action.action, f"quantity {action.quantity}"]
    assert action.action == "NO TRADE" and action.quantity == 0
    assert parsed["Spot Position"].split(", ") == [ticker, f"{held} units"]
    assert parsed["Futures Watch"].split("; ")[0] == decision.action
    assert not {"98765", "87654", "99999"}.intersection(summary.split())
    for _heading, _folder, written in parts[1:]:
        for _agent, _filename, text in written:
            review = fields(text)
            assert review["Authority"] == "non-authoritative"
            assert review["Execution"] == "non-executable"
            assert review["Purpose"] == "for review only"
            assert review["Actionable surface"] == parsed["Actionable surface"]
    assert all("Volume remains weak." not in text for _, _, rows in parts for _, _, text in rows)

    path = write_report_tree(state, ticker, tmp_path, html=False)
    for _heading, folder, written in parts:
        for _agent, filename, text in written:
            saved = (tmp_path / folder / filename).read_text(encoding="utf-8")
            expected = text if folder == "0_summary" else "# Reference Appendix\n\n" + text
            assert saved == expected
    sections = path.read_text(encoding="utf-8").split("\n## ")[1:]
    assert fields(sections[0])["Authority"] == "authoritative"
    assert len(sections) == 2
    assert fields(sections[1])["Authority"] == "measurement-only"
    assert fields(sections[1])["Journal context"] == "unavailable"


def test_stock_report_retains_original_sections_and_content(tmp_path):
    state = {
        "asset_type": "stock",
        "company_of_interest": "AAPL",
        "market_report": "Stock evidence",
        "investment_plan": "Research plan",
        "trader_investment_plan": "Trade plan",
        "final_trade_decision": "**Rating**: Buy\nStock decision",
    }
    parts = _report_parts(state)
    assert [folder for _heading, folder, _written in parts] == [
        "1_analysts",
        "2_research",
        "3_trading",
        "5_portfolio",
    ]
    assert [written[0][2] for _heading, _folder, written in parts] == [
        state[key]
        for key in (
            "market_report",
            "investment_plan",
            "trader_investment_plan",
            "final_trade_decision",
        )
    ]
    write_report_tree(state, "AAPL", tmp_path, html=False)
    assert (tmp_path / "5_portfolio/decision.md").read_text() == state["final_trade_decision"]


def test_supported_altcoin_action_is_withheld_from_all_report_surfaces(tmp_path):
    state = {
        "asset_type": "crypto",
        "company_of_interest": "XRP-USD",
        "market_report": "Price fell 1%. If support breaks, short XRP at $1.",
    }

    write_report_tree(state, "XRP-USD", tmp_path, html=True)

    appendix = (tmp_path / "1_analysts" / "market.md").read_text(encoding="utf-8")
    assert "Price fell 1%." in appendix
    assert "short XRP at $1" not in appendix
    for path in (tmp_path / "complete_report.md", tmp_path / "complete_report.html"):
        text = path.read_text(encoding="utf-8")
        assert "Price fell 1%." not in text
        assert "short XRP at $1" not in text


@pytest.mark.parametrize("direction,signal", [(1, "long"), (-1, "short")])
def test_ready_futures_trigger_stays_watch_only(watch_wire, direction, signal):
    watch_wire["rows"] = {interval: wire_rows(interval, direction) for interval in DURATIONS}
    watch = collect_watch(WatchRequest(asset="BTC", timeout_seconds=7))
    decision = evaluate_watch(watch)
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "crypto_futures_watch_evidence": watch.model_dump_json(),
        "crypto_futures_watch_data": decision.model_dump_json(),
    }

    summary = _report_parts(state)[0][2][0][2]
    parsed = fields(summary)
    assert decision.action == f"consider_{signal}"
    assert parsed["Futures Watch"].split("; ")[0] == decision.action
    assert parsed["Futures authority"] == "watch-only"
    assert parsed["Spot Action"] == "unavailable"
    assert parsed["Spot review levels"].split()[0] == "unavailable"
    assert decision.conditions
    for condition in decision.conditions:
        assert f"{condition.interval} {condition.name}:" in summary


def test_wait_watch_deltas_render_typed_changes_without_spot_authority(tmp_path):
    current = measurement_state()
    current["company_of_interest"] = "BTC-USD"
    current["spot_allocation_data"] = SpotAllocation(
        ticker="BTC-USD", held_quantity=Decimal(0)
    ).model_dump_json()
    current["spot_action_data"] = derive_spot_action(
        SpotAllocation.model_validate_json(current["spot_allocation_data"]), PortfolioRating.HOLD
    ).model_dump_json()
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    context = report_context(journal, current)
    assert context is not None and context.snapshot.watch_details is not None
    details = context.snapshot.watch_details
    old = WatchCondition(
        interval="4h",
        name="pullback",
        observed=Decimal(1),
        comparison=">",
        threshold=Decimal(2),
        met=False,
        as_of=STAMP,
    )
    changed = old.model_copy(update={"observed": Decimal(3), "met": True})
    removed = old.model_copy(update={"name": "removed"})
    added = changed.model_copy(update={"name": "added"})
    previous = ReportSnapshot(
        ticker="BTC-USD",
        trade_date=date(2026, 1, 1),
        rating="Hold",
        watch_action="wait",
        watch_details=WatchDetails(timeframes=details.timeframes, conditions=(old, removed)),
    )
    frames = tuple(
        frame.model_copy(
            update={
                "signal": "long",
                "status": "ok",
                "latest_close": Decimal(123),
                "latest_close_time": STAMP + timedelta(hours=1),
            }
        )
        if frame.interval == "4h"
        else frame
        for frame in details.timeframes
    )
    now = context.snapshot.model_copy(
        update={
            "watch_details": WatchDetails(timeframes=frames, conditions=(changed, added)),
        }
    )
    context = context.model_copy(
        update={
            "snapshot": now,
            "delta": compare_prior_report(now, (previous,)),
            "watch_details_delta_status": "available",
        }
    )

    write_report_tree(current, "BTC-USD", tmp_path / "reports", html=False, report_context=context)

    evidence = json.loads((tmp_path / "reports/evidence/report_measurements.json").read_text())
    delta = evidence["delta"]
    assert evidence["authority"] == "measurement-only"
    assert evidence["watch_details_delta_status"] == "available"
    assert delta["watch_action"] == {"previous": "wait", "current": "wait"}
    frame = delta["watch_details"]["timeframes"][1]
    assert frame["current"]["signal"] == "long"
    assert frame["current"]["latest_close"] == "123"
    assert frame["current"]["status"] == "ok"
    conditions = {item["name"]: item for item in delta["watch_details"]["conditions"]}
    assert conditions["added"]["previous"] is None
    assert conditions["removed"]["current"] is None
    assert conditions["pullback"]["previous"]["met"] is False
    assert conditions["pullback"]["current"]["met"] is True
    text = (tmp_path / "reports/9_measurements/measurements.md").read_text()
    parsed = fields(text)
    assert parsed["Authority"] == "measurement-only"
    assert parsed["Futures entry quality"].split("; ")[0] == "watch-only"
    assert parsed["Watch 4h timeframe"].split("; ")[0] == "change=changed"
    for name, change in (("added", "added"), ("removed", "removed"), ("pullback", "changed")):
        assert parsed[f"Watch 4h {name}"].split("; ")[0] == f"change={change}"
    summary = fields((tmp_path / "reports/0_summary/decision.md").read_text())
    assert summary["Spot Action"].split("; ")[0] == "NO TRADE"
    assert summary["Authority"] == "authoritative"
