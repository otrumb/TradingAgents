from decimal import Decimal

import pytest

from tests.crypto_watch_fixtures import watch_wire as watch_wire, wire_rows
from tests.test_run_decisions import snapshot
from tradingagents.agents.schemas import PortfolioRating
from tradingagents.dataflows.crypto_watch import collect_watch
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import DURATIONS, WatchRequest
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
    assert len(sections) == 1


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
