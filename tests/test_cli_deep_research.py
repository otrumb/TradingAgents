import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel
from typer.testing import CliRunner

from cli import display, main, run, selections
from cli.research_metrics import SIDECAR_NAME
from tests import test_graph_end_to_end
from tests.test_futures_outlook import payload, snapshot
from tests.test_graph_end_to_end import ScriptedModel, _Client
from tradingagents.agents.schemas import PortfolioDecision, PortfolioRating, SpotAdvisor
from tradingagents.dataflows.crypto_spot_models import SpotPriceContext
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook
from tradingagents.graph import run_decisions, run_reports, setup, trading_graph
from tradingagents.memory.settlement import Settlement
from tradingagents.spot_decision import SpotAllocation


def test_unattended_deep_research_keeps_same_second_reports_and_scopes_logging(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name, value in {
        "OUTPUT_LANGUAGE": "English",
        "LLM_PROVIDER": "openai",
        "QUICK_THINK_LLM": "fake",
        "MAX_DEBATE_ROUNDS": "1",
        "MAX_RISK_ROUNDS": "1",
    }.items():
        monkeypatch.setenv(f"TRADINGAGENTS_{name}", value)
    for key, value in {
        "results_dir": str(tmp_path),
        "data_cache_dir": str(tmp_path / "cache"),
        "memory_log_path": str(tmp_path / "journal.md"),
        "llm_provider": "openai",
        "output_language": "English",
        "max_debate_rounds": 1,
        "max_risk_discuss_rounds": 1,
    }.items():
        monkeypatch.setitem(run.DEFAULT_CONFIG, key, value)
    monkeypatch.setattr(selections, "_check_tier_providers", Mock())
    monkeypatch.setattr(selections, "load_last_run", dict)
    monkeypatch.setattr(selections.updates, "enabled", lambda: False)
    monkeypatch.setattr(run.sys, "stdin", None)
    monkeypatch.setattr(run.typer, "prompt", Mock(side_effect=AssertionError("unexpected prompt")))
    watch = snapshot()
    debate_evidence = "Thin order books amplify reversals."
    monkeypatch.setattr(test_graph_end_to_end, "TEXT", debate_evidence)
    spot_view = "Thin liquidity favors patience."
    futures_view = "Range until a closed breakout."
    pm = Mock(
        return_value=PortfolioDecision(
            rating=PortfolioRating.HOLD,
            executive_summary="Keep exposure unchanged.",
            investment_thesis="Liquidity remains thin.",
            spot_advisor=SpotAdvisor(rationale=spot_view, holding_horizon="six months"),
        )
    )
    response = payload(watch)
    response["horizons"] = {
        "near_1_4h": futures_view,
        "session_4_24h": None,
        "swing_1_7d": None,
    }
    futures = Mock(return_value=FuturesReferenceOutlook.model_validate(response))

    class DeepResearchModel(ScriptedModel):
        def with_structured_output(self, schema: type[BaseModel]) -> RunnableLambda:
            if schema is PortfolioDecision:
                return RunnableLambda(pm)
            if schema is FuturesReferenceOutlook:
                return RunnableLambda(futures)
            return super().with_structured_output(schema)

    model = DeepResearchModel(structured=True)
    monkeypatch.setattr(trading_graph, "create_tier_client", lambda *a, **k: _Client(model))
    monkeypatch.setattr(
        trading_graph.TradingAgentsGraph, "settle_all_pending", lambda self, wait: Settlement()
    )
    monkeypatch.setattr(
        trading_graph, "collect_spot_prices", lambda request: SpotPriceContext(asset=request.asset)
    )
    monkeypatch.setattr(
        trading_graph.TradingAgentsGraph, "resolve_instrument_context", Mock(return_value="BTC")
    )
    monkeypatch.setattr(run_decisions, "collect_watch", Mock(return_value=watch))
    for name, key in {
        "market": "market_report",
        "crypto": "crypto_report",
        "news": "news_report",
        "sentiment": "sentiment_report",
    }.items():

        def factory(llm, key=key):
            return lambda state: {key: "evidence", "messages": [AIMessage(content="evidence")]}

        monkeypatch.setattr(setup, f"create_{name}_analyst", factory)
    buffer = display.MessageBuffer()
    for module in (run, display):
        monkeypatch.setattr(module, "message_buffer", buffer)
    statuses = []
    monkeypatch.setattr(
        run, "update_display", lambda *args, **kwargs: statuses.append(buffer.agent_status.copy())
    )
    tick = datetime(2026, 12, 30, tzinfo=UTC)
    completed_at = datetime(2024, 5, 1, tzinfo=UTC) + timedelta(seconds=300)
    monkeypatch.setattr(run, "datetime", Mock(now=Mock(return_value=completed_at)))
    monkeypatch.setattr(
        run, "time", Mock(time=run.time.time, monotonic=Mock(side_effect=[10, 35, 55, 81]))
    )
    monkeypatch.setattr(
        run_reports,
        "datetime",
        Mock(now=Mock(side_effect=(tick + timedelta(microseconds=i) for i in range(6)))),
    )
    book = tmp_path / "book.json"
    book.write_text(
        json.dumps(
            {
                "currency": "USD",
                "positions": [{"ticker": "BTC-USD", "quantity": 2}],
                "advisory_profile": {"horizon": "six months"},
            }
        ),
        encoding="utf-8",
    )
    command = [
        "--ticker",
        "BTC-USD",
        "--date",
        "2024-04-30",
        "--analysts",
        "market,crypto,news,sentiment",
        "--portfolio",
        str(book),
        "--save",
        "--no-show",
        "--no-checkpoint",
    ]

    allocations = []
    original = trading_graph.TradingAgentsGraph.create_run_state

    def capture(graph, *args):
        state = original(graph, *args)
        allocations.append(SpotAllocation.model_validate_json(state["spot_allocation_data"]))
        assert "six months" in state["portfolio_context"]
        return state

    with patch.object(trading_graph.TradingAgentsGraph, "create_run_state", capture):
        for _ in range(2):
            result = CliRunner().invoke(main.app, command)
            assert result.exit_code == 0, (result.output, result.exception)
            assert "Report saved to:" in result.output

    measurements = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in tmp_path.glob("reports/*/evidence/report_measurements.json")
    ]
    assert len(measurements) == 2
    assert {item.get("saved_run_created_at") for item in measurements} == {
        None,
        "2026-12-30T00:00:00.000001Z",
    }
    assert all(item["snapshot"]["trade_date"] == "2024-04-30" for item in measurements)
    sidecars = list(tmp_path.glob(f"reports/*/{SIDECAR_NAME}"))
    assert len(sidecars) == 2
    summaries = []
    for sidecar in sidecars:
        text = sidecar.read_text(encoding="utf-8")
        assert all(prose not in text for prose in (debate_evidence, spot_view, futures_view))
        summary = json.loads(text)
        summaries.append(summary)
        assert summary["pipeline_completed_at"] == completed_at.isoformat()
        assert set(summary["analyst_time_to_report_seconds"]) == {
            "market",
            "crypto",
            "news",
            "social",
        }
        assert summary["investment_debate"]["turns"] == 2
        assert summary["risk_debate"]["turns"] == 3
        assert summary["investment_debate"]["history_chars"] > len(debate_evidence)
        assert summary["risk_debate"]["history_chars"] > len(debate_evidence)
        assert summary["spot_advisor_structured_success"] is True
        assert summary["futures_outlook_structured_success"] is True
        assert summary["frozen_data_age_seconds"] == {"futures_watch_latest_1h_close": 300.001}
        assert summary["observed_token_usage"]["input_tokens"] is None
        assert summary["observed_token_usage"]["output_tokens"] is None
    assert {item["pipeline_elapsed_seconds"] for item in summaries} == {25, 26}
    assert [allocation.held_quantity for allocation in allocations] == [2, 2]
    assert any(status["Bull Researcher"] == "in_progress" for status in statuses)
    assert any(status["Trader"] == "in_progress" for status in statuses)
    assert set(statuses[-1].values()) == {"completed"}
    log = tmp_path / "BTC-USD" / "2024-04-30" / "message_tool.log"
    contents = log.read_text(encoding="utf-8")
    assert contents.count("Completed analysis for 2024-04-30") == 2
    buffer.add_message("System", "outside the run")
    assert log.read_text(encoding="utf-8") == contents
    state_log = tmp_path / "BTC-USD/TradingAgentsStrategy_logs/full_states_log_2024-04-30.json"
    assert json.loads(state_log.read_text(encoding="utf-8"))["final_rating"] == "Hold"
    assert (tmp_path / "journal.md").is_file()

    assert (len(model.calls), pm.call_count, futures.call_count) == (14, 2, 2)
    for call in pm.call_args_list:
        assert f"Conservative Analyst: {debate_evidence}" in call.args[0]
        assert "six months" in call.args[0]
    for report in (tmp_path / "reports").iterdir():
        for suffix in ("md", "html"):
            complete = (report / f"complete_report.{suffix}").read_text(encoding="utf-8")
            research = (report / f"full_research.{suffix}").read_text(encoding="utf-8")
            for text in (
                "AI Market Advisor",
                "Spot Action: NO TRADE",
                "WAIT",
                spot_view,
                futures_view,
            ):
                assert text in complete
            assert "Holding horizon: six months" in complete
            assert "Bull Researcher" in research and "Conservative Analyst" in research
            assert debate_evidence in research and debate_evidence not in complete
