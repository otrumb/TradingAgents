import copy
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from pydantic import BaseModel

from tests.test_graph_end_to_end import ScriptedModel, _Client
from tradingagents.agents.futures_outlook import create_futures_outlook
from tradingagents.agents.state import AgentState
from tradingagents.dataflows.crypto_models import SourceFailure
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSeries, WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import (
    FuturesReferenceOutlook,
    unavailable_outlook,
)
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph import setup, trading_graph
from tradingagents.graph.propagation import Propagator
from tradingagents.portfolio import PortfolioContext, Position
from tradingagents.spot_decision import calculate_spot_allocation


class ReferencePayload(BaseModel):
    provenance: str = "supplied-generator"


def initial_state(ticker: str = "SOLUSDT", asset_type: str = "crypto") -> AgentState:
    state = Propagator().create_initial_state(ticker, "2026-01-09", asset_type)
    state["spot_allocation_data"] = calculate_spot_allocation(
        PortfolioContext(positions=(Position(ticker=ticker, quantity=2, exit_on_sell=True),)),
        ticker,
    ).model_dump_json()
    if asset_type == "crypto":
        state["crypto_futures_watch_evidence"] = WatchSnapshot(
            asset=ticker.removesuffix("USDT"),
            symbol=ticker,
            cutoff=None,
            observable_at=None,
            server_time=None,
            as_of=None,
            clock_failure=SourceFailure(kind="unavailable", detail="test clock unavailable"),
            series=tuple(WatchSeries(interval=interval) for interval in ("1d", "4h", "1h")),
        ).model_dump_json()
        state["crypto_futures_watch_data"] = WatchDecision(
            asset=ticker.removesuffix("USDT"),
            symbol=ticker,
            as_of=None,
            cutoff=None,
            observable_at=None,
            reasons=("unavailable",),
        ).model_dump_json()
    return state


@pytest.fixture
def build_graph(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(
        setup,
        "create_market_analyst",
        lambda llm: (
            lambda state: {"market_report": "evidence", "messages": [AIMessage(content="evidence")]}
        ),
    )
    monkeypatch.setattr(
        trading_graph, "create_tier_client", lambda *args, **kwargs: _Client(ScriptedModel())
    )

    def build(*args):
        config = copy.deepcopy(DEFAULT_CONFIG)
        config.update(
            results_dir=str(tmp_path / "results"),
            data_cache_dir=str(tmp_path / "cache"),
            memory_log_path=str(tmp_path / "journal.md"),
        )
        return trading_graph.TradingAgentsGraph(
            selected_analysts=("market",),
            config=config,
            **({"futures_outlook_factory": args[0]} if args else {}),
        )

    return build


@pytest.mark.parametrize(
    "ticker,debug", [("BTCUSDT", False), ("SOLUSDT", False), ("ETHUSDT", True)]
)
def test_outlook_cannot_change_spot_rating_pm_or_journal(
    build_graph, monkeypatch, ticker: str, debug: bool
) -> None:
    seen = []

    def generate(state: AgentState) -> BaseModel:
        seen.append(copy.deepcopy(state))
        state["final_rating"] = "Sell"
        state["spot_action_data"] = "corrupted"
        state["final_trade_decision"] = "corrupted"
        state["risk_debate_state"]["history"] = "corrupted"
        return unavailable_outlook(
            WatchDecision.model_validate_json(state["crypto_futures_watch_data"]),
            "unsupported_provider",
        )

    journals = []
    results = []
    for factory in (None, lambda llm: generate):
        graph = build_graph(factory)
        graph.debug = debug
        monkeypatch.setattr(graph, "create_run_state", lambda *args: initial_state(ticker))
        monkeypatch.setattr(graph, "_log_state", lambda *args: None)
        journal = Mock()
        monkeypatch.setattr(graph.memory_log, "store_decision", journal)
        state, rating = graph._run_graph(ticker, "2026-01-09", "crypto")
        journals.append(journal.call_args)
        results.append((state, rating))

    baseline, generated = results
    assert generated[1] == baseline[1] == "Overweight"
    for field in ("spot_action_data", "final_trade_decision", "risk_debate_state"):
        assert generated[0][field] == baseline[0][field]
    assert journals[1].kwargs["rating"] == journals[0].kwargs["rating"]
    assert journals[1].kwargs["final_trade_decision"] == journals[0].kwargs["final_trade_decision"]
    assert (
        journals[1].kwargs["extensions"]["futures_forecast"]
        == journals[0].kwargs["extensions"]["futures_forecast"]
    )
    assert len(seen) == 1
    assert seen[0]["final_rating"] == "Overweight"
    assert seen[0]["spot_action_data"] == baseline[0]["spot_action_data"]
    assert (
        FuturesReferenceOutlook.model_validate_json(
            generated[0]["crypto_futures_outlook_data"]
        ).unavailable_reason
        == "unsupported_provider"
    )


@pytest.mark.parametrize("case", ["stock", "missing_watch", "disabled", "unavailable"])
def test_unsupported_or_unavailable_outlook_stays_absent(build_graph, case: str) -> None:
    state = initial_state("NVDA", "stock") if case == "stock" else initial_state()
    if case == "missing_watch":
        state.pop("crypto_futures_watch_data")
    generator = Mock(return_value=None)
    graph = build_graph(None if case == "disabled" else lambda llm: generator)

    result = graph.graph.invoke(state)

    assert not result.get("crypto_futures_outlook_data")
    assert generator.call_count == (1 if case == "unavailable" else 0)
    assert result["final_rating"] == "Overweight"
    assert ("crypto_futures_outlook_data" in state) == (case != "stock")


@pytest.mark.parametrize("disabled", [False, True])
def test_constructor_default_factory_stores_unavailable_without_changing_decisions(
    build_graph, monkeypatch: pytest.MonkeyPatch, disabled: bool
) -> None:
    factory = Mock(side_effect=create_futures_outlook)
    monkeypatch.setattr(trading_graph, "create_futures_outlook", factory)
    baseline = build_graph(None).graph.invoke(initial_state("BTCUSDT"))
    graph = build_graph(None) if disabled else build_graph()

    result = graph.graph.invoke(initial_state("BTCUSDT"))

    assert factory.call_count == (0 if disabled else 1)
    if disabled:
        assert not result.get("crypto_futures_outlook_data")
    else:
        factory.assert_called_once_with(graph.quick_thinking_llm)
        outlook = FuturesReferenceOutlook.model_validate_json(result["crypto_futures_outlook_data"])
        assert (outlook.asset, outlook.status, outlook.unavailable_reason) == (
            "BTC",
            "unavailable",
            "unsupported_provider",
        )
    for field in ("spot_action_data", "final_rating", "final_trade_decision"):
        assert result[field] == baseline[field]


def test_old_checkpoint_resumes_after_pm_and_reuses_saved_outlook(
    build_graph, tmp_path: Path
) -> None:
    generator = Mock(return_value=ReferencePayload())
    graph = build_graph(lambda llm: generator)
    state = initial_state()
    state.pop("crypto_futures_outlook_data")
    config = {"configurable": {"thread_id": "old-checkpoint"}}
    path = str(tmp_path / "outlook.sqlite")
    with SqliteSaver.from_conn_string(path) as saver:
        compiled = graph.workflow.compile(checkpointer=saver, interrupt_after=["Portfolio Manager"])
        pm_state = compiled.invoke(state, config)
        assert "crypto_futures_outlook_data" not in pm_state
        generator.assert_not_called()

    with SqliteSaver.from_conn_string(path) as saver:
        compiled = graph.workflow.compile(checkpointer=saver)
        completed = compiled.invoke(None, config)
        saved = completed["crypto_futures_outlook_data"]
        assert generator.call_count == 1
        assert compiled.invoke(None, config)["crypto_futures_outlook_data"] == saved
        compiled.update_state(config, completed, as_node="Portfolio Manager")
        reused = compiled.invoke(None, config)

    assert reused["crypto_futures_outlook_data"] == saved
    assert reused["spot_action_data"] == pm_state["spot_action_data"]
    assert reused["final_trade_decision"] == pm_state["final_trade_decision"]
    assert generator.call_count == 1
