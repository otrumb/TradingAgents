import json
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_crypto_forecast import STAMP, forecast, series
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WATCH_SAFETY_LAG, WatchSeries, WatchSnapshot
from tradingagents.forecast_journal import run_facts, settle_forecasts
from tradingagents.graph.propagation import Propagator
from tradingagents.graph.run_reports import RunReports
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.memory import TradingMemoryLog
from tradingagents.report_delta import ReportSnapshot, WatchDetails
from tradingagents.report_measurements import report_context
from tradingagents.reporting import write_report_tree


def state() -> dict:
    cutoff = STAMP + timedelta(hours=169)
    snapshot = WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        cutoff=cutoff,
        as_of=cutoff,
        observable_at=cutoff + timedelta(seconds=4),
        server_time=None,
        series=(WatchSeries(interval="1d"), WatchSeries(interval="4h"), series(169)),
    )
    return {
        "asset_type": "crypto",
        "company_of_interest": "BTCUSDT",
        "trade_date": "2026-01-08",
        "final_rating": "Hold",
        "crypto_futures_watch_evidence": snapshot.model_dump_json(),
        "crypto_futures_watch_data": evaluate_watch(snapshot).model_dump_json(),
    }


@pytest.mark.parametrize("direction", ["long", "wait"])
def test_prior_forecast_settles_once_and_reports_exact_json(tmp_path: Path, direction: str) -> None:
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    item = forecast(direction)
    journal.store_decision(
        "BTCUSDT",
        "2026-01-01",
        "Rating: Buy",
        extensions={
            "report_snapshot": ReportSnapshot(
                ticker="BTCUSDT", trade_date=date(2026, 1, 1), rating="Buy"
            ).model_dump(mode="json"),
            "futures_forecast": item.model_dump(mode="json"),
        },
    )
    current = state()
    settle_forecasts(journal, current)
    before = (tmp_path / "journal.md").read_bytes()
    settle_forecasts(journal, current)
    assert (tmp_path / "journal.md").read_bytes() == before
    entry = journal.load_entries()[0]
    assert entry["futures_entry_assessment"]["status"] == (
        "wait" if direction == "wait" else "ready"
    )
    assert entry["futures_forecast"] == item.model_dump(mode="json")
    graph = SimpleNamespace(memory_log=journal, run_settings=lambda: {})
    RunReports.save_reports(graph, current, "BTCUSDT", tmp_path / "reports", html=False)
    evidence = json.loads((tmp_path / "reports/evidence/report_measurements.json").read_text())
    assert evidence["delta"]["rating"] == {"previous": "Buy", "current": "Hold"}
    assert evidence["aggregate"]["wait_count"] == (1 if direction == "wait" else 0)
    assert evidence["aggregate"]["non_overlapping_count"] == (0 if direction == "wait" else 1)
    assert evidence["aggregate"]["net_hit_rate"] == (None if direction == "wait" else "1")
    assert evidence["entries"][0]["reward_risk_status"] == (
        "unavailable_wait"
        if direction == "wait"
        else "unavailable_no_decision_time_perpetual_target"
    )
    assert (tmp_path / "reports/9_measurements/measurements.md").exists()
    write_report_tree(current, "BTCUSDT", tmp_path / "reports", html=False)
    assert not (tmp_path / "reports/evidence/report_measurements.json").exists()


@pytest.mark.parametrize("case", ["missing_entry", "other_ticker", "current_date"])
def test_unavailable_exact_prior_entry_never_persists_outcome(tmp_path: Path, case: str) -> None:
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    stamp = {
        "missing_entry": STAMP - timedelta(hours=1),
        "other_ticker": STAMP,
        "current_date": STAMP + timedelta(days=7),
    }[case]
    item = forecast(stamp=stamp)
    journal.store_decision(
        "BTC-USD" if case == "other_ticker" else "BTCUSDT",
        stamp.date().isoformat(),
        "Rating: Buy",
        extensions={"futures_forecast": item.model_dump(mode="json")},
    )
    settle_forecasts(journal, state())
    assert "futures_outcome" not in journal.load_entries()[0]
    assert "futures_entry_assessment" not in journal.load_entries()[0]
    context = report_context(journal, state())
    assert context is not None
    assert context.aggregate.completed_count == 0


@pytest.mark.parametrize("evidence", [None, ""])
def test_orphan_watch_records_and_reports_without_forecast(
    tmp_path: Path, evidence: str | None
) -> None:
    current = Propagator().create_initial_state("BTCUSDT", "2026-01-08", "crypto")
    current.update(state())
    current["final_trade_decision"] = "Rating: Hold"
    current["relative_bias_7d"] = "REVIEW"
    current["trader_investment_plan"] = ""
    current["investment_plan"] = ""
    if evidence is None:
        current.pop("crypto_futures_watch_evidence")
    else:
        current["crypto_futures_watch_evidence"] = evidence
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    graph = TradingAgentsGraph.__new__(TradingAgentsGraph)
    graph.memory_log = journal
    graph.config = {"results_dir": str(tmp_path)}
    graph.selected_analysts = ()

    graph.record_decision("BTCUSDT", "2026-01-08", current)
    graph.save_reports(current, "BTCUSDT", tmp_path / "reports", html=False)

    entry = journal.load_entries()[0]
    assert "futures_forecast" not in entry
    assert entry["report_snapshot"]["watch_action"] is None
    assert entry["report_snapshot"]["watch_details"] is None
    assert entry["report_snapshot"]["rating"] == "Hold"
    assert entry["report_snapshot"]["relative_bias"] == "REVIEW"
    measurements = json.loads((tmp_path / "reports/evidence/report_measurements.json").read_text())
    assert measurements["snapshot"]["watch_action"] is None
    assert measurements["entries"] == []
    assert measurements["scores"] == []
    assert measurements["aggregate"]["net_hit_rate"] is None
    assert (
        tmp_path / "BTCUSDT/TradingAgentsStrategy_logs/full_states_log_2026-01-08.json"
    ).exists()


def test_same_day_live_watch_keeps_frozen_forecast(tmp_path: Path) -> None:
    current = state()
    cutoff = STAMP + timedelta(hours=169)
    live = WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        cutoff=cutoff,
        as_of=None,
        observable_at=cutoff + WATCH_SAFETY_LAG + timedelta(seconds=1),
        server_time=cutoff + WATCH_SAFETY_LAG,
        series=(WatchSeries(interval="1d"), WatchSeries(interval="4h"), series(169)),
    )
    decision = evaluate_watch(live)
    current["crypto_futures_watch_evidence"] = live.model_dump_json()
    current["crypto_futures_watch_data"] = decision.model_dump_json()
    snapshot, frozen = run_facts(current)
    assert frozen is not None
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})

    journal.store_decision(
        "BTCUSDT",
        "2026-01-08",
        "Rating: Hold",
        extensions={
            "report_snapshot": snapshot.model_dump(mode="json"),
            "futures_forecast": frozen.model_dump(mode="json"),
        },
    )

    assert journal.load_entries()[0]["futures_forecast"]["decision"] == decision.model_dump(
        mode="json"
    )
    assert snapshot.watch_action == decision.action
    restored = ReportSnapshot.model_validate_json(
        json.dumps(journal.load_entries()[0]["report_snapshot"])
    )
    assert restored.watch_details == WatchDetails.from_decision(decision)
    assert restored.watch_details is not None
    assert tuple(item.signal for item in restored.watch_details.timeframes) == (
        decision.bias,
        decision.setup,
        decision.trigger,
    )
    assert (
        tuple(item.latest_close for item in restored.watch_details.timeframes)
        == decision.latest_closes
    )
    assert (
        tuple(item.latest_close_time for item in restored.watch_details.timeframes)
        == decision.latest_close_times
    )
    assert tuple(item.status for item in restored.watch_details.timeframes) == decision.statuses
    assert set(restored.watch_details.conditions) == set(decision.conditions)
