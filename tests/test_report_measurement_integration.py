import json
from datetime import timedelta
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Literal

import pytest

from tests.test_crypto_forecast import STAMP, bar, forecast
from tests.test_forecast_integration import state
from tradingagents.dataflows.crypto_forecast_models import FuturesForecast
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchSeries, WatchSnapshot
from tradingagents.dataflows.crypto_watch_scenario_models import TargetCandidate
from tradingagents.memory import TradingMemoryLog
from tradingagents.report_measurements import (
    measurement_parts,
    report_context,
    write_measurement_evidence,
)

LEGACY_FORECAST = """{
  "decision": {
    "asset": "BTC", "symbol": "BTCUSDT",
    "as_of": "2026-01-01T00:00:00Z", "cutoff": "2026-01-01T00:00:00Z",
    "observable_at": "2026-01-01T00:00:00Z",
    "bias": "long", "setup": "long", "trigger": "long", "action": "consider_long",
    "statuses": ["ok", "ok", "ok"],
    "hypothetical": {
      "direction": "long", "decision_as_of": "2026-01-01T00:00:00Z",
      "observable_at": "2026-01-01T00:00:00Z", "invalidation": "90",
      "swing_start": "2025-12-31T08:00:00Z", "swing_end": "2025-12-31T20:00:00Z",
      "confirmed_at": "2025-12-31T23:59:59.999000Z"
    }
  }
}"""
LEGACY_SNAPSHOT = {
    "ticker": "BTCUSDT",
    "trade_date": "2026-01-01",
    "rating": "Buy",
    "watch_action": "consider_long",
}


def store(journal: TradingMemoryLog, item: FuturesForecast) -> None:
    journal.store_decision(
        "BTCUSDT",
        "2026-01-01",
        "Rating: Buy",
        extensions={
            "report_snapshot": LEGACY_SNAPSHOT,
            "futures_forecast": item.model_dump(mode="json"),
        },
    )


@pytest.mark.parametrize("direction", ["long", "short"])
@pytest.mark.parametrize("reward,worth", [("20", "worthwhile"), ("19.99", "not_worthwhile")])
def test_frozen_perpetual_target_exact_ratio_and_threshold(
    tmp_path: Path, direction: Literal["long", "short"], reward: str, worth: str
) -> None:
    item = forecast(direction)
    document = json.loads(item.model_dump_json())
    sign = Decimal(1 if direction == "long" else -1)
    candidate = TargetCandidate(
        symbol="BTCUSDT",
        price=Decimal(100) + sign * Decimal(reward),
        basis="high" if direction == "long" else "low",
        open_time=STAMP - timedelta(hours=4),
        close_time=STAMP - timedelta(milliseconds=1),
    )
    document["decision"]["latest_closes"] = [None, None, "100"]
    document["decision"]["hypothetical"]["target_candidate"] = candidate.model_dump(mode="json")
    item = FuturesForecast.model_validate_json(json.dumps(document))
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    store(journal, item)
    current = state()
    current["market_report"] = "spot target 999999"
    current["crypto_spot_price"] = "999999"
    with localcontext() as decimal_context:
        decimal_context.prec = 3
        context = report_context(journal, current)
    assert context is not None
    quality = context.entries[0]
    assert quality.target_candidate == candidate
    assert quality.reward == Decimal(reward)
    assert quality.risk == Decimal(10)
    assert quality.reward_risk == Decimal("2" if reward == "20" else "1.999")
    assert quality.reward_risk_status == "available"
    assert quality.entry_worth == worth
    write_measurement_evidence(tmp_path, context)
    evidence = json.loads((tmp_path / "evidence/report_measurements.json").read_text())
    assert evidence["entries"][0]["target_candidate"] == candidate.model_dump(mode="json")
    assert evidence["entries"][0]["reward_risk"] == str(quality.reward_risk)


@pytest.mark.parametrize(
    "direction,opening,target,status",
    [
        ("wait", "100", None, "unavailable_wait"),
        ("long", None, "120", "unavailable_missing_entry"),
        ("long", "90", "120", "unavailable_invalid_geometry"),
        ("short", "110", "80", "unavailable_invalid_geometry"),
        ("long", "120", "120", "unavailable_target_not_favorable_at_entry"),
        ("long", "121", "120", "unavailable_target_not_favorable_at_entry"),
        ("short", "80", "80", "unavailable_target_not_favorable_at_entry"),
        ("short", "79", "80", "unavailable_target_not_favorable_at_entry"),
    ],
)
def test_entry_quality_unavailable_reasons(
    tmp_path: Path,
    direction: Literal["long", "short", "wait"],
    opening: str | None,
    target: str | None,
    status: str,
) -> None:
    document = json.loads(forecast(direction).model_dump_json())
    if target is not None:
        document["decision"]["latest_closes"] = [None, None, "100"]
        document["decision"]["hypothetical"]["target_candidate"] = TargetCandidate(
            symbol="BTCUSDT",
            price=Decimal(target),
            basis="low" if direction == "short" else "high",
            open_time=STAMP - timedelta(hours=4),
            close_time=STAMP - timedelta(milliseconds=1),
        ).model_dump(mode="json")
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    store(journal, FuturesForecast.model_validate_json(json.dumps(document)))
    current = state()
    snapshot = WatchSnapshot.model_validate_json(current["crypto_futures_watch_evidence"])
    hourly = WatchSeries(
        interval="1h",
        candles=() if opening is None else (bar(STAMP, (opening, "130", "70", "100")),),
    )
    snapshot = snapshot.model_copy(update={"series": (*snapshot.series[:2], hourly)})
    current["crypto_futures_watch_evidence"] = snapshot.model_dump_json()
    current.pop("crypto_futures_watch_data")
    context = report_context(journal, current)
    assert context is not None
    assert context.entries[0].reward_risk_status == status
    assert context.entries[0].entry_worth == "unavailable"
    assert context.entries[0].reward_risk is None


def test_literal_legacy_forecast_and_snapshot_never_backfill(tmp_path: Path) -> None:
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    journal.store_decision(
        "BTCUSDT",
        "2026-01-01",
        "Rating: Buy; target 120",
        extensions={
            "report_snapshot": LEGACY_SNAPSHOT,
            "futures_forecast": json.loads(LEGACY_FORECAST),
        },
    )
    before = (tmp_path / "journal.md").read_bytes()
    context = report_context(journal, state())
    assert context is not None and context.delta is not None
    assert context.entries[0].target_candidate is None
    assert context.entries[0].reward_risk_status == "unavailable_no_decision_time_perpetual_target"
    assert context.delta.watch_details is None
    assert context.watch_details_delta_status == "unavailable_missing_comparable_watch_details"
    assert (tmp_path / "journal.md").read_bytes() == before


def test_report_evidence_keeps_horizon_compatibility_separate_from_stop(tmp_path: Path) -> None:
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    store(journal, forecast())
    current = state()
    snapshot = WatchSnapshot.model_validate_json(current["crypto_futures_watch_evidence"])
    hourly = snapshot.series[2]
    touch = bar(STAMP, ("100", "120", "90", "120"))
    snapshot = snapshot.model_copy(
        update={
            "series": (
                *snapshot.series[:2],
                hourly.model_copy(update={"candles": (touch, *hourly.candles[1:])}),
            ),
        }
    )
    current["crypto_futures_watch_evidence"] = snapshot.model_dump_json()
    current.pop("crypto_futures_watch_data")
    context = report_context(journal, current)
    assert context is not None
    write_measurement_evidence(tmp_path, context)
    evidence = json.loads((tmp_path / "evidence/report_measurements.json").read_text())
    aggregate = evidence["aggregate"]
    assert aggregate["net_hit_rate"] == aggregate["horizon_net_hit_rate"] == "1"
    assert aggregate["mean_net_return"] == aggregate["horizon_mean_net_return"] == "0.108"
    assert aggregate["strategy_net_hit_rate"] == "0"
    assert aggregate["strategy_mean_net_return"] == "-0.1085"
    assert aggregate["strategy_count"] == aggregate["horizon_count"] == 1
    assert aggregate["strategy_stopped_count"] == 1
    assert evidence["scores"][0]["strategy_exit"]["exit_price"] == "90"
    text = measurement_parts(context)[0][2][0][2]
    parsed = dict(line[2:].split(": ", 1) for line in text.splitlines() if ": " in line)
    assert parsed["Authority"] == "measurement-only"
    assert "Fixed-168h mark" in parsed
    assert "Invalidation-exit strategy" in parsed


def test_current_wait_is_distinct_from_historical_wait_coverage(tmp_path: Path) -> None:
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    store(journal, forecast("long"))
    context = report_context(journal, state())
    assert context is not None and context.aggregate.wait_count == 0

    text = measurement_parts(context)[0][2][0][2]
    assert "Current Futures Watch: wait; reasons=" in text
    assert (
        "Historical forecast coverage: recorded=1; WAIT=0; directional=1; matured non-overlapping=1"
        in text
    )
    assert "Historical outcomes: none matured" not in text
    assert "Fixed-168h mark: count=1;" in text
    assert "WAIT=0" in text
    assert "None" not in text
    assert "Fixed-168h mark: unavailable; invalidation-exit strategy: unavailable" in text
    write_measurement_evidence(tmp_path, context)
    evidence = json.loads((tmp_path / "evidence/report_measurements.json").read_text())
    assert evidence["aggregate"]["wait_count"] == 0


def test_human_measurements_compact_historical_wait_rows_but_keep_current_wait(
    tmp_path: Path,
) -> None:
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    store(journal, forecast("wait"))
    context = report_context(journal, state())
    assert context is not None and context.aggregate.wait_count == 1

    text = measurement_parts(context)[0][2][0][2]
    write_measurement_evidence(tmp_path, context)
    evidence = json.loads((tmp_path / "evidence/report_measurements.json").read_text())

    assert text.count("signal=wait; status=wait") == 1
    assert "Historical WAIT entry details: 1 compacted" in text
    assert len(evidence["entries"]) == 2
    assert evidence["aggregate"]["wait_count"] == 1


def test_directional_matured_measurements_show_metrics(tmp_path: Path) -> None:
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    store(journal, forecast())
    current = state()
    snapshot = WatchSnapshot.model_validate_json(current["crypto_futures_watch_evidence"])
    hourly = snapshot.series[2]
    touch = bar(STAMP, ("100", "120", "90", "120"))
    snapshot = snapshot.model_copy(
        update={
            "series": (
                *snapshot.series[:2],
                hourly.model_copy(update={"candles": (touch, *hourly.candles[1:])}),
            ),
        }
    )
    current["crypto_futures_watch_evidence"] = snapshot.model_dump_json()
    current.pop("crypto_futures_watch_data")
    current["crypto_futures_watch_data"] = evaluate_watch(snapshot).model_dump_json()
    context = report_context(journal, current)
    assert context is not None

    text = measurement_parts(context)[0][2][0][2]
    assert (
        "Historical forecast coverage: recorded=1; WAIT=0; directional=1; matured non-overlapping=1"
        in text
    )
    assert "Fixed-168h mark: count=1;" in text
    assert "Invalidation-exit strategy: count=1;" in text
    assert "Historical outcomes: none matured" not in text
