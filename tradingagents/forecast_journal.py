"""Typed run facts and journal settlement for watch-only measurements."""

import json
from datetime import date

from tradingagents.agents.rating import run_rating
from tradingagents.dataflows.crypto_entry_worth import classify_entry_worth
from tradingagents.dataflows.crypto_forecast_models import ForecastScore, FuturesForecast
from tradingagents.dataflows.crypto_forecast_scoring import assess_entry, score_forecast
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.dataflows.symbols import crypto_base, normalize_symbol
from tradingagents.memory import TradingMemoryLog
from tradingagents.memory.journal_records import Entry
from tradingagents.relative_run import RelativeBias
from tradingagents.report_delta import ReportSnapshot, WatchDetails
from tradingagents.report_futures_outlook import validated_outlook
from tradingagents.spot_decision import SpotAllocation, SpotDecision, derive_spot_action


def run_facts(state: dict) -> tuple[ReportSnapshot, FuturesForecast | None]:
    rating = run_rating(state)
    ticker = state["company_of_interest"]
    action = None
    if state.get("spot_action_data"):
        action = SpotDecision.model_validate_json(state["spot_action_data"])
        allocation = SpotAllocation.model_validate_json(state["spot_allocation_data"])
        if (
            allocation.ticker != normalize_symbol(ticker)
            or action.allocation != allocation
            or action.market_bias != rating
            or action != derive_spot_action(allocation, action.market_bias)
        ):
            raise ContextContractError(field="report snapshot Spot consistency")
    watch = None
    if state.get("crypto_futures_watch_data") and state.get("crypto_futures_watch_evidence"):
        watch = WatchDecision.model_validate_json(state["crypto_futures_watch_data"])
        evidence = WatchSnapshot.model_validate_json(state["crypto_futures_watch_evidence"])
        if watch != evaluate_watch(evidence) or watch.asset != crypto_base(ticker):
            raise ContextContractError(field="report snapshot Watch consistency")
    outlook = validated_outlook(state)
    return (
        ReportSnapshot(
            ticker=ticker,
            trade_date=date.fromisoformat(state["trade_date"]),
            rating=rating,
            spot_action=action.action if action is not None else None,
            relative_bias=RelativeBias(state["relative_bias_7d"])
            if state.get("relative_bias_7d")
            else None,
            watch_action=watch.action if watch is not None else None,
            watch_reasons=watch.reasons if watch is not None else None,
            watch_details=WatchDetails.from_decision(watch) if watch is not None else None,
            outlook_leaning=outlook.leaning if outlook is not None else None,
        ),
        FuturesForecast(decision=watch) if watch is not None else None,
    )


def journal_report_snapshot(entry: Entry) -> ReportSnapshot:
    """Recover legacy reasons only from the same entry's matching frozen watch."""
    snapshot = ReportSnapshot.model_validate_json(json.dumps(entry["report_snapshot"]))
    if snapshot.watch_reasons is None and "futures_forecast" in entry:
        forecast = FuturesForecast.model_validate_json(json.dumps(entry["futures_forecast"]))
        decision = forecast.decision
        if (
            decision.asset == crypto_base(snapshot.ticker)
            and decision.action == snapshot.watch_action
            and WatchDetails.from_decision(decision) == snapshot.watch_details
        ):
            return snapshot.model_copy(update={"watch_reasons": decision.reasons})
    return snapshot


def prior_scores(journal: TradingMemoryLog, state: dict) -> tuple[ForecastScore, ...]:
    if not state.get("crypto_futures_watch_evidence"):
        return ()
    snapshot = WatchSnapshot.model_validate_json(state["crypto_futures_watch_evidence"])
    if snapshot.cutoff is None:
        return ()
    future = next(series for series in snapshot.series if series.interval == "1h")
    scores = []
    for entry in journal.load_entries():
        if (
            entry["ticker"] != state["company_of_interest"]
            or entry["date"] >= state["trade_date"]
            or "futures_forecast" not in entry
        ):
            continue
        forecast = FuturesForecast.model_validate_json(json.dumps(entry["futures_forecast"]))
        if (forecast.decision.source, forecast.decision.symbol) != (
            snapshot.source,
            snapshot.symbol,
        ):
            continue
        if "futures_outcome" in entry:
            score = ForecastScore.model_validate_json(json.dumps(entry["futures_outcome"]))
            if score.evaluated_as_of > snapshot.cutoff:
                continue
        else:
            if forecast.plan is not None and forecast.plan.observable_at > snapshot.cutoff:
                continue
            score = score_forecast(forecast, future, snapshot.cutoff)
        scores.append(score)
    return tuple(scores)


def settle_forecasts(journal: TradingMemoryLog, state: dict) -> None:
    if not state.get("crypto_futures_watch_evidence"):
        return
    snapshot = WatchSnapshot.model_validate_json(state["crypto_futures_watch_evidence"])
    if snapshot.cutoff is None:
        return
    future = next(series for series in snapshot.series if series.interval == "1h")
    for entry in journal.load_entries():
        if (
            entry["ticker"] != state["company_of_interest"]
            or entry["date"] >= state["trade_date"]
            or "futures_forecast" not in entry
            or "futures_outcome" in entry
        ):
            continue
        forecast = FuturesForecast.model_validate_json(json.dumps(entry["futures_forecast"]))
        if (forecast.decision.source, forecast.decision.symbol) != (
            snapshot.source,
            snapshot.symbol,
        ):
            continue
        if forecast.plan is not None and forecast.plan.observable_at > snapshot.cutoff:
            continue
        assessment = assess_entry(forecast, future, snapshot.cutoff)
        if assessment.status == "missing_entry":
            continue
        journal.update_derived_extensions(
            entry["ticker"],
            entry["date"],
            {"futures_entry_assessment": assessment.model_dump(mode="json")},
        )
        if assessment.status == "ready":
            worth = classify_entry_worth(forecast, assessment)
            journal.update_derived_extensions(
                entry["ticker"],
                entry["date"],
                {"futures_entry_worth": worth.model_dump(mode="json")},
            )
        score = score_forecast(forecast, future, snapshot.cutoff)
        if assessment.status in {"wait", "invalid_geometry"} or score.horizon_close is not None:
            journal.update_derived_extensions(
                entry["ticker"],
                entry["date"],
                {"futures_outcome": score.model_dump(mode="json")},
            )
