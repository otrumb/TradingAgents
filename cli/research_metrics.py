import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final, TypedDict, assert_never

from pydantic import ValidationError

from cli.stats_handler import ObservedTokenUsage
from tradingagents.agents.outlook_diagnostics import OutlookGenerationDiagnostic
from tradingagents.agents.state import AgentState, InvestDebateState, RiskDebateState
from tradingagents.dataflows.crypto_spot_models import SpotPriceContext
from tradingagents.dataflows.crypto_watch_models import WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook
from tradingagents.spot_advisor_status import SpotAdvisorDiagnostic, SpotAdvisorDiagnosticEvidence

SIDECAR_NAME: Final = "deep_research_metrics.json"


@dataclass(frozen=True, slots=True)
class PipelineTiming:
    elapsed_seconds: float
    completed_at: datetime


class DebateSize(TypedDict):
    turns: int
    history_chars: int


class ResearchMetrics(TypedDict):
    schema_version: int
    pipeline_elapsed_seconds: float
    pipeline_completed_at: str
    analyst_time_to_report_seconds: dict[str, float] | None
    observed_token_usage: ObservedTokenUsage
    investment_debate: DebateSize | None
    risk_debate: DebateSize | None
    spot_advisor_structured_success: bool | None
    spot_advisor_display_success: bool | None
    spot_advisor_diagnostic: SpotAdvisorDiagnostic | None
    futures_outlook_structured_success: bool | None
    frozen_data_age_seconds: dict[str, float]


def _debate_size(debate: InvestDebateState | RiskDebateState | None) -> DebateSize | None:
    if debate is None or "count" not in debate or "history" not in debate:
        return None
    return {"turns": debate["count"], "history_chars": len(debate["history"])}


def _futures_success(state: AgentState) -> bool | None:
    try:
        if outlook_json := state.get("crypto_futures_outlook_data"):
            outlook = FuturesReferenceOutlook.model_validate_json(outlook_json)
            return (
                outlook.status == "available" and outlook.provenance.generation == "structured_llm"
            )
        if diagnostic_json := state.get("crypto_futures_outlook_diagnostic"):
            diagnostic = OutlookGenerationDiagnostic.model_validate_json(diagnostic_json)
            if diagnostic.outcome == "failed":
                return False
    except ValidationError:
        return None
    return None


def _frozen_data_ages(state: AgentState, completed_at: datetime) -> dict[str, float]:
    stamps: dict[str, datetime] = {}
    if watch_json := state.get("crypto_futures_watch_evidence"):
        try:
            watch = WatchSnapshot.model_validate_json(watch_json)
        except ValidationError:
            watch = None
        if watch is not None:
            if watch.observable_at is not None and watch.as_of is None:
                stamps["futures_watch_observed"] = watch.observable_at
            hourly = next(series for series in watch.series if series.interval == "1h")
            if hourly.candles:
                stamps["futures_watch_latest_1h_close"] = hourly.candles[-1].close_time
    if spot_json := state.get("crypto_market_data"):
        try:
            spot = SpotPriceContext.model_validate_json(spot_json)
        except ValidationError:
            spot = None
        if spot is not None:
            if spot.daily_candles:
                stamps["spot_latest_daily_close"] = spot.daily_candles[-1].close_time
            if spot.intraday is not None:
                stamps["spot_intraday_retrieved"] = spot.intraday.retrieved_at
    return {
        name: (completed_at - stamp).total_seconds()
        for name, stamp in stamps.items()
        if stamp <= completed_at
    }


def summarize_research(
    state: AgentState,
    timing: PipelineTiming,
    *,
    analyst_times: dict[str, float] | None,
    token_usage: ObservedTokenUsage,
) -> ResearchMetrics:
    spot = SpotAdvisorDiagnosticEvidence.from_state_code(state.get("spot_advisor_diagnostic"))
    outcome = spot.outcome if spot is not None else None
    match outcome:
        case SpotAdvisorDiagnostic.SUCCESS:
            structured_success, display_success = True, True
        case SpotAdvisorDiagnostic.FILTERED_ADVICE:
            structured_success, display_success = True, False
        case (
            SpotAdvisorDiagnostic.STRUCTURED_UNAVAILABLE
            | SpotAdvisorDiagnostic.STRUCTURED_EMPTY
            | SpotAdvisorDiagnostic.STRUCTURED_SCHEMA_FAILURE
            | SpotAdvisorDiagnostic.STRUCTURED_FAILED
            | SpotAdvisorDiagnostic.NO_USABLE_ADVICE
        ):
            structured_success, display_success = False, False
        case None:
            structured_success, display_success = None, None
        case unreachable:
            assert_never(unreachable)
    return {
        "schema_version": 1,
        "pipeline_elapsed_seconds": timing.elapsed_seconds,
        "pipeline_completed_at": timing.completed_at.isoformat(),
        "analyst_time_to_report_seconds": analyst_times,
        "observed_token_usage": token_usage,
        "investment_debate": _debate_size(state.get("investment_debate_state")),
        "risk_debate": _debate_size(state.get("risk_debate_state")),
        "spot_advisor_structured_success": structured_success,
        "spot_advisor_display_success": display_success,
        "spot_advisor_diagnostic": outcome,
        "futures_outlook_structured_success": _futures_success(state),
        "frozen_data_age_seconds": _frozen_data_ages(state, timing.completed_at),
    }


def reserve_report_destination(path: Path) -> bool:
    """Only the invocation that creates the destination may add the sidecar."""
    try:
        path.mkdir(parents=True)
    except FileExistsError:
        return False
    return True


def write_research_metrics(destination: Path, metrics: ResearchMetrics) -> None:
    text = json.dumps(metrics, indent=2, allow_nan=False) + "\n"
    with (destination / SIDECAR_NAME).open("x", encoding="utf-8") as sidecar:
        sidecar.write(text)
