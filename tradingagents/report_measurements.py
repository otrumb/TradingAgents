"""Descriptive journal projections; Spot Action retains sole order authority."""

import json
from decimal import Context, Decimal, localcontext
from pathlib import Path
from typing import Literal, assert_never

from pydantic import AwareDatetime

from tradingagents.dataflows.crypto_forecast_cohorts import (
    CohortComparison,
    compare_matured_cohorts,
)
from tradingagents.dataflows.crypto_forecast_models import (
    AggregateScore,
    ForecastScore,
)
from tradingagents.dataflows.crypto_forecast_scoring import aggregate_forecasts, score_forecast
from tradingagents.dataflows.crypto_models import FrozenModel
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook
from tradingagents.dataflows.symbols import crypto_base, normalize_symbol
from tradingagents.forecast_cohort_reporting import (
    comparison_document,
    comparison_lines,
    journal_cohort_rows,
)
from tradingagents.forecast_journal import journal_report_snapshot, prior_scores, run_facts
from tradingagents.memory import TradingMemoryLog
from tradingagents.report_delta import (
    ReportDelta,
    ReportSnapshot,
    WatchDetails,
    compare_prior_report,
    compare_report,
)
from tradingagents.report_entry_quality import EntryQuality as EntryQuality
from tradingagents.report_futures_outlook import validated_outlook
from tradingagents.report_prior_call import (
    PriorCallReview,
    PriorDateComparison,
    prior_date_delta,
    review_prior_call,
    verified_journal_prior_delta,
)
from tradingagents.report_prior_levels import PriorLevelObservation, observe_prior_levels
from tradingagents.report_runs import ReportRunMetadata
from tradingagents.report_watch_history import WatchHistory, observe_watch_history


class ReportContext(FrozenModel):
    authority: Literal["measurement-only"] = "measurement-only"
    snapshot: ReportSnapshot
    delta: ReportDelta | None
    prior_run_created_at: AwareDatetime | None = None
    delta_scope: Literal["same_trade_date", "prior_trade_date", "unavailable"] = "unavailable"
    entries: tuple[EntryQuality, ...]
    scores: tuple[ForecastScore, ...]
    aggregate: AggregateScore
    watch_details_delta_status: Literal["available", "unavailable_missing_comparable_watch_details"]
    coverage: Literal["exact_available_1h_only"] = "exact_available_1h_only"
    forecast_worth_comparisons: tuple[CohortComparison, ...] = ()
    current_watch_reasons: tuple[str, ...] = ()
    saved_delta: ReportDelta | None = None
    saved_run_created_at: AwareDatetime | None = None
    saved_watch_delta_status: Literal[
        "available", "unavailable_missing_comparable_watch_details"
    ] = "unavailable_missing_comparable_watch_details"
    prior_level_observation: PriorLevelObservation | None = None
    watch_history: WatchHistory = WatchHistory(status="missing_authenticated_watch")
    prior_call_review: PriorCallReview | None = None
    prior_date_comparison: PriorDateComparison | None = None


def report_context(
    journal: TradingMemoryLog,
    state: dict,
    forecast_cohort_min_sample: int = 5,
    *,
    prior_run: ReportRunMetadata | None = None,
    saved_run: ReportRunMetadata | None = None,
    prior_watch: WatchSnapshot | None = None,
    saved_watch_comparable: bool = True,
    saved_outlook: FuturesReferenceOutlook | None = None,
    saved_prior_date: ReportSnapshot | None = None,
) -> ReportContext | None:
    if state.get("asset_type") != "crypto":
        return None
    current, forecast = run_facts(state)
    history = tuple(
        (entry, journal_report_snapshot(entry))
        for entry in journal.load_entries()
        if "report_snapshot" in entry
    )
    scores = prior_scores(journal, state)
    qualities = []
    evidence = (
        WatchSnapshot.model_validate_json(state["crypto_futures_watch_evidence"])
        if state.get("crypto_futures_watch_evidence")
        else None
    )
    if evidence is not None:
        hourly = next(series for series in evidence.series if series.interval == "1h")
        current_close = hourly.candles[-1].close if hourly.candles else None
        assessed = list(scores)
        if forecast is not None and evidence.observable_at is not None:
            assessed.append(score_forecast(forecast, hourly, evidence.observable_at))
        for score in assessed:
            item = score.forecast
            reference = item.decision.latest_closes[2]
            entry = score.entry.entry_price
            invalidation = item.plan.invalidation if item.plan is not None else None
            candidate = item.plan.target_candidate if item.plan is not None else None
            sign = Decimal(-1) if item.direction == "short" else Decimal(1)
            reward = risk = ratio = None
            worth = "unavailable"
            match score.entry.status:
                case "wait":
                    status = "unavailable_wait"
                case "missing_entry":
                    status = "unavailable_missing_entry"
                case "invalid_geometry":
                    status = "unavailable_invalid_geometry"
                case "ready":
                    assert entry is not None and invalidation is not None
                    with localcontext(Context(prec=28)):
                        risk = sign * (entry - invalidation)
                        if candidate is None:
                            status = "unavailable_no_decision_time_perpetual_target"
                        else:
                            reward = sign * (candidate.price - entry)
                            if reward <= 0:
                                status = "unavailable_target_not_favorable_at_entry"
                            else:
                                status = "available"
                                ratio = reward / risk
                                worth = "worthwhile" if reward >= 2 * risk else "not_worthwhile"
                case unreachable:
                    assert_never(unreachable)
            qualities.append(
                EntryQuality(
                    forecast=item,
                    score=score,
                    reference_close=reference,
                    current_close=current_close,
                    frozen_invalidation=invalidation,
                    directional_gap=sign * (entry - reference)
                    if entry is not None and reference is not None
                    else None,
                    invalidation_distance=sign * (entry - invalidation)
                    if entry is not None and invalidation is not None
                    else None,
                    adverse_gap_through_invalidation=score.entry.status == "invalid_geometry"
                    if entry is not None
                    else None,
                    signal_validity="wait" if item.direction is None else "directional",
                    target_candidate=candidate,
                    reward=reward,
                    risk=risk,
                    reward_risk=ratio,
                    reward_risk_status=status,
                    entry_worth=worth,
                )
            )
    comparable_saved = (
        saved_run.snapshot
        if saved_run is not None and saved_watch_comparable
        else saved_run.snapshot.model_copy(
            update={"watch_action": None, "watch_details": None, "watch_reasons": None}
        )
        if saved_run is not None
        else None
    )
    history_anchor = None
    if (
        saved_watch_comparable
        and saved_run is not None
        and prior_watch is not None
        and normalize_symbol(saved_run.ticker) == normalize_symbol(current.ticker)
        and saved_run.trade_date <= current.trade_date
    ):
        anchor = evaluate_watch(prior_watch)
        if (
            anchor.asset == crypto_base(saved_run.ticker)
            and anchor.action == saved_run.snapshot.watch_action
            and WatchDetails.from_decision(anchor) == saved_run.snapshot.watch_details
            and saved_run.snapshot.watch_reasons in (None, anchor.reasons)
        ):
            history_anchor = prior_watch
    saved_delta = (
        compare_report(current, comparable_saved) if comparable_saved is not None else None
    )
    delta = (
        compare_report(current, prior_run.snapshot)
        if prior_run is not None
        else compare_prior_report(current, (snapshot for _, snapshot in history))
    )
    symbol = f"{crypto_base(state['company_of_interest'])}USDT"
    cohort_rows = journal_cohort_rows(
        tuple(entry for entry in journal.load_entries() if entry["date"] < state["trade_date"]),
        outcome_cutoff=evidence.cutoff if evidence is not None else None,
    )
    levels = observe_prior_levels(prior_watch, evidence) if saved_run is not None else None
    timeline = observe_watch_history(history_anchor, evidence if forecast is not None else None)
    return ReportContext(
        snapshot=current,
        current_watch_reasons=forecast.decision.reasons if forecast is not None else (),
        saved_delta=saved_delta,
        saved_run_created_at=saved_run.created_at if saved_run is not None else None,
        saved_watch_delta_status="available"
        if saved_delta is not None and saved_delta.watch_details is not None
        else "unavailable_missing_comparable_watch_details",
        prior_level_observation=levels,
        watch_history=timeline,
        prior_date_comparison=prior_date_delta(
            current, verified_journal_prior_delta(current, history, evidence), saved_prior_date
        )
        if saved_delta is not None and saved_delta.previous_date == current.trade_date
        else None,
        prior_call_review=review_prior_call(
            saved_run,
            current,
            evidence,
            history=timeline,
            levels=levels,
            watch_delta=saved_delta.watch_details if saved_delta is not None else None,
            previous_outlook=saved_outlook,
            current_outlook=validated_outlook(state) if timeline.status == "available" else None,
        ),
        delta=delta,
        prior_run_created_at=prior_run.created_at if prior_run is not None else None,
        delta_scope=(
            "same_trade_date"
            if delta is not None and delta.previous_date == current.trade_date
            else "prior_trade_date"
            if delta is not None
            else "unavailable"
        ),
        entries=tuple(qualities),
        scores=scores,
        aggregate=aggregate_forecasts(scores),
        forecast_worth_comparisons=(
            compare_matured_cohorts(cohort_rows, symbol, forecast_cohort_min_sample),
        ),
        watch_details_delta_status="available"
        if delta is not None and delta.watch_details is not None
        else "unavailable_missing_comparable_watch_details",
    )


def measurement_parts(context: ReportContext | None) -> list:
    if context is None:
        text = "- Authority: measurement-only\n- Journal context: unavailable"
    else:
        aggregate = context.aggregate
        lines = ["- Authority: measurement-only", "- Prior-run delta: descriptive only"]
        if context.snapshot.watch_action is not None:
            lines.append(
                f"- Current Futures Watch: {context.snapshot.watch_action}; reasons={','.join(context.current_watch_reasons) or 'unavailable'}"
            )
        lines.append(
            f"- Historical forecast coverage: recorded={aggregate.total_count}; WAIT={aggregate.wait_count}; directional={aggregate.directional_count}; matured non-overlapping={aggregate.non_overlapping_count}"
        )
        lines.append(f"- Delta scope: {context.delta_scope}")
        lines.append(
            f"- Prior run created at: {context.prior_run_created_at.isoformat() if context.prior_run_created_at else 'unavailable'}"
        )
        if context.delta is None:
            lines.append("- Comparison baseline: unavailable")
            lines.append("- Prior-run delta: unavailable")
        else:
            baseline = "saved report" if context.prior_run_created_at is not None else "journal"
            run_time = (
                f"created at={context.prior_run_created_at.isoformat()} (UTC)"
                if context.prior_run_created_at is not None
                else "no run time recorded"
            )
            lines.append(
                f"- Comparison baseline: {baseline}; analysis date={context.delta.previous_date}; {run_time}"
            )
            for field in (
                "rating",
                "spot_action",
                "relative_bias",
                "watch_action",
                "outlook_leaning",
            ):
                value = getattr(context.delta, field)
                previous = value.previous if value.previous is not None else "unavailable"
                current = value.current if value.current is not None else "unavailable"
                lines.append(
                    f"- {field}: previous={previous}; current={current}; changed={value.changed}"
                )
        details = context.delta.watch_details if context.delta is not None else None
        if details is None:
            lines.append(f"- Watch details delta: {context.watch_details_delta_status}")
        else:
            for value in (*details.timeframes, *details.conditions):
                previous = value.previous.model_dump_json() if value.previous is not None else None
                current = value.current.model_dump_json() if value.current is not None else None
                change = (
                    "added"
                    if value.previous is None
                    else "removed"
                    if value.current is None
                    else "changed"
                    if value.changed
                    else "unchanged"
                )
                name = getattr(value, "name", "timeframe")
                lines.append(
                    f"- Watch {value.interval} {name}: change={change}; previous={previous}; current={current}"
                )
        lines.append("- Futures entry quality: watch-only; entry worth threshold reward/risk >= 2")
        if aggregate.horizon_count == 0 and aggregate.strategy_count == 0:
            lines.append("- Historical outcomes: none matured")
        if aggregate.horizon_count or aggregate.strategy_count:
            lines.extend(
                [
                    f"- Completed={aggregate.completed_count}; non-overlapping denominator={aggregate.non_overlapping_count}",
                    f"- Fixed-168h mark: count={aggregate.horizon_count}; net hit rate={aggregate.horizon_net_win_fraction if aggregate.horizon_count else 'unavailable'}; mean net return={aggregate.horizon_mean_net_return if aggregate.horizon_count else 'unavailable'}",
                    f"- Invalidation-exit strategy: count={aggregate.strategy_count}; stopped={aggregate.strategy_stopped_count}; net hit rate={aggregate.strategy_net_win_fraction if aggregate.strategy_count else 'unavailable'}; mean net return={aggregate.strategy_mean_net_return if aggregate.strategy_count else 'unavailable'}",
                ]
            )
        lines.extend(
            line.replace("=None", "=unavailable")
            for line in comparison_lines(context.forecast_worth_comparisons)
        )
        lines.append("- Forecast entry details: see measurements appendix")
        current_wait = (
            context.entries[-1]
            if context.entries
            and context.current_watch_reasons
            and context.entries[-1].score.entry.status == "wait"
            and context.entries[-1].forecast.decision.action == context.snapshot.watch_action
            and context.entries[-1].forecast.decision.reasons == context.snapshot.watch_reasons
            and WatchDetails.from_decision(context.entries[-1].forecast.decision)
            == context.snapshot.watch_details
            else None
        )
        historical_wait_count = sum(
            item.score.entry.status == "wait" and item is not current_wait
            for item in context.entries
        )
        if historical_wait_count:
            lines.append(f"- Historical WAIT entry details: {historical_wait_count} compacted")
        for item in context.entries:
            if item.score.entry.status == "wait" and item is not current_wait:
                continue
            detail = (
                f"- {item.forecast.decision.symbol}: signal={item.signal_validity}; status={item.score.entry.status}; "
                f"reference close={item.reference_close}; current close={item.current_close}; "
                f"exact next open={item.score.entry.expected_open}; entry={item.score.entry.entry_price}; "
                f"frozen invalidation={item.frozen_invalidation}; directional gap={item.directional_gap}; "
                f"invalidation distance={item.invalidation_distance}; adverse gap-through={item.adverse_gap_through_invalidation}; "
                f"reward={item.reward}; risk={item.risk}; reward/risk={item.reward_risk}; "
                f"reward_risk_status={item.reward_risk_status}; entry_worth={item.entry_worth}"
            )
            lines.append(detail.replace("=None", "=unavailable"))
            if item.target_candidate is not None:
                lines.append(
                    f"- Frozen perpetual target candidate: {item.target_candidate.model_dump_json()}"
                )
            horizon = (
                item.score.horizon_close.model_dump_json()
                if item.score.horizon_close
                else "unavailable"
            )
            strategy = (
                item.score.strategy_exit.model_dump_json()
                if item.score.strategy_exit
                else "unavailable"
            )
            lines.append(f"- Fixed-168h mark: {horizon}; invalidation-exit strategy: {strategy}")
            if item.forecast.plan is not None:
                lines.append(f"- Frozen costs: {item.forecast.plan.costs.model_dump_json()}")
        text = "\n".join(lines)
    return [("IX. Run Measurements", "9_measurements", [("Measurements", "measurements.md", text)])]


def write_measurement_evidence(path: Path, context: ReportContext | None) -> None:
    documents = {
        "report_snapshot.json": context.snapshot if context else None,
        "report_measurements.json": context,
    }
    for filename, value in documents.items():
        destination = path / "evidence" / filename
        if value is None:
            destination.unlink(missing_ok=True)
        else:
            destination.parent.mkdir(exist_ok=True)
            document = value.model_dump(mode="json")
            if filename == "report_measurements.json":
                document["forecast_worth_comparisons"] = [
                    comparison_document(c) for c in context.forecast_worth_comparisons
                ]
                document["aggregate"].update(
                    non_overlapping_count=context.aggregate.non_overlapping_count,
                    net_hit_rate=str(context.aggregate.net_win_fraction)
                    if context.aggregate.net_win_fraction is not None
                    else None,
                    mean_net_return=str(context.aggregate.mean_net_return)
                    if context.aggregate.mean_net_return is not None
                    else None,
                )
                for key in (
                    "horizon_count",
                    "strategy_count",
                    "strategy_stopped_count",
                    "horizon_mean_net_return",
                    "strategy_mean_net_return",
                ):
                    value = getattr(context.aggregate, key)
                    document["aggregate"][key] = str(value) if isinstance(value, Decimal) else value
                for axis in ("horizon", "strategy"):
                    value = getattr(context.aggregate, f"{axis}_net_win_fraction")
                    document["aggregate"][f"{axis}_net_hit_rate"] = (
                        str(value) if value is not None else None
                    )
                for score, serialized in zip(context.scores, document["scores"], strict=True):
                    serialized["strategy_exit"] = (
                        score.strategy_exit.model_dump(mode="json") if score.strategy_exit else None
                    )
            destination.write_text(json.dumps(document, sort_keys=True, indent=2), encoding="utf-8")
