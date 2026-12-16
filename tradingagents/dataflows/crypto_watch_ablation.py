"""Offline-only 4h pullback comparison on paired observable decision stamps."""

from collections import Counter
from datetime import datetime
from decimal import Context, Decimal, localcontext
from typing import Literal

from .crypto_forecast_models import ForecastScore, FuturesForecast
from .crypto_forecast_scoring import aggregate_forecasts, score_forecast
from .crypto_models import FrozenModel
from .crypto_watch_backtest import DEFAULT_COSTS, _watch_prefixes, _with_costs
from .crypto_watch_evaluator import _evaluate_watch, evaluate_watch
from .crypto_watch_models import WaitReason, WatchSnapshot
from .crypto_watch_scenario_models import WatchCosts


class PullbackReplayRow(FrozenModel):
    stamp: datetime
    baseline: ForecastScore
    without_pullback: ForecastScore


class ReplayAxis(FrozenModel):
    mean_net_return: Decimal | None
    net_win_fraction: Decimal | None


class PullbackReplayCohort(FrozenModel):
    directional_count: int
    matured_count: int
    selected_stamps: tuple[datetime, ...]
    stopped_count: int
    stopped_rate: Decimal | None
    fixed_168h: ReplayAxis
    stop_or_168h: ReplayAxis


class PullbackReplayArm(PullbackReplayCohort):
    reason_counts: dict[WaitReason, int]
    by_direction: dict[Literal["long", "short"], PullbackReplayCohort]


class PullbackReplayComparison(FrozenModel):
    rows: tuple[PullbackReplayRow, ...]
    baseline: PullbackReplayArm
    without_pullback: PullbackReplayArm
    added_only: dict[Literal["long", "short"], PullbackReplayCohort]
    changed_decision_count: int
    added_directional_count: int
    costs: WatchCosts


def compare_watch_pullback(
    archive: WatchSnapshot,
    decision_times: tuple[datetime, ...],
    costs: WatchCosts = DEFAULT_COSTS,
) -> PullbackReplayComparison:
    """Replay both rules on identical evidence, then score against the archive cutoff.

    Each arm selects its own non-overlapping cohort of valid entries with 168 consecutive
    finalized hours; consult selected_stamps before comparing arms. Both axes use that
    arm's same cohort. Fixed marks the 168h close even after a stop. Stop uses the first
    inclusive touch (adverse gaps use the open), otherwise the same 168h close. No target.
    Returns deduct assumed fees, slippage and a both-direction funding debit prorated by
    closed holding bars / 8, not historical funding or executable fills.

    Directional and added-only cohorts are descriptive, independently selected after
    filtering by frozen decision direction. Added-only requires baseline WAIT and a
    directional variant. They are not partitions of either arm's selected cohort or
    paired treatment-effect estimates. Exact selected_stamps expose cohort differences.
    Maturity and overlap selection use the existing aggregation, never return or stop
    outcomes; all rates and both axes use that cohort's same selected completed entries.
    """
    rows: list[PullbackReplayRow] = []
    future = archive.series[2]
    for prefix in _watch_prefixes(archive, decision_times):
        assert prefix.observable_at is not None and archive.cutoff is not None
        baseline = _with_costs(evaluate_watch(prefix), costs)
        variant = _with_costs(_evaluate_watch(prefix, require_pullback=False), costs)
        baseline_score = score_forecast(FuturesForecast(decision=baseline), future, archive.cutoff)
        variant_score = (
            baseline_score
            if variant == baseline
            else score_forecast(FuturesForecast(decision=variant), future, archive.cutoff)
        )
        rows.append(
            PullbackReplayRow(
                stamp=prefix.observable_at, baseline=baseline_score, without_pullback=variant_score
            )
        )
    return PullbackReplayComparison(
        rows=tuple(rows),
        baseline=_summarize_arm(tuple(row.baseline for row in rows)),
        without_pullback=_summarize_arm(tuple(row.without_pullback for row in rows)),
        added_only=_by_direction(
            tuple(
                row.without_pullback
                for row in rows
                if row.baseline.forecast.decision.action == "wait"
                and row.without_pullback.forecast.direction is not None
            )
        ),
        changed_decision_count=sum(
            row.baseline.forecast != row.without_pullback.forecast for row in rows
        ),
        added_directional_count=sum(
            row.baseline.forecast.direction is None
            and row.without_pullback.forecast.direction is not None
            for row in rows
        ),
        costs=costs,
    )


def _by_direction(
    scores: tuple[ForecastScore, ...],
) -> dict[Literal["long", "short"], PullbackReplayCohort]:
    return {
        direction: _summarize(tuple(s for s in scores if s.forecast.direction == direction))
        for direction in ("long", "short")
    }


def _summarize_arm(scores: tuple[ForecastScore, ...]) -> PullbackReplayArm:
    return PullbackReplayArm(
        **_summarize(scores).model_dump(),
        reason_counts=dict(
            Counter(reason for s in scores for reason in s.forecast.decision.reasons)
        ),
        by_direction=_by_direction(scores),
    )


def _summarize(scores: tuple[ForecastScore, ...]) -> PullbackReplayCohort:
    aggregate = aggregate_forecasts(scores)
    stamps: list[datetime] = []
    for score in aggregate.selected:
        plan = score.forecast.plan
        assert plan is not None
        stamps.append(plan.observable_at)
    with localcontext(Context(prec=28)):
        stopped_rate = Decimal(aggregate.strategy_stopped_count) / len(stamps) if stamps else None
    return PullbackReplayCohort(
        directional_count=aggregate.directional_count,
        matured_count=aggregate.completed_count,
        selected_stamps=tuple(stamps),
        stopped_count=aggregate.strategy_stopped_count,
        stopped_rate=stopped_rate,
        fixed_168h=ReplayAxis(
            mean_net_return=aggregate.horizon_mean_net_return,
            net_win_fraction=aggregate.horizon_net_win_fraction,
        ),
        stop_or_168h=ReplayAxis(
            mean_net_return=aggregate.strategy_mean_net_return,
            net_win_fraction=aggregate.strategy_net_win_fraction,
        ),
    )
