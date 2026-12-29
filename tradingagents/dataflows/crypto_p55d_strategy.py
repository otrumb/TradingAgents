"""P5.5D research-only counterfactuals paired with abstention, never Watch actions."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from statistics import mean, median
from typing import Final, Literal

from .crypto_models import ContextContractError
from .crypto_p55d_paths import HOLD, HourlyPaths, next_open
from .crypto_watch_backtest import evaluate_hypothetical
from .crypto_watch_benchmark import Side
from .crypto_watch_benchmark_scoring import COSTS, HOUR, ZERO
from .crypto_watch_funding import (
    FundingHistory,
    FundingReplayError,
    _exit_cutoff,
    _required_settlements,
    _settlement_debit,
)
from .crypto_watch_models import WatchDecision, WatchSnapshot
from .crypto_watch_scenario_models import HypotheticalPlan

Cohort = Literal["B_neutral_bias", "C_missing_trigger", "D_missing_setup"]
COHORTS: Final[tuple[Cohort, ...]] = ("B_neutral_bias", "C_missing_trigger", "D_missing_setup")
Excluded = Literal["unhealthy", "conflict", "ambiguous_reasons", "not_eligible"]
Unresolved = Literal["missing_entry", "invalid_geometry", "incomplete_path"]


def gate(decision: WatchDecision) -> tuple[Cohort, Side] | Excluded:
    if decision.action != "wait":
        return "not_eligible"
    if decision.statuses != ("ok", "ok", "ok"):
        return "unhealthy"
    bias, setup, trigger = decision.bias, decision.setup, decision.trigger
    if "timeframe_conflict" in decision.reasons or {"long", "short"} <= {bias, setup, trigger}:
        return "conflict"
    if len(decision.reasons) != 1:
        return "ambiguous_reasons"
    match decision.reasons[0], bias, setup, trigger:
        case "neutral_bias", "neutral", ("long" | "short") as side, confirmation if (
            side == confirmation
        ):
            return "B_neutral_bias", side
        case "missing_trigger", ("long" | "short") as side, confirmation, "neutral" if (
            side == confirmation
        ):
            return "C_missing_trigger", side
        case "missing_setup", ("long" | "short") as side, "neutral", confirmation if (
            side == confirmation
        ):
            return "D_missing_setup", side
        case _:
            return "not_eligible"


def research_plan(prefix: WatchSnapshot, side: Side) -> HypotheticalPlan:
    four = prefix.series[1].candles
    if prefix.cutoff is None or prefix.observable_at is None or len(four) < 4:
        raise ContextContractError(field="P5.5D missing causal structural stop evidence")
    prior = four[-4:-1]
    return HypotheticalPlan(
        direction=side,
        decision_as_of=prefix.cutoff,
        observable_at=prefix.observable_at,
        invalidation=min(bar.low for bar in prior)
        if side == "long"
        else max(bar.high for bar in prior),
        swing_start=prior[0].open_time,
        swing_end=prior[-1].close_time,
        confirmed_at=four[-1].close_time,
        costs=COSTS,
    )


@dataclass(frozen=True, slots=True)
class Resolved:
    stamp: datetime
    gross: Decimal
    stopped: bool
    proxy_funding: Decimal
    signed_funding: Decimal | None


def _score(
    plan: HypotheticalPlan, paths: HourlyPaths, history: FundingHistory | None
) -> Resolved | Unresolved:
    opened = next_open(plan.observable_at)
    index, run = paths.locate(opened)
    if not run:
        return "missing_entry"
    entry = paths.bars(index, 1)[0].open
    if not (plan.invalidation < entry if plan.direction == "long" else entry < plan.invalidation):
        return "invalid_geometry"
    if run < HOLD:
        return "incomplete_path"
    outcome = evaluate_hypothetical(plan, paths.hourly, paths.cutoff)
    stopped = outcome.status == "stopped"
    assert outcome.entry_bar == opened and outcome.outcome_bar is not None
    assert outcome.gross_return is not None and outcome.funding_return is not None
    signed = None
    if history is not None:
        cutoff = _exit_cutoff(outcome.outcome_bar, stopped=stopped)
        try:
            settlements = tuple(row for _, row in _required_settlements(history, opened, cutoff))
        except FundingReplayError:
            settlements = None
        if settlements is not None:
            signed = _settlement_debit(settlements, entry, plan.direction)
    return Resolved(
        plan.observable_at, outcome.gross_return, stopped, outcome.funding_return, signed
    )


@dataclass(frozen=True, slots=True)
class PairedStats:
    comparable_count: int
    abstain_return_per_case: Decimal | None
    wins_vs_abstain: int
    losses_vs_abstain: int
    ties_vs_abstain: int
    expectancy_vs_abstain: Decimal | None
    median_vs_abstain: Decimal | None
    profit_factor: Decimal | None
    stopped_count: int
    stop_rate: Decimal | None
    leave_best_out_expectancy: Decimal | None


def _paired(values: list[Decimal], stops: int) -> PairedStats:
    gains = [value for value in values if value > ZERO]
    losses = [value for value in values if value < ZERO]
    count = len(values)
    return PairedStats(
        count,
        ZERO if count else None,
        len(gains),
        len(losses),
        count - len(gains) - len(losses),
        mean(values) if count else None,
        median(values) if count else None,
        sum(gains, ZERO) / -sum(losses, ZERO) if losses else None,
        stops,
        Decimal(stops) / count if count else None,
        (sum(values, ZERO) - max(values)) / (count - 1) if count > 1 else None,
    )


def _cost_panels(rows: list[Resolved], *, signed: bool = False) -> dict[str, PairedStats]:
    before_fees = []
    for row in rows:
        debit = row.signed_funding if signed else row.proxy_funding
        assert debit is not None
        before_fees.append(row.gross - debit)
    fees = COSTS.round_trip_fee + 2 * COSTS.slippage_per_side
    stops = sum(row.stopped for row in rows)
    return {
        name: _paired([value - cost for value in before_fees], stops)
        for name, cost in (("nominal", fees), ("double", fees * 2))
    }


@dataclass(frozen=True, slots=True)
class StrategyReport:
    candidate_count: int
    overlap_excluded_count: int
    selected_count: int
    selected_stamps: tuple[datetime, ...]
    unresolved_counts: dict[Unresolved, int]
    proxy_full_stamps: tuple[datetime, ...]
    funding_covered_stamps: tuple[datetime, ...]
    funding_missing_stamps: tuple[datetime, ...]
    funding_covered_count: int
    funding_missing_count: int
    proxy_full: dict[str, PairedStats]
    proxy_matched: dict[str, PairedStats]
    signed_matched: dict[str, PairedStats]


def summarize(
    plans: Sequence[HypotheticalPlan], paths: HourlyPaths, history: FundingHistory | None
) -> StrategyReport:
    selected: list[datetime] = []
    rows: list[Resolved] = []
    unresolved: Counter[Unresolved] = Counter(
        {"missing_entry": 0, "invalid_geometry": 0, "incomplete_path": 0}
    )
    reserved_until = None
    for plan in sorted(plans, key=lambda plan: plan.observable_at):
        opened = next_open(plan.observable_at)
        if reserved_until is not None and opened < reserved_until:
            continue
        reserved_until = opened + HOLD * HOUR
        selected.append(plan.observable_at)
        match _score(plan, paths, history):
            case Resolved() as row:
                rows.append(row)
            case status:
                unresolved[status] += 1
    covered = [row for row in rows if row.signed_funding is not None]
    missing = tuple(row.stamp for row in rows if row.signed_funding is None)
    return StrategyReport(
        len(plans),
        len(plans) - len(selected),
        len(selected),
        tuple(selected),
        dict(unresolved),
        tuple(row.stamp for row in rows),
        tuple(row.stamp for row in covered),
        missing,
        len(covered),
        len(missing),
        _cost_panels(rows),
        _cost_panels(covered),
        _cost_panels(covered, signed=True),
    )
