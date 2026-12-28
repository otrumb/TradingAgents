"""Frozen P5.1 signal selection and causal hourly replay."""

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from operator import attrgetter
from typing import Final, Literal

from .crypto_models import ContextContractError
from .crypto_watch_backtest import _watch_prefixes, evaluate_hypothetical
from .crypto_watch_benchmark import DECISION_OFFSET, SIDES, Side, Window
from .crypto_watch_benchmark_scoring import COSTS, HORIZONS, HOUR
from .crypto_watch_evaluator import evaluate_watch
from .crypto_watch_models import (
    WaitReason,
    WatchCandle,
    WatchCondition,
    WatchDecision,
    WatchSeries,
    WatchSnapshot,
)
from .crypto_watch_scenario_models import HypotheticalOutcome, HypotheticalPlan

OBSERVATION_BARS: Final = 3
HOLD_BARS: Final = HORIZONS[-1]
MS: Final = timedelta(milliseconds=1)
_BREAKOUT: Final = {
    "long": ("long:close_above_prior_20_high", ">"),
    "short": ("short:close_below_prior_20_low", "<"),
}
EntryStatus = Literal["pending_entry", "invalid_geometry", "pending_path", "stopped", "expired"]
RetestStatus = Literal["pending_observation", "observation_stop", "no_retest"]


@dataclass(frozen=True, slots=True)
class Opportunity:
    plan: HypotheticalPlan
    breakout: WatchCondition

    @property
    def first_observation_open(self) -> datetime:
        return self.breakout.as_of + MS

    @property
    def baseline_open(self) -> datetime:
        return self.plan.observable_at.replace(minute=0, second=0, microsecond=0) + HOUR

    @property
    def reserved_end(self) -> datetime:
        return self.baseline_open + (OBSERVATION_BARS + HOLD_BARS) * HOUR


@dataclass(frozen=True, slots=True)
class Arm:
    status: EntryStatus | RetestStatus
    expected_open: datetime | None = None
    entry_bar: WatchCandle | None = None
    outcome: HypotheticalOutcome | None = None
    observation_close: datetime | None = None
    observation_available_at: datetime | None = None

    @property
    def skipped(self) -> bool:
        return self.status in ("invalid_geometry", "observation_stop", "no_retest")


@dataclass(frozen=True, slots=True)
class Pair:
    signal: Opportunity
    baseline: Arm
    retest: Arm


@dataclass(frozen=True, slots=True)
class Selection:
    directional_count: int
    selected: tuple[Opportunity, ...]


@dataclass(frozen=True, slots=True)
class Signals:
    wait_reasons: dict[WaitReason, int]
    by_side: dict[Side, Selection]


def freeze_signal(decision: WatchDecision) -> Opportunity | None:
    """Take levels from the typed decision, never from a later candle or rendered text."""
    plan = decision.hypothetical
    if plan is None:
        return None
    name, comparison = _BREAKOUT[plan.direction]
    conditions = tuple(
        c
        for c in decision.conditions
        if (c.interval, c.name, c.comparison) == ("1h", name, comparison)
    )
    if len(conditions) != 1 or not conditions[0].met:
        raise ContextContractError(field="P5.1 missing directional breakout condition")
    return Opportunity(plan, conditions[0])


def select(signals: list[Opportunity]) -> Selection:
    """Earliest fixed reservation wins, independently within one symbol and side."""
    chosen: list[Opportunity] = []
    for signal in sorted(signals, key=lambda row: row.plan.observable_at):
        if not chosen or signal.baseline_open >= chosen[-1].reserved_end:
            chosen.append(signal)
    return Selection(len(signals), tuple(chosen))


def collect_signals(archive: WatchSnapshot, window: Window) -> Signals:
    reasons: Counter[WaitReason] = Counter()
    directional: dict[Side, list[Opportunity]] = {side: [] for side in SIDES}
    for prefix in _watch_prefixes(archive, window.stamps()):
        decision = evaluate_watch(prefix)
        signal = freeze_signal(decision)
        if signal is None:
            reasons.update(decision.reasons)
        else:
            directional[signal.plan.direction].append(signal)
    return Signals(dict(reasons), {side: select(rows) for side, rows in directional.items()})


@dataclass(frozen=True, slots=True)
class ReplayClock:
    hourly: WatchSeries
    cutoff: datetime

    def finalized(self, opened: datetime, count: int) -> tuple[WatchCandle, ...]:
        bars = self.hourly.candles
        index = bisect_left(bars, opened, key=attrgetter("open_time"))
        path = bars[index : index + count]
        if len(path) != count or any(
            bar.open_time != opened + i * HOUR or bar.close_time >= self.cutoff
            for i, bar in enumerate(path)
        ):
            return ()
        return path

    def pair(self, signal: Opportunity) -> Pair:
        return Pair(
            signal,
            self._trade(signal.plan, signal.baseline_open),
            self._retest(signal),
        )

    def _trade(self, plan: HypotheticalPlan, opened: datetime) -> Arm:
        first = self.finalized(opened, 1)
        if not first:
            return Arm("pending_entry", opened)
        (bar,) = first
        valid = (
            plan.invalidation < bar.open
            if plan.direction == "long"
            else bar.open < plan.invalidation
        )
        if not valid:
            return Arm("invalid_geometry", opened)
        if not self.finalized(opened, HOLD_BARS):
            return Arm("pending_path", opened, bar)
        costed = plan.model_copy(update={"costs": COSTS})
        outcome = evaluate_hypothetical(costed, self.hourly, self.cutoff)
        assert outcome.status in ("stopped", "expired") and outcome.entry_bar == opened
        return Arm(outcome.status, opened, bar, outcome)

    def _retest(self, signal: Opportunity) -> Arm:
        plan = signal.plan
        level = signal.breakout.threshold
        long = plan.direction == "long"
        opened = signal.first_observation_open
        for _ in range(OBSERVATION_BARS):
            boundary = opened + HOUR
            observable = boundary + DECISION_OFFSET
            bars = self.finalized(opened, 1) if observable < self.cutoff else ()
            if not bars:
                return Arm("pending_observation")
            (bar,) = bars
            stopped = bar.low <= plan.invalidation if long else bar.high >= plan.invalidation
            if stopped:
                return Arm(
                    "observation_stop",
                    observation_close=bar.close_time,
                    observation_available_at=observable,
                )
            confirms = (
                bar.low <= level < min(bar.open, bar.close)
                if long
                else max(bar.open, bar.close) < level <= bar.high
            )
            if confirms:
                # The intervening hour is already open at confirmation; it is not a fill or veto.
                delayed = plan.model_copy(update={"observable_at": observable})
                trade = self._trade(delayed, boundary + HOUR)
                return Arm(
                    trade.status,
                    trade.expected_open,
                    trade.entry_bar,
                    trade.outcome,
                    bar.close_time,
                    observable,
                )
            opened = boundary
        return Arm(
            "no_retest",
            observation_close=opened - MS,
            observation_available_at=opened + DECISION_OFFSET,
        )
