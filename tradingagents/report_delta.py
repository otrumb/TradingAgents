"""Descriptive prior-run facts from typed report snapshots, never decision inputs."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from typing import Generic, Literal, Self, TypeVar

from pydantic import AwareDatetime, Field, field_validator

from tradingagents.dataflows.crypto_models import ContextContractError, FrozenModel
from tradingagents.dataflows.crypto_spot_models import PositivePrice
from tradingagents.dataflows.crypto_watch_models import (
    INTERVALS,
    Direction,
    Interval,
    WaitReason,
    WatchCondition,
    WatchDecision,
)
from tradingagents.dataflows.futures_outlook_models import Leaning, WatchAction
from tradingagents.relative_run import RelativeBias
from tradingagents.spot_decision import MarketBias, SpotAction


class WatchTimeframe(FrozenModel):
    interval: Interval
    signal: Direction
    latest_close: PositivePrice | None
    latest_close_time: AwareDatetime | None
    status: Literal["ok", "unavailable", "insufficient_history", "stale"]


class WatchDetails(FrozenModel):
    """Canonical structured evidence; absent details are not an empty watch."""

    timeframes: tuple[WatchTimeframe, ...]
    conditions: tuple[WatchCondition, ...]

    @field_validator("timeframes")
    @classmethod
    def canonical_timeframes(cls, items: tuple[WatchTimeframe, ...]) -> tuple[WatchTimeframe, ...]:
        by_interval = {item.interval: item for item in items}
        if len(items) != len(INTERVALS) or set(by_interval) != set(INTERVALS):
            raise ContextContractError(field="report watch timeframe coverage")
        return tuple(by_interval[interval] for interval in INTERVALS)

    @field_validator("conditions")
    @classmethod
    def canonical_conditions(cls, items: tuple[WatchCondition, ...]) -> tuple[WatchCondition, ...]:
        keys = {(item.interval, item.name) for item in items}
        if len(keys) != len(items):
            raise ContextContractError(field="report watch condition identity")
        return tuple(sorted(items, key=lambda item: (INTERVALS.index(item.interval), item.name)))

    @classmethod
    def from_decision(cls, decision: WatchDecision) -> Self:
        """Capture facts after the journal validates decision against evidence."""
        return cls(
            timeframes=tuple(
                WatchTimeframe(
                    interval=interval,
                    signal=signal,
                    latest_close=close,
                    latest_close_time=stamp,
                    status=status,
                )
                for interval, signal, close, stamp, status in zip(
                    INTERVALS,
                    (decision.bias, decision.setup, decision.trigger),
                    decision.latest_closes,
                    decision.latest_close_times,
                    decision.statuses,
                    strict=True,
                )
            ),
            conditions=decision.conditions,
        )


class ReportSnapshot(FrozenModel):
    """Compact JSON value for Entry's planned report_snapshot extension.

    Identity and trade date belong to the snapshot. Tickers compare exactly;
    callers must use the same canonical ticker across runs. None means absent
    evidence, distinct from neutral, wait, unavailable, and NO TRADE.
    """

    ticker: str = Field(min_length=1, pattern=r"\S", strict=True)
    trade_date: date = Field(strict=True)
    rating: MarketBias
    spot_action: SpotAction | None = None
    relative_bias: RelativeBias | None = None
    watch_action: WatchAction | None = None
    outlook_leaning: Leaning | None = None
    watch_details: WatchDetails | None = None
    watch_reasons: tuple[WaitReason, ...] | None = None


Value = TypeVar("Value")


@dataclass(frozen=True, slots=True)
class FieldDelta(Generic[Value]):
    """Exact prior/current values; no inferred improvement or score."""

    previous: Value
    current: Value

    @property
    def changed(self) -> bool:
        return self.previous != self.current


@dataclass(frozen=True, slots=True)
class WatchTimeframeDelta(FieldDelta[WatchTimeframe | None]):
    interval: Interval


@dataclass(frozen=True, slots=True)
class WatchConditionDelta(FieldDelta[WatchCondition | None]):
    interval: Interval
    name: str


@dataclass(frozen=True, slots=True)
class WatchDetailsDelta:
    timeframes: tuple[WatchTimeframeDelta, ...]
    conditions: tuple[WatchConditionDelta, ...]


def compare_watch_details(previous: WatchDetails, current: WatchDetails) -> WatchDetailsDelta:
    """Join facts by identity, retaining exact values and added/removed conditions."""
    prior_frames = {item.interval: item for item in previous.timeframes}
    current_frames = {item.interval: item for item in current.timeframes}
    prior_conditions = {(item.interval, item.name): item for item in previous.conditions}
    current_conditions = {(item.interval, item.name): item for item in current.conditions}
    keys = sorted(
        prior_conditions.keys() | current_conditions.keys(),
        key=lambda key: (INTERVALS.index(key[0]), key[1]),
    )
    return WatchDetailsDelta(
        timeframes=tuple(
            WatchTimeframeDelta(prior_frames[interval], current_frames[interval], interval)
            for interval in INTERVALS
        ),
        conditions=tuple(
            WatchConditionDelta(prior_conditions.get(key), current_conditions.get(key), *key)
            for key in keys
        ),
    )


@dataclass(frozen=True, slots=True)
class ReportDelta:
    """Typed facts for rendering; Spot Action remains the supplied value."""

    ticker: str
    previous_date: date
    current_date: date
    rating: FieldDelta[MarketBias]
    spot_action: FieldDelta[SpotAction | None]
    relative_bias: FieldDelta[RelativeBias | None]
    watch_action: FieldDelta[WatchAction | None]
    outlook_leaning: FieldDelta[Leaning | None]
    watch_details: WatchDetailsDelta | None = None
    watch_reasons: FieldDelta[tuple[WaitReason, ...]] | None = None


def compare_prior_report(
    current: ReportSnapshot, history: Iterable[ReportSnapshot]
) -> ReportDelta | None:
    """Select latest strictly earlier same-ticker snapshot and compare fields.

    History need not be sorted. Equal-date candidates use the last supplied
    snapshot, allowing journal append order to break ties deterministically.
    No candidate means no comparison, rather than fabricated unchanged facts.
    """
    previous: ReportSnapshot | None = None
    for candidate in history:
        if candidate.ticker != current.ticker or candidate.trade_date >= current.trade_date:
            continue
        if previous is None or candidate.trade_date >= previous.trade_date:
            previous = candidate
    if previous is None:
        return None
    return compare_report(current, previous)


def compare_report(current: ReportSnapshot, previous: ReportSnapshot) -> ReportDelta:
    """Compare a selected run independently of journal trade-date ordering."""
    return ReportDelta(
        ticker=current.ticker,
        previous_date=previous.trade_date,
        current_date=current.trade_date,
        rating=FieldDelta(previous.rating, current.rating),
        spot_action=FieldDelta(previous.spot_action, current.spot_action),
        relative_bias=FieldDelta(previous.relative_bias, current.relative_bias),
        watch_action=FieldDelta(previous.watch_action, current.watch_action),
        outlook_leaning=FieldDelta(previous.outlook_leaning, current.outlook_leaning),
        watch_reasons=FieldDelta(previous.watch_reasons, current.watch_reasons)
        if previous.watch_reasons is not None and current.watch_reasons is not None
        else None,
        watch_details=compare_watch_details(previous.watch_details, current.watch_details)
        if previous.watch_details is not None and current.watch_details is not None
        else None,
    )
