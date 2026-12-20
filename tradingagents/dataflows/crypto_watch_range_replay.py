"""Offline 1h range reaction and retest research, separate from live Watch."""

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from decimal import Context, Decimal, localcontext
from operator import attrgetter
from typing import Final, Literal, assert_never

from .crypto_models import ContextContractError
from .crypto_spot_models import SpotSymbol
from .crypto_watch_backtest import DEFAULT_COSTS, _watch_prefixes
from .crypto_watch_models import DURATIONS, EPOCH, WatchCandle, WatchSnapshot
from .crypto_watch_scenario_models import WatchCosts

Side = Literal["long", "short"]
_HOUR: Final = DURATIONS["1h"]
_CLOSE_OFFSET: Final = timedelta(milliseconds=1)
_TICK: Final = timedelta(microseconds=1)
_LOOKBACK: Final = 20
_HOLD: Final = 168
_RETEST_BARS: Final = 3


@dataclass(frozen=True, slots=True)
class _Signal:
    side: Side
    observable_at: datetime
    signal_open: datetime
    lower: Decimal
    upper: Decimal
    stop: Decimal


@dataclass(frozen=True, slots=True)
class RangeReplayRow:
    observable_at: datetime
    signal_open: datetime
    entry_open: datetime
    maturity_at: datetime
    lower: Decimal
    upper: Decimal
    stop: Decimal
    entry_price: Decimal
    exit_close: datetime
    exit_price: Decimal
    closed_holding_bars: int
    stopped: bool
    net_return: Decimal


@dataclass(frozen=True, slots=True)
class RangeReplayMetrics:
    count: int
    stop_count: int
    win_count: int
    stop_rate: Decimal | None
    win_rate: Decimal | None
    mean_net_return: Decimal | None


@dataclass(frozen=True, slots=True)
class RangeReplaySide:
    ambiguous_count: int
    invalid_count: int
    pending_count: int
    completed: tuple[RangeReplayRow, ...]
    selected: tuple[RangeReplayRow, ...]
    completed_metrics: RangeReplayMetrics
    selected_metrics: RangeReplayMetrics

    @property
    def candidate_count(self) -> int:
        return self.invalid_count + self.pending_count + self.completed_count

    @property
    def completed_count(self) -> int:
        return self.completed_metrics.count

    @property
    def selected_count(self) -> int:
        return self.selected_metrics.count


@dataclass(frozen=True, slots=True)
class RangeReplay:
    symbol: SpotSymbol
    decision_count: int
    insufficient_history_count: int
    no_signal_count: int
    long: RangeReplaySide
    short: RangeReplaySide


@dataclass(frozen=True, slots=True)
class RangeRetestSide(RangeReplaySide):
    reaction_count: int
    retest_pending_count: int
    expired_count: int
    invalidated_count: int
    ambiguous_retest_count: int
    duplicate_confirmation_count: int

    @property
    def confirmed_count(self) -> int:
        return self.candidate_count


@dataclass(frozen=True, slots=True)
class RangeRetestReplay(RangeReplay):
    long: RangeRetestSide
    short: RangeRetestSide


def _closed_hour_open(cutoff: datetime) -> datetime:
    closed_hours = (cutoff - EPOCH + _CLOSE_OFFSET - _TICK) // _HOUR
    return EPOCH + (closed_hours - 1) * _HOUR


def _signal(prefix: WatchSnapshot) -> _Signal | Literal["insufficient", "none", "ambiguous"]:
    """Require scheduled signal candle, not just most recent available candle."""
    assert prefix.cutoff is not None and prefix.observable_at is not None
    bars = prefix.series[2].candles[-(_LOOKBACK + 1) :]
    expected_open = _closed_hour_open(prefix.cutoff)
    if len(bars) != _LOOKBACK + 1 or any(
        candle.open_time != expected_open - (_LOOKBACK - index) * _HOUR
        for index, candle in enumerate(bars)
    ):
        return "insufficient"
    candle = bars[-1]
    lower = min(bar.low for bar in bars[:-1])
    upper = max(bar.high for bar in bars[:-1])
    if not lower < candle.close < upper:
        return "none"
    lower_touched, upper_touched = candle.low <= lower, candle.high >= upper
    if lower_touched and upper_touched:
        return "ambiguous"
    if lower_touched:
        return _Signal("long", prefix.observable_at, expected_open, lower, upper, candle.low)
    if upper_touched:
        return _Signal("short", prefix.observable_at, expected_open, lower, upper, candle.high)
    return "none"


def _score(
    signal: _Signal, candles: tuple[WatchCandle, ...], costs: WatchCosts
) -> RangeReplayRow | Literal["invalid", "pending"]:
    """Inspect entry open, then require full maturity before simulating any exit."""
    offset = signal.observable_at - EPOCH
    entry_open = EPOCH + ((offset + _HOUR - _TICK) // _HOUR) * _HOUR
    start = bisect_left(candles, entry_open, key=attrgetter("open_time"))
    bars = candles[start : start + _HOLD]
    if not bars or bars[0].open_time != entry_open:
        return "pending"
    entry = bars[0].open
    match signal.side:
        case "long":
            sign = 1
        case "short":
            sign = -1
        case unreachable:
            assert_never(unreachable)
    if not signal.lower < entry < signal.upper or (
        entry <= signal.stop if sign > 0 else entry >= signal.stop
    ):
        return "invalid"
    if len(bars) != _HOLD or bars[-1].open_time != entry_open + (_HOLD - 1) * _HOUR:
        return "pending"
    for bar_count, candle in enumerate(bars, start=1):
        if sign > 0:
            stopped = candle.low <= signal.stop
            stop_fill = min(candle.open, signal.stop)
        else:
            stopped = candle.high >= signal.stop
            stop_fill = max(candle.open, signal.stop)
        if stopped:
            count, exit_price = bar_count, stop_fill
            break
    else:
        count, candle, stopped = _HOLD, bars[-1], False
        exit_price = candle.close
    with localcontext(Context(prec=28)):
        gross = sign * (exit_price - entry) / entry
        fee_slippage = costs.round_trip_fee + 2 * costs.slippage_per_side
        funding = costs.funding_debit_per_8h * Decimal(count) / 8
        net = gross - (fee_slippage + funding)
    return RangeReplayRow(
        signal.observable_at,
        signal.signal_open,
        entry_open,
        entry_open + _HOLD * _HOUR,
        signal.lower,
        signal.upper,
        signal.stop,
        entry,
        candle.close_time,
        exit_price,
        count,
        stopped,
        net,
    )


def _metrics(rows: tuple[RangeReplayRow, ...]) -> RangeReplayMetrics:
    count = len(rows)
    stops = sum(row.stopped for row in rows)
    wins = sum(row.net_return > 0 for row in rows)
    if not count:
        return RangeReplayMetrics(0, 0, 0, None, None, None)
    with localcontext(Context(prec=28)):
        mean = sum((row.net_return for row in rows), Decimal(0)) / count
        return RangeReplayMetrics(
            count, stops, wins, Decimal(stops) / count, Decimal(wins) / count, mean
        )


def _select(completed: list[tuple[Side, RangeReplayRow]]) -> list[tuple[Side, RangeReplayRow]]:
    selected: list[tuple[Side, RangeReplayRow]] = []
    last_end = None
    for side, row in sorted(
        completed, key=lambda item: (item[1].maturity_at, item[1].observable_at)
    ):
        if last_end is None or row.entry_open >= last_end:
            selected.append((side, row))
            last_end = row.maturity_at
    return selected


def replay_range_reversal(
    archive: WatchSnapshot,
    decision_times: tuple[datetime, ...],
    costs: WatchCosts = DEFAULT_COSTS,
) -> RangeReplay:
    """Score one opportunity per supplied stamp from an already verified BTC/ETH archive.

    Ambiguous stamps count once in each side and never as candidates. Missing exact
    entry or maturity is pending; metrics use only their own completed or selected
    rows as denominator, and wins require strictly positive net returns. Full
    holding windows cannot overlap, even if the actual trade stopped early.
    """
    if archive.asset not in ("BTC", "ETH"):
        raise ContextContractError(field="range replay asset")
    decisions: Counter[str] = Counter()
    invalid: Counter[Side] = Counter()
    pending: Counter[Side] = Counter()
    completed: list[tuple[Side, RangeReplayRow]] = []
    for prefix in _watch_prefixes(archive, decision_times):
        match _signal(prefix):
            case "insufficient" | "none" | "ambiguous" as skipped:
                decisions[skipped] += 1
            case _Signal() as signal:
                match _score(signal, archive.series[2].candles, costs):
                    case "invalid":
                        invalid[signal.side] += 1
                    case "pending":
                        pending[signal.side] += 1
                    case RangeReplayRow() as row:
                        completed.append((signal.side, row))
                    case unreachable_score:
                        assert_never(unreachable_score)
            case unreachable_signal:
                assert_never(unreachable_signal)

    selected = _select(completed)

    def summarize(side: Side) -> RangeReplaySide:
        all_rows = tuple(row for direction, row in completed if direction == side)
        kept = tuple(row for direction, row in selected if direction == side)
        return RangeReplaySide(
            decisions["ambiguous"],
            invalid[side],
            pending[side],
            all_rows,
            kept,
            _metrics(all_rows),
            _metrics(kept),
        )

    return RangeReplay(
        archive.symbol,
        len(decision_times),
        decisions["insufficient"],
        decisions["none"],
        summarize("long"),
        summarize("short"),
    )


_RetestEnd = Literal["retest_pending", "expired", "invalidated", "ambiguous_retest"]


def _retest(
    reaction: _Signal, observations: dict[datetime, tuple[datetime, WatchCandle]]
) -> tuple[datetime, WatchCandle] | _RetestEnd:
    """Resolve only consecutive observed hours against the reaction's frozen range."""
    lower, upper = reaction.lower, reaction.upper
    for step in range(1, _RETEST_BARS + 1):
        observation = observations.get(reaction.signal_open + step * _HOUR)
        if observation is None:
            return "retest_pending"
        _, bar = observation
        bottom, top = bar.low <= lower, bar.high >= upper
        if bottom and top:
            return "ambiguous_retest"
        if not lower < bar.close < upper:
            return "invalidated"
        match reaction.side:
            case "long":
                adverse, touched = bar.low < reaction.stop, bottom
            case "short":
                adverse, touched = bar.high > reaction.stop, top
            case unreachable:
                assert_never(unreachable)
        if adverse:
            return "invalidated"
        if touched and lower < bar.open < upper:
            return observation
    return "expired"


def replay_range_retest(
    archive: WatchSnapshot,
    decision_times: tuple[datetime, ...],
    costs: WatchCosts = DEFAULT_COSTS,
) -> RangeRetestReplay:
    """Replay a fixed three-hour BTC/ETH retest using only supplied observations.

    Use the first stamp per scheduled closed hour. The oldest eligible reaction
    owns a shared confirmation. Rows keep the reaction's signal_open and use the
    confirmation's observable_at for entry. Outcome bars may run to archive cutoff.

    ambiguous_retest_count is included in invalidated_count. Inherited invalid_count
    and pending_count apply only after confirmation; confirmed_count counts all
    scored candidates, including those that could not enter or mature.
    """
    if archive.asset not in ("BTC", "ETH"):
        raise ContextContractError(field="range replay asset")
    decisions: Counter[str] = Counter()
    reactions: list[_Signal] = []
    observations: dict[datetime, tuple[datetime, WatchCandle]] = {}
    last_hour = None
    for prefix in _watch_prefixes(archive, decision_times):
        assert prefix.cutoff is not None and prefix.observable_at is not None
        hour = _closed_hour_open(prefix.cutoff)
        if hour == last_hour:
            continue
        last_hour = hour
        bars = prefix.series[2].candles
        if bars and bars[-1].open_time == hour:
            observations[hour] = (prefix.observable_at, bars[-1])
        match _signal(prefix):
            case "insufficient" | "none" | "ambiguous" as skipped:
                decisions[skipped] += 1
            case _Signal() as reaction:
                reactions.append(reaction)
            case unreachable_signal:
                assert_never(unreachable_signal)

    counts: dict[Side, Counter[str]] = {"long": Counter(), "short": Counter()}
    used_confirmations: set[datetime] = set()
    completed: list[tuple[Side, RangeReplayRow]] = []
    for reaction in reactions:
        side = reaction.side
        counts[side]["reaction"] += 1
        match _retest(reaction, observations):
            case "retest_pending" | "expired" | "invalidated" | "ambiguous_retest" as ended:
                counts[side][ended] += 1
            case (observable_at, bar):
                if bar.open_time in used_confirmations:
                    counts[side]["duplicate_confirmation"] += 1
                    continue
                used_confirmations.add(bar.open_time)
                signal = replace(reaction, observable_at=observable_at)
                match _score(signal, archive.series[2].candles, costs):
                    case "invalid" | "pending" as unscored:
                        counts[side][unscored] += 1
                    case RangeReplayRow() as row:
                        completed.append((side, row))
                    case unreachable_score:
                        assert_never(unreachable_score)
            case unreachable_retest:
                assert_never(unreachable_retest)

    selected = _select(completed)

    def summarize(side: Side) -> RangeRetestSide:
        count = counts[side]
        all_rows = tuple(row for direction, row in completed if direction == side)
        kept = tuple(row for direction, row in selected if direction == side)
        return RangeRetestSide(
            ambiguous_count=decisions["ambiguous"],
            invalid_count=count["invalid"],
            pending_count=count["pending"],
            completed=all_rows,
            selected=kept,
            completed_metrics=_metrics(all_rows),
            selected_metrics=_metrics(kept),
            reaction_count=count["reaction"],
            retest_pending_count=count["retest_pending"],
            expired_count=count["expired"],
            invalidated_count=count["invalidated"] + count["ambiguous_retest"],
            ambiguous_retest_count=count["ambiguous_retest"],
            duplicate_confirmation_count=count["duplicate_confirmation"],
        )

    return RangeRetestReplay(
        archive.symbol,
        len(decision_times),
        decisions["insufficient"],
        decisions["none"],
        summarize("long"),
        summarize("short"),
    )
