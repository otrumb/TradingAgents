from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from decimal import Context, Decimal, localcontext
from typing import Final, Literal

from .crypto_funding_repricer import funding_debit
from .crypto_watch_benchmark import Side
from .crypto_watch_benchmark_scoring import ZERO, Stats, _stats
from .crypto_watch_funding import FundingHistory, FundingReplayError
from .crypto_watch_p51_replay import Arm, Pair, Selection
from .crypto_watch_scenario_models import HypotheticalOutcome

Cost = Literal["gross", "proxy", "proxy_double", "exact_nominal", "exact_double"]
PROXY_AXES: Final[tuple[Cost, ...]] = ("gross", "proxy", "proxy_double")
EXACT_AXES: Final[tuple[Cost, ...]] = (*PROXY_AXES, "exact_nominal", "exact_double")


@dataclass(frozen=True, slots=True)
class ReturnPair:
    baseline: Decimal
    retest: Decimal

    @property
    def difference(self) -> Decimal:
        return self.retest - self.baseline


@dataclass(frozen=True, slots=True)
class ArmRecord:
    status: str
    expected_open: datetime | None
    entry_price: Decimal | None
    observation_close: datetime | None
    observation_available_at: datetime | None
    exit_bar_close: datetime | None
    exit_price: Decimal | None
    closed_holding_bars: int | None


@dataclass(frozen=True, slots=True)
class Row:
    stamp: datetime
    signal_close: datetime
    breakout_threshold: Decimal
    structural_stop: Decimal
    reserved_end_exclusive: datetime
    baseline: ArmRecord
    retest: ArmRecord
    entry_improvement: Decimal | None
    returns: dict[Cost, ReturnPair]


@dataclass(frozen=True, slots=True)
class Axis:
    baseline: Stats
    retest_per_opportunity: Stats
    retest_per_fill: Stats
    paired_retest_minus_baseline: Stats
    paired_leave_best_out_expectancy: Decimal | None
    baseline_wins_skipped: int
    baseline_losses_skipped: int
    baseline_flats_skipped: int


@dataclass(frozen=True, slots=True)
class Panel:
    pair_count: int
    paired_stamps: tuple[datetime, ...]
    retest_fill_count: int
    retest_fill_fraction: Decimal | None
    baseline_stop_rate: Decimal | None
    retest_stop_rate_per_fill: Decimal | None
    retest_stop_rate_per_opportunity: Decimal | None
    mean_entry_improvement: Decimal | None
    costs: dict[Cost, Axis]


@dataclass(frozen=True, slots=True)
class Cohort:
    directional_count: int
    overlap_excluded_count: int
    baseline_status_counts: dict[str, int]
    retest_status_counts: dict[str, int]
    retest_selected_fill_count: int
    retest_selected_fill_fraction: Decimal | None
    pair_exclusion_counts: dict[str, int]
    unmatched_exact_funding_count: int | None
    proxy: Panel
    matched_signed_funding: Panel | None
    rows: tuple[Row, ...]


def _quote(exit_mark: HypotheticalOutcome, debit: Decimal | None) -> dict[Cost, Decimal]:
    gross = exit_mark.gross_return
    fees = exit_mark.fee_slippage_return
    proxy = exit_mark.net_return
    funding = exit_mark.funding_return
    assert gross is not None and fees is not None and proxy is not None and funding is not None
    values: dict[Cost, Decimal] = {
        "gross": gross,
        "proxy": proxy,
        "proxy_double": gross - (2 * fees + funding),
    }
    if debit is not None:
        values["exact_nominal"] = gross - (fees + debit)
        values["exact_double"] = gross - (2 * fees + debit)
    return values


def _debit(mark: HypotheticalOutcome, side: Side, history: FundingHistory) -> Decimal | None:
    assert (
        mark.entry_bar is not None and mark.entry_price is not None and mark.outcome_bar is not None
    )
    try:
        return funding_debit(
            history,
            start=mark.entry_bar,
            exit_close=mark.outcome_bar,
            entry_price=mark.entry_price,
            direction=side,
            stopped=mark.status == "stopped",
        )
    except FundingReplayError:
        return None


def _returns(pair: Pair, history: FundingHistory | None) -> dict[Cost, ReturnPair]:
    base, retest = pair.baseline.outcome, pair.retest.outcome
    if base is None or (retest is None and not pair.retest.skipped):
        return {}
    base_debit = retest_debit = None
    if history is not None:
        side = pair.signal.plan.direction
        base_debit = _debit(base, side, history)
        retest_debit = ZERO if retest is None else _debit(retest, side, history)
    matched = base_debit is not None and retest_debit is not None
    base_prices = _quote(base, base_debit if matched else None)
    if retest is None:
        return {axis: ReturnPair(value, ZERO) for axis, value in base_prices.items()}
    retest_prices = _quote(retest, retest_debit if matched else None)
    return {axis: ReturnPair(value, retest_prices[axis]) for axis, value in base_prices.items()}


def _record(arm: Arm) -> ArmRecord:
    mark = arm.outcome
    return ArmRecord(
        arm.status,
        arm.expected_open,
        arm.entry_bar.open if arm.entry_bar else None,
        arm.observation_close,
        arm.observation_available_at,
        mark.outcome_bar if mark else None,
        mark.exit_price if mark else None,
        mark.closed_holding_bars if mark else None,
    )


def _row(pair: Pair, history: FundingHistory | None) -> Row:
    signal = pair.signal
    baseline, retest = _record(pair.baseline), _record(pair.retest)
    improvement = None
    if baseline.entry_price is not None and retest.entry_price is not None:
        sign = 1 if signal.plan.direction == "long" else -1
        improvement = sign * (baseline.entry_price - retest.entry_price) / baseline.entry_price
    return Row(
        signal.plan.observable_at,
        signal.breakout.as_of,
        signal.breakout.threshold,
        signal.plan.invalidation,
        signal.reserved_end,
        baseline,
        retest,
        improvement,
        _returns(pair, history),
    )


def _axis(rows: tuple[Row, ...], cost: Cost) -> Axis:
    pairs = tuple(row.returns[cost] for row in rows)
    differences = tuple(pair.difference for pair in pairs)
    skipped = tuple(row.returns[cost].baseline for row in rows if row.retest.entry_price is None)
    leave_best = None
    if len(differences) > 1:
        best = differences.index(max(differences))
        leave_best = sum(differences[:best] + differences[best + 1 :], ZERO) / (
            len(differences) - 1
        )
    return Axis(
        _stats(tuple(pair.baseline for pair in pairs)),
        _stats(tuple(pair.retest for pair in pairs)),
        _stats(
            tuple(row.returns[cost].retest for row in rows if row.retest.entry_price is not None)
        ),
        _stats(differences),
        leave_best,
        sum(value > ZERO for value in skipped),
        sum(value < ZERO for value in skipped),
        sum(value == ZERO for value in skipped),
    )


def _ratio(count: int, total: int) -> Decimal | None:
    return Decimal(count) / total if total else None


def _panel(rows: tuple[Row, ...], costs: tuple[Cost, ...]) -> Panel:
    fills = sum(row.retest.entry_price is not None for row in rows)
    retest_stops = sum(row.retest.status == "stopped" for row in rows)
    improvements = tuple(row.entry_improvement for row in rows if row.entry_improvement is not None)
    return Panel(
        len(rows),
        tuple(row.stamp for row in rows),
        fills,
        _ratio(fills, len(rows)),
        _ratio(sum(row.baseline.status == "stopped" for row in rows), len(rows)),
        _ratio(retest_stops, fills),
        _ratio(retest_stops, len(rows)),
        sum(improvements, ZERO) / len(improvements) if improvements else None,
        {axis: _axis(rows, axis) for axis in costs},
    )


def summarize_pairs(
    selection: Selection, pairs: tuple[Pair, ...], history: FundingHistory | None
) -> Cohort:
    with localcontext(Context(prec=28)):
        rows = tuple(_row(pair, history) for pair in pairs)
        proxy = tuple(row for row in rows if row.returns)
        covered = tuple(row for row in proxy if "exact_nominal" in row.returns)
        missing = Counter(
            f"baseline:{row.baseline.status}"
            if pair.baseline.outcome is None
            else f"retest:{row.retest.status}"
            for pair, row in zip(pairs, rows, strict=True)
            if not row.returns
        )
        fills = sum(row.retest.entry_price is not None for row in rows)
        return Cohort(
            selection.directional_count,
            selection.directional_count - len(rows),
            dict(Counter(row.baseline.status for row in rows)),
            dict(Counter(row.retest.status for row in rows)),
            fills,
            _ratio(fills, len(rows)),
            dict(missing),
            len(proxy) - len(covered) if history is not None else None,
            _panel(proxy, PROXY_AXES),
            _panel(covered, EXACT_AXES) if history is not None else None,
            rows,
        )
