"""Matched funding coverage and return diagnostics on frozen P5.4 members."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from statistics import median
from typing import Literal

from .crypto_p43a_funding import _price
from .crypto_p43a_funding_input import Selection
from .crypto_p52a_paths import FEE_SLIPPAGE
from .crypto_p52a_report import _net_stats, _NetStats
from .crypto_watch_benchmark_scoring import ZERO
from .crypto_watch_funding import (
    FundingHistory,
    FundingReplayError,
    _exit_cutoff,
    _required_settlements,
)

_CostName = Literal["nominal", "double"]


@dataclass(frozen=True, slots=True)
class _Trade:
    stamp: datetime
    stopped: bool
    proxy: tuple[Decimal, Decimal]
    exact: tuple[Decimal, Decimal] | None
    settlement_count: int | None


@dataclass(frozen=True, slots=True)
class _Arm:
    net: _NetStats
    median: Decimal | None
    leave_worst_out_expectancy: Decimal | None


@dataclass(frozen=True, slots=True)
class _Cost:
    full_proxy: _Arm
    covered_proxy: _Arm
    missing_proxy: _Arm
    exact: _Arm
    selection_effect: Decimal | None
    funding_effect: Decimal | None


@dataclass(frozen=True, slots=True)
class _Sample:
    selected_count: int
    selected_stamps: tuple[datetime, ...]
    stopped_count: int
    covered_count: int
    covered_stamps: tuple[datetime, ...]
    missing_count: int
    missing_stamps: tuple[datetime, ...]
    coverage_ratio: Decimal | None
    no_held_settlement_count: int
    covered_with_held_settlements_count: int
    covered_settlement_count: int
    costs: dict[_CostName, _Cost]


def _price_rows(selection: Selection, history: FundingHistory | None) -> dict[datetime, _Trade]:
    if history is not None and history.symbol != selection.symbol:
        raise FundingReplayError(f"Funding symbol mismatch: {selection.symbol}")
    slots = history if history is not None else FundingHistory(selection.symbol, {})
    results = {}
    for row in selection.rows:
        exit = row.stop_or_horizon["168"]
        prices = _price(row, exit, history) if history is not None else None
        cutoff = _exit_cutoff(exit.exit_bar_close, stopped=exit.stopped)
        count = None
        if prices is not None or history is None:
            try:
                count = sum(1 for _ in _required_settlements(slots, row.start, cutoff))
            except FundingReplayError:
                if prices is not None:
                    raise
                count = None
        results[row.stamp] = _Trade(
            row.stamp,
            exit.stopped,
            (exit.proxy_net, exit.proxy_net - FEE_SLIPPAGE),
            (prices["exact_nominal"], prices["exact_double"]) if prices is not None else None,
            count,
        )
    return results


def _arm(values: tuple[Decimal, ...]) -> _Arm:
    net = _net_stats(values)
    if len(values) < 2:
        return _Arm(net, None, None)
    worst = values.index(min(values))
    return _Arm(
        net,
        median(values),
        sum(values[:worst] + values[worst + 1 :], ZERO) / (len(values) - 1),
    )


def _effect(after: _Arm, before: _Arm) -> Decimal | None:
    if after.net.count < 2 or before.net.count < 2:
        return None
    assert after.net.stats.expectancy is not None and before.net.stats.expectancy is not None
    return after.net.stats.expectancy - before.net.stats.expectancy


def _sample(rows: tuple[_Trade, ...]) -> _Sample:
    covered = tuple((row, row.exact) for row in rows if row.exact is not None)
    missing = tuple(row for row in rows if row.exact is None)
    costs: dict[_CostName, _Cost] = {}
    for name, index in (("nominal", 0), ("double", 1)):
        full_proxy = _arm(tuple(row.proxy[index] for row in rows))
        covered_proxy = _arm(tuple(row.proxy[index] for row, _ in covered))
        missing_proxy = _arm(tuple(row.proxy[index] for row in missing))
        exact = _arm(tuple(price[index] for _, price in covered))
        costs[name] = _Cost(
            full_proxy,
            covered_proxy,
            missing_proxy,
            exact,
            _effect(covered_proxy, full_proxy),
            _effect(exact, covered_proxy),
        )
    return _Sample(
        len(rows),
        tuple(row.stamp for row in rows),
        sum(row.stopped for row in rows),
        len(covered),
        tuple(row.stamp for row, _ in covered),
        len(missing),
        tuple(row.stamp for row in missing),
        Decimal(len(covered)) / len(rows) if rows else None,
        sum(row.settlement_count == 0 for row in rows),
        sum(bool(row.settlement_count) for row, _ in covered),
        sum(row.settlement_count or 0 for row, _ in covered),
        costs,
    )
