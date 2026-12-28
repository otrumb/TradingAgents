"""Summarize paired P5.2A exits on frozen per-symbol cohorts."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Context, Decimal, localcontext
from typing import Final

from .crypto_funding_repricer import funding_debit
from .crypto_p43a_funding_input import COHORTS, Selection
from .crypto_p52a_paths import FEE_SLIPPAGE, ExitKind, Fill, FrozenRow, replay
from .crypto_watch_benchmark_scoring import ZERO, Stats, _stats
from .crypto_watch_funding import FundingHistory, FundingReplayError
from .crypto_watch_models import WatchSnapshot
from .crypto_watch_p43 import CohortName
from .crypto_watch_p43_paths import MULTIPLES

_BASELINE: Final = "stop_or_expiry"


class FrozenSelection(Selection):
    rows: tuple[FrozenRow, ...]


@dataclass(frozen=True, slots=True)
class _Prices:
    nominal: Decimal
    doubled: Decimal


@dataclass(frozen=True, slots=True)
class _Outcome:
    kind: ExitKind
    net: _Prices


@dataclass(frozen=True, slots=True)
class _Priced:
    stamp: datetime
    proxy: dict[str, _Outcome]
    exact: dict[str, _Outcome] | None


@dataclass(frozen=True, slots=True)
class _NetStats:
    count: int
    total: Decimal | None
    stats: Stats
    leave_best_out_expectancy: Decimal | None


@dataclass(frozen=True, slots=True)
class _CostStats:
    nominal: _NetStats
    doubled: _NetStats


@dataclass(frozen=True, slots=True)
class _Arm:
    stop_count: int
    target_count: int
    expiry_count: int
    net: _CostStats
    paired_minus_baseline: _CostStats | None


@dataclass(frozen=True, slots=True)
class _Sample:
    count: int
    stamps: tuple[datetime, ...]
    ambiguous_counts: dict[int, int]
    arms: dict[str, _Arm]


@dataclass(frozen=True, slots=True)
class _Cohort:
    proxy: _Sample
    common_exact: _Sample
    exact_missing_count: int
    exact_missing_stamps: tuple[datetime, ...]


def _exact(row: FrozenRow, fill: Fill, history: FundingHistory) -> _Outcome:
    debit = funding_debit(
        history,
        start=row.start,
        exit_close=fill.close,
        entry_price=row.entry,
        direction=row.direction,
        stopped=fill.kind != "expiry",  # Targets and stops exclude the entire exit bar.
    )
    return _Outcome(
        fill.kind,
        _Prices(fill.gross - (FEE_SLIPPAGE + debit), fill.gross - (2 * FEE_SLIPPAGE + debit)),
    )


def _net_stats(values: tuple[Decimal, ...]) -> _NetStats:
    best = values.index(max(values)) if len(values) > 1 else None
    return _NetStats(
        len(values),
        sum(values, ZERO) if values else None,
        _stats(values),
        sum(values[:best] + values[best + 1 :], ZERO) / (len(values) - 1)
        if best is not None
        else None,
    )


def _cost_stats(values: tuple[_Prices, ...]) -> _CostStats:
    return _CostStats(
        _net_stats(tuple(value.nominal for value in values)),
        _net_stats(tuple(value.doubled for value in values)),
    )


def _sample(stamps: tuple[datetime, ...], rows: Sequence[dict[str, _Outcome]]) -> _Sample:
    ambiguous = {
        r: sum(row[f"{r}R_stop_first"].kind != row[f"{r}R_target_first"].kind for row in rows)
        for r in MULTIPLES
    }
    arms = {}
    baseline = tuple(row[_BASELINE].net for row in rows)
    for name in (
        _BASELINE,
        *(f"{r}R_{branch}" for r in MULTIPLES for branch in ("stop_first", "target_first")),
    ):
        exits = tuple(row[name] for row in rows)
        counts = Counter(exit.kind for exit in exits)
        net = tuple(exit.net for exit in exits)
        paired = (
            None
            if name == _BASELINE
            else _cost_stats(
                tuple(
                    _Prices(value.nominal - base.nominal, value.doubled - base.doubled)
                    for value, base in zip(net, baseline, strict=True)
                )
            )
        )
        arms[name] = _Arm(
            counts["stop"], counts["target"], counts["expiry"], _cost_stats(net), paired
        )
    return _Sample(len(stamps), stamps, ambiguous, arms)


def _cohort(stamps: tuple[datetime, ...], rows: Sequence[_Priced]) -> _Cohort:
    covered = tuple((row.stamp, row.exact) for row in rows if row.exact is not None)
    missing = tuple(row.stamp for row in rows if row.exact is None)
    return _Cohort(
        _sample(stamps, tuple(row.proxy for row in rows)),
        _sample(tuple(stamp for stamp, _ in covered), tuple(outcomes for _, outcomes in covered)),
        len(missing),
        missing,
    )


def compare(
    selection: FrozenSelection, archive: WatchSnapshot, history: FundingHistory | None
) -> dict[CohortName, _Cohort]:
    cutoff = archive.cutoff
    if (
        cutoff is None
        or selection.symbol != archive.symbol
        or (history is not None and selection.symbol != history.symbol)
    ):
        raise FundingReplayError(f"P5.2A archive/funding scope mismatch: {selection.symbol}")
    priced: dict[datetime, _Priced] = {}
    with localcontext(Context(prec=28)):
        for row in selection.rows:
            exits = replay(row, archive.series[2], cutoff)
            fills = {_BASELINE: exits.baseline}
            for r, branches in exits.targets.items():
                fills[f"{r}R_stop_first"] = branches.stop_first
                fills[f"{r}R_target_first"] = branches.target_first
            exact = None
            if history is not None:
                try:
                    exact = {name: _exact(row, fill, history) for name, fill in fills.items()}
                except FundingReplayError:
                    exact = None
            proxy = {
                name: _Outcome(fill.kind, _Prices(fill.proxy_net(1), fill.proxy_net(2)))
                for name, fill in fills.items()
            }
            priced[row.stamp] = _Priced(row.stamp, proxy, exact)
        return {
            name: _cohort(cohort.selected_stamps, tuple(priced[s] for s in cohort.selected_stamps))
            for name in COHORTS
            for cohort in (selection.cohorts[name],)
        }
