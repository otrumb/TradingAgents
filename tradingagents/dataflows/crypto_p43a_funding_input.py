"""Validate frozen P43 selections and exit marks before funding repricing."""

from datetime import timedelta
from decimal import Context, Decimal, DecimalException, localcontext
from itertools import pairwise
from typing import Final, Literal

from pydantic import AwareDatetime, BaseModel, PositiveInt

from .crypto_derivatives_models import Symbol
from .crypto_watch_benchmark import DECISION_OFFSET, Side
from .crypto_watch_benchmark_scoring import COSTS, HOUR
from .crypto_watch_funding import FundingReplayError
from .crypto_watch_p43 import CohortName
from .crypto_watch_p43_paths import HORIZONS

COHORTS: Final[tuple[CohortName, ...]] = ("combined", "long", "short")
_HORIZON_KEYS: Final = frozenset(map(str, HORIZONS))
_MS: Final = timedelta(milliseconds=1)


class Exit(BaseModel, frozen=True):
    exit_bar_close: AwareDatetime
    closed_holding_hours: PositiveInt
    stopped: bool
    gross: Decimal
    proxy_net: Decimal


class Row(BaseModel, frozen=True):
    stamp: AwareDatetime
    start: AwareDatetime
    entry: Decimal
    direction: Side
    cohorts: tuple[CohortName, ...]
    stop_hour: PositiveInt | None
    fixed: dict[str, Exit]
    stop_or_horizon: dict[str, Exit]


class _Cohort(BaseModel, frozen=True):
    selected_count: int
    selected_stamps: tuple[AwareDatetime, ...]
    parity_168h: Literal[True]


class Selection(BaseModel, frozen=True):
    symbol: Symbol
    cohorts: dict[CohortName, _Cohort]
    rows: tuple[Row, ...]


class Report(BaseModel, frozen=True):
    protocol: str
    start_inclusive_utc: AwareDatetime
    end_exclusive_utc: AwareDatetime
    horizons_hours: tuple[int, ...]
    proxy_costs: dict[str, str]
    symbols: tuple[Selection, ...]


def _validate_exits(row: Row, report: Report, label: str) -> None:
    if row.fixed.keys() != _HORIZON_KEYS or row.stop_or_horizon.keys() != _HORIZON_KEYS:
        raise FundingReplayError(f"Invalid P43 exit horizons: {label}")
    stop_hour = row.stop_hour
    if stop_hour is not None and stop_hour > HORIZONS[-1]:
        raise FundingReplayError(f"Invalid P43 stop_hour: {label}")

    stopped: Exit | None = None
    for horizon in HORIZONS:
        fixed, active = row.fixed[str(horizon)], row.stop_or_horizon[str(horizon)]
        for exit in (fixed, active):
            hours = exit.closed_holding_hours
            if (
                hours > horizon
                or exit.exit_bar_close.utcoffset() != timedelta(0)
                or exit.exit_bar_close != row.start + hours * HOUR - _MS
                or exit.exit_bar_close >= report.end_exclusive_utc
            ):
                raise FundingReplayError(f"Invalid P43 exit interval: {label}/{horizon}")
            cost = COSTS.round_trip_fee + 2 * COSTS.slippage_per_side
            cost += COSTS.funding_debit_per_8h * hours / 8
            if exit.proxy_net != exit.gross - cost:
                raise FundingReplayError(f"Invalid P43 proxy_net: {label}/{horizon}")
        if fixed.stopped or fixed.closed_holding_hours != horizon:
            raise FundingReplayError(f"Invalid P43 fixed exit: {label}/{horizon}")
        if stop_hour is None or horizon < stop_hour:
            if active != fixed:
                raise FundingReplayError(f"P43 exit diverges before stop: {label}/{horizon}")
        elif (
            not active.stopped
            or active.closed_holding_hours != stop_hour
            or (stopped is not None and active != stopped)
        ):
            raise FundingReplayError(f"Contradictory P43 stop: {label}/{horizon}")
        else:
            stopped = active


def validate_selection(symbol: Selection, report: Report) -> None:
    if set(symbol.cohorts) != set(COHORTS) or any(
        left.stamp >= right.stamp for left, right in pairwise(symbol.rows)
    ):
        raise FundingReplayError(f"Invalid P43 cohort names or row order: {symbol.symbol}")
    with localcontext(Context(prec=28)):
        for row in symbol.rows:
            label = f"{symbol.symbol} {row.stamp}"
            hour = row.stamp.replace(minute=0, second=0, microsecond=0)
            if (
                not report.start_inclusive_utc <= row.stamp < report.end_exclusive_utc
                or row.stamp.utcoffset() != timedelta(0)
                or row.stamp != hour + DECISION_OFFSET
                or row.start.utcoffset() != timedelta(0)
                or row.start != hour + HOUR
                or row.entry <= 0
                or not row.cohorts
                or len(set(row.cohorts)) != len(row.cohorts)
                or not set(row.cohorts) <= {"combined", row.direction}
            ):
                raise FundingReplayError(f"Invalid P43 row: {label}")
            try:
                _validate_exits(row, report, label)
            except DecimalException as exc:
                raise FundingReplayError(f"Invalid P43 decimal return: {label}") from exc

    for name, cohort in symbol.cohorts.items():
        rows = tuple(row for row in symbol.rows if name in row.cohorts)
        stamps = tuple(row.stamp for row in rows)
        if (
            stamps != cohort.selected_stamps
            or len(stamps) != cohort.selected_count
            or any(stamp.utcoffset() != timedelta(0) for stamp in cohort.selected_stamps)
        ):
            raise FundingReplayError(f"P43 frozen selection mismatch: {symbol.symbol}/{name}")
        if any(
            right.start <= left.fixed[str(HORIZONS[-1])].exit_bar_close
            for left, right in pairwise(rows)
        ):
            raise FundingReplayError(f"P43 overlapping selection: {symbol.symbol}/{name}")
