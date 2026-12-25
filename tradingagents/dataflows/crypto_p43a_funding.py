"""Compare four P4.3A cost arms using only local, symbol-matched funding evidence."""

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from decimal import Context, Decimal, localcontext
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from typing import Final, Literal

from pydantic import AwareDatetime, BaseModel, PositiveInt

from .crypto_derivatives_models import Symbol
from .crypto_funding_repricer import funding_debit
from .crypto_watch_benchmark import Side, _json_value
from .crypto_watch_benchmark_scoring import COSTS, HOUR, Stats, _stats
from .crypto_watch_funding import FundingHistory, FundingReplayError, load_funding_history
from .crypto_watch_p43 import PROTOCOL, CohortName
from .crypto_watch_p43_paths import HORIZONS

_COHORTS: Final[tuple[CohortName, ...]] = ("combined", "long", "short")
_EXITS: Final = ("fixed", "stop_or_horizon")
_MS: Final = timedelta(milliseconds=1)


class _Exit(BaseModel, frozen=True):
    exit_bar_close: AwareDatetime
    closed_holding_hours: PositiveInt
    stopped: bool
    gross: Decimal
    proxy_net: Decimal


class _Row(BaseModel, frozen=True):
    stamp: AwareDatetime
    start: AwareDatetime
    entry: Decimal
    direction: Side
    cohorts: tuple[CohortName, ...]
    fixed: dict[str, _Exit]
    stop_or_horizon: dict[str, _Exit]


class _Cohort(BaseModel, frozen=True):
    selected_count: int
    selected_stamps: tuple[AwareDatetime, ...]
    parity_168h: Literal[True]


class _Symbol(BaseModel, frozen=True):
    symbol: Symbol
    cohorts: dict[CohortName, _Cohort]
    rows: tuple[_Row, ...]


class _Report(BaseModel, frozen=True):
    protocol: str
    start_inclusive_utc: AwareDatetime
    end_exclusive_utc: AwareDatetime
    horizons_hours: tuple[int, ...]
    proxy_costs: dict[str, str]
    symbols: tuple[_Symbol, ...]


@dataclass(frozen=True, slots=True)
class _Arms:
    zero: Decimal
    proxy: Decimal
    exact_nominal: Decimal
    exact_double: Decimal


@dataclass(frozen=True, slots=True)
class _Comparison:
    selected_count: int
    covered_count: int
    missing_count: int
    covered_stamps: tuple[datetime, ...]
    missing_stamps: tuple[datetime, ...]
    arms: dict[str, Stats]


def _validate_selection(symbol: _Symbol, report: _Report) -> None:
    if set(symbol.cohorts) != set(_COHORTS) or any(
        left.stamp >= right.stamp for left, right in pairwise(symbol.rows)
    ):
        raise FundingReplayError(f"Invalid P43 cohort names or row order: {symbol.symbol}")
    for name, cohort in symbol.cohorts.items():
        stamps = tuple(row.stamp for row in symbol.rows if name in row.cohorts)
        if stamps != cohort.selected_stamps or len(stamps) != cohort.selected_count:
            raise FundingReplayError(f"P43 frozen selection mismatch: {symbol.symbol}/{name}")
    for row in symbol.rows:
        start = row.stamp.replace(minute=0, second=0, microsecond=0)
        start += HOUR if row.stamp != start else timedelta(0)
        if (
            not report.start_inclusive_utc <= row.stamp < report.end_exclusive_utc
            or row.stamp.utcoffset() != timedelta(0)
            or row.start.utcoffset() != timedelta(0)
            or row.start != start
            or row.entry <= 0
            or not row.cohorts
            or len(set(row.cohorts)) != len(row.cohorts)
            or not set(row.cohorts) <= {"combined", row.direction}
        ):
            raise FundingReplayError(f"Invalid P43 row: {symbol.symbol} {row.stamp}")
        for horizon in HORIZONS:
            fixed, active = row.fixed[str(horizon)], row.stop_or_horizon[str(horizon)]
            for exit in (fixed, active):
                if (
                    exit.closed_holding_hours > horizon
                    or exit.exit_bar_close != start + exit.closed_holding_hours * HOUR - _MS
                    or exit.exit_bar_close >= report.end_exclusive_utc
                ):
                    raise FundingReplayError(
                        f"Invalid P43 exit interval: {symbol.symbol} {row.stamp}"
                    )
            if (
                fixed.stopped
                or fixed.closed_holding_hours != horizon
                or (not active.stopped and active != fixed)
            ):
                raise FundingReplayError(f"Invalid P43 exit style: {symbol.symbol} {row.stamp}")


def _price(row: _Row, exit: _Exit, history: FundingHistory) -> _Arms | None:
    try:
        debit = funding_debit(
            history,
            start=row.start,
            exit_close=exit.exit_bar_close,
            entry_price=row.entry,
            direction=row.direction,
            stopped=exit.stopped,
        )
    except FundingReplayError:
        # On validated exits and loaded history, funding_debit only raises for a missing slot.
        return None
    nominal = COSTS.round_trip_fee + 2 * COSTS.slippage_per_side
    return _Arms(
        exit.gross,
        exit.proxy_net,
        exit.gross - (nominal + debit),
        exit.gross - (2 * nominal + debit),
    )


def _summarize(rows: tuple[tuple[datetime, _Arms | None], ...]) -> _Comparison:
    covered = tuple((stamp, arms) for stamp, arms in rows if arms is not None)
    missing = tuple(stamp for stamp, arms in rows if arms is None)
    return _Comparison(
        len(rows),
        len(covered),
        len(missing),
        tuple(stamp for stamp, _ in covered),
        missing,
        {
            "zero": _stats(tuple(arms.zero for _, arms in covered)),
            "proxy": _stats(tuple(arms.proxy for _, arms in covered)),
            "exact_nominal": _stats(tuple(arms.exact_nominal for _, arms in covered)),
            "exact_double": _stats(tuple(arms.exact_double for _, arms in covered)),
        },
    )


def _reprice(
    symbol: _Symbol, history: FundingHistory
) -> dict[CohortName, dict[str, dict[int, _Comparison]]]:
    if symbol.symbol != history.symbol:
        raise FundingReplayError(f"Expected {symbol.symbol} funding, got {history.symbol}")
    with localcontext(Context(prec=28)):
        results: dict[CohortName, dict[str, dict[int, _Comparison]]] = {
            name: {style: {} for style in _EXITS} for name in _COHORTS
        }
        for style in _EXITS:
            for horizon in HORIZONS:
                priced = tuple(
                    (row, _price(row, getattr(row, style)[str(horizon)], history))
                    for row in symbol.rows
                )
                for name, cohort in results.items():
                    cohort[style][horizon] = _summarize(
                        tuple((row.stamp, arms) for row, arms in priced if name in row.cohorts)
                    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p43-json", required=True, type=Path)
    parser.add_argument("--funding-root", required=True, type=Path)
    args = parser.parse_args()
    try:
        source = args.p43_json.read_bytes()
        original = json.loads(source)
        report = _Report.model_validate_json(json.dumps(original), strict=True)
        symbols = {symbol.symbol for symbol in report.symbols}
        if (
            report.protocol != PROTOCOL
            or report.proxy_costs != COSTS.model_dump(mode="json")
            or report.horizons_hours != HORIZONS
            or report.start_inclusive_utc >= report.end_exclusive_utc
            or not symbols
            or len(symbols) != len(report.symbols)
            or "p43a_exact_funding" in original
        ):
            raise FundingReplayError(
                "P43 protocol, costs, horizons, window or symbol scope mismatch"
            )

        results = []
        for symbol in report.symbols:
            _validate_selection(symbol, report)
            path = (args.funding_root / f"p43a-{symbol.symbol}-funding-wire.json").resolve()
            digest = sha256(path.read_bytes()).hexdigest()
            history = load_funding_history(path, symbol.symbol)
            if sha256(path.read_bytes()).hexdigest() != digest:
                raise FundingReplayError(f"Funding wire changed during load: {path}")
            results.append(
                {
                    "symbol": symbol.symbol,
                    "funding_wire": {
                        "path": str(path),
                        "sha256": digest,
                        "loaded_slot_count": len(history.by_slot),
                        "first_slot_utc": min(history.by_slot, default=None),
                        "last_slot_utc": max(history.by_slot, default=None),
                    },
                    "cohorts": {
                        name: {
                            style: {h: asdict(mark) for h, mark in exits.items()}
                            for style, exits in cohort.items()
                        }
                        for name, cohort in _reprice(symbol, history).items()
                    },
                }
            )
    except (OSError, KeyError, ValueError, OverflowError) as exc:
        parser.error(f"P4.3A evidence rejected: {exc}")

    original["p43a_exact_funding"] = {
        "protocol": "P4.3A-exact-funding-v1",
        "p43_source": {"path": str(args.p43_json.resolve()), "sha256": sha256(source).hexdigest()},
        "coverage": "Per symbol/cohort/horizon/exit; all four arms use identical covered stamps. "
        "Every held nominal 00:00/08:00/16:00 UTC slot needs a recorded rate and settlement mark. "
        "Entry slot, next open after expiry and entire stop bar excluded. No held slots means zero funding. "
        "A missing held slot excludes the row from all four comparison arms, with no proxy fallback.",
        "costs": "Exact arms subtract signed funding once; only round-trip fee and both sides of "
        "slippage are doubled in exact_double. Zero and proxy use the original P43 row returns.",
        "symbols": results,
    }
    print(json.dumps(original, default=_json_value, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
