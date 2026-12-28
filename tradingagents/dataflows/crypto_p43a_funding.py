"""Compare four P4.3A cost arms using only local, symbol-matched funding evidence."""

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Context, Decimal, localcontext
from hashlib import sha256
from pathlib import Path
from typing import Final, Literal

from .crypto_funding_repricer import funding_debit
from .crypto_p43a_funding_input import COHORTS, Exit, Report, Row, Selection, validate_selection
from .crypto_watch_benchmark import Window, _json_value
from .crypto_watch_benchmark_scoring import COSTS, ZERO, Stats, _stats
from .crypto_watch_funding import FundingHistory, FundingReplayError, load_funding_history
from .crypto_watch_p43 import PROTOCOL, CohortName
from .crypto_watch_p43_paths import HORIZONS

_Style = Literal["fixed", "stop_or_horizon"]
_Arm = Literal["zero", "proxy", "exact_nominal", "exact_double"]
_EXITS: Final[tuple[_Style, ...]] = ("fixed", "stop_or_horizon")
_ARMS: Final[tuple[_Arm, ...]] = ("zero", "proxy", "exact_nominal", "exact_double")
_Arms = dict[_Arm, Decimal]
_Cell = dict[datetime, _Arms]


@dataclass(frozen=True, slots=True)
class _Coverage:
    selected_count: int
    covered_count: int
    missing_count: int
    covered_stamps: tuple[datetime, ...]
    missing_stamps: tuple[datetime, ...]


@dataclass(frozen=True, slots=True)
class _Comparison(_Coverage):
    arms: dict[_Arm, Stats]


@dataclass(frozen=True, slots=True)
class _Paired:
    stats: Stats
    leave_best_out_expectancy: Decimal | None


@dataclass(frozen=True, slots=True)
class _CommonSample(_Coverage):
    fixed: dict[int, dict[_Arm, Stats]]
    stop_or_horizon: dict[int, dict[_Arm, Stats]]
    paired_stop_minus_fixed: dict[int, dict[_Arm, _Paired]]


@dataclass(frozen=True, slots=True)
class _Repricing:
    cohorts: dict[CohortName, dict[_Style, dict[int, _Comparison]]]
    common_sample: dict[CohortName, _CommonSample]


def _price(row: Row, exit: Exit, history: FundingHistory) -> _Arms | None:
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
    return {
        "zero": exit.gross,
        "proxy": exit.proxy_net,
        "exact_nominal": exit.gross - (nominal + debit),
        "exact_double": exit.gross - (2 * nominal + debit),
    }


def _arm_stats(cell: _Cell, stamps: tuple[datetime, ...]) -> dict[_Arm, Stats]:
    return {arm: _stats(tuple(cell[stamp][arm] for stamp in stamps)) for arm in _ARMS}


def _paired(values: tuple[Decimal, ...]) -> _Paired:
    leave_best_out = None
    if len(values) > 1:
        best = values.index(max(values))
        leave_best_out = sum(values[:best] + values[best + 1 :], ZERO) / (len(values) - 1)
    return _Paired(_stats(values), leave_best_out)


def _common_sample(
    selected: tuple[datetime, ...], cells: dict[_Style, dict[int, _Cell]]
) -> _CommonSample:
    intersection = set(selected).intersection(
        *(cell for by_horizon in cells.values() for cell in by_horizon.values())
    )
    covered = tuple(stamp for stamp in selected if stamp in intersection)
    missing = tuple(stamp for stamp in selected if stamp not in intersection)
    fixed, active = cells["fixed"], cells["stop_or_horizon"]
    return _CommonSample(
        len(selected),
        len(covered),
        len(missing),
        covered,
        missing,
        {h: _arm_stats(fixed[h], covered) for h in HORIZONS},
        {h: _arm_stats(active[h], covered) for h in HORIZONS},
        {
            h: {
                arm: _paired(
                    tuple(active[h][stamp][arm] - fixed[h][stamp][arm] for stamp in covered)
                )
                for arm in _ARMS
            }
            for h in HORIZONS
        },
    )


def _reprice(symbol: Selection, history: FundingHistory) -> _Repricing:
    if symbol.symbol != history.symbol:
        raise FundingReplayError(f"Expected {symbol.symbol} funding, got {history.symbol}")
    with localcontext(Context(prec=28)):
        cells: dict[_Style, dict[int, _Cell]] = {style: {} for style in _EXITS}
        for style in _EXITS:
            for horizon in HORIZONS:
                cells[style][horizon] = {
                    row.stamp: arms
                    for row in symbol.rows
                    if (arms := _price(row, getattr(row, style)[str(horizon)], history)) is not None
                }
        results: dict[CohortName, dict[_Style, dict[int, _Comparison]]] = {}
        common: dict[CohortName, _CommonSample] = {}
        for name in COHORTS:
            selected = symbol.cohorts[name].selected_stamps
            results[name] = {style: {} for style in _EXITS}
            for style, by_horizon in cells.items():
                for horizon, cell in by_horizon.items():
                    covered = tuple(stamp for stamp in selected if stamp in cell)
                    missing = tuple(stamp for stamp in selected if stamp not in cell)
                    results[name][style][horizon] = _Comparison(
                        len(selected),
                        len(covered),
                        len(missing),
                        covered,
                        missing,
                        _arm_stats(cell, covered),
                    )
            common[name] = _common_sample(selected, cells)
    return _Repricing(results, common)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p43-json", required=True, type=Path)
    parser.add_argument("--funding-root", required=True, type=Path)
    args = parser.parse_args()
    try:
        source = args.p43_json.read_bytes()
        original = json.loads(source)
        report = Report.model_validate_json(json.dumps(original), strict=True)
        Window(report.start_inclusive_utc, report.end_exclusive_utc)
        symbols = {symbol.symbol for symbol in report.symbols}
        if (
            report.protocol != PROTOCOL
            or report.proxy_costs != COSTS.model_dump(mode="json")
            or report.horizons_hours != HORIZONS
            or not symbols
            or len(symbols) != len(report.symbols)
            or "p43a_exact_funding" in original
        ):
            raise FundingReplayError(
                "P43 protocol, costs, horizons, window or symbol scope mismatch"
            )

        results = []
        for symbol in report.symbols:
            validate_selection(symbol, report)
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
                    **asdict(_reprice(symbol, history)),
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
        "common_sample_definition": "Per symbol/cohort, intersect covered stamps across every "
        "horizon and both exit styles. Paired differences subtract fixed from stop-or-horizon "
        "for each stamp and arm. Leave-best-out expectancy removes the largest paired difference "
        "(first stamp on ties); null below two pairs.",
        "symbols": results,
    }
    print(json.dumps(original, default=_json_value, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
