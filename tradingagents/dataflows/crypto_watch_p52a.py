"""Compare fixed 1R/2R/3R targets against the frozen P4.3 stop-or-expiry baseline."""

import argparse
import csv
import json
from dataclasses import asdict
from decimal import DecimalException
from hashlib import sha256
from pathlib import Path
from typing import Final
from zipfile import BadZipFile

from .crypto_p43a_funding_input import Report, validate_selection
from .crypto_p52a_report import FrozenSelection, compare
from .crypto_watch_archive import load_watch_archive
from .crypto_watch_benchmark import ASSETS, Window, _json_value
from .crypto_watch_benchmark_scoring import COSTS
from .crypto_watch_funding import FundingReplayError, load_funding_history
from .crypto_watch_p43 import PROTOCOL
from .crypto_watch_p43_paths import HORIZONS

_ASSETS: Final = {f"{asset}USDT": asset for asset in ASSETS}


class _FrozenReport(Report):
    symbols: tuple[FrozenSelection, ...]


def _read_frozen(source: bytes) -> _FrozenReport:
    original = json.loads(source)
    report = _FrozenReport.model_validate_json(json.dumps(original), strict=True)
    Window(report.start_inclusive_utc, report.end_exclusive_utc)
    symbols = {selection.symbol for selection in report.symbols}
    if (
        report.protocol != PROTOCOL
        or report.proxy_costs != COSTS.model_dump(mode="json")
        or report.horizons_hours != HORIZONS
        or not symbols
        or len(symbols) != len(report.symbols)
        or not symbols <= _ASSETS.keys()
        or "p43a_exact_funding" in original
    ):
        raise FundingReplayError("P4.3 protocol, costs, horizons or symbol scope mismatch")
    for selection in report.symbols:
        validate_selection(selection, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p43-json", required=True, type=Path)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--funding-root", type=Path, help="Local P4.3A wires; omit for proxy only.")
    args = parser.parse_args()
    try:
        source = args.p43_json.read_bytes()
        frozen = _read_frozen(source)
        symbols = []
        for selection in frozen.symbols:
            symbol = selection.symbol
            archive = load_watch_archive(
                args.archive_root, _ASSETS[symbol], frozen.end_exclusive_utc
            )
            history = provenance = None
            if args.funding_root is not None:
                path = (args.funding_root / f"p43a-{symbol}-funding-wire.json").resolve()
                try:
                    history = load_funding_history(path, symbol)
                except FileNotFoundError:
                    provenance = {"path": str(path), "status": "missing"}
                else:
                    provenance = {"path": str(path), "loaded_slot_count": len(history.by_slot)}
            symbols.append(
                {
                    "symbol": symbol,
                    "funding_wire": provenance,
                    "cohorts": {
                        name: asdict(cohort)
                        for name, cohort in compare(selection, archive, history).items()
                    },
                }
            )
    except (OSError, BadZipFile, csv.Error, ValueError, DecimalException, OverflowError) as exc:
        parser.error(f"P5.2A evidence rejected: {exc}")

    print(
        json.dumps(
            {
                "protocol": "P5.2A-fixed-targets-v1",
                "start_inclusive_utc": frozen.start_inclusive_utc,
                "end_exclusive_utc": frozen.end_exclusive_utc,
                "p43_source": {
                    "path": str(args.p43_json.resolve()),
                    "sha256": sha256(source).hexdigest(),
                },
                "archive_root": str(args.archive_root.resolve()),
                "proxy_costs": frozen.proxy_costs,
                "definitions": {
                    "exits": "168h frozen path; inclusive hits. Stop gap fills at open; target gap at target. "
                    "If the open resolves neither hit and both are touched, report both orders.",
                    "proxy": "All frozen stamps; P4 prorated both-side funding debit by closed holding bars.",
                    "common_exact": "Per symbol/cohort, all seven arms share the intersection of covered stamps. "
                    "Signed settlements exclude entry slot and entire stop or target bar; expiry includes its bar. "
                    "Missing coverage is unavailable, never replaced by proxy.",
                    "doubled": "Only round-trip fee and per-side slippage double; funding unchanged.",
                    "paired": "Target arm minus baseline on each identical stamp.",
                    "leave_best_out": "Remove one largest value in each series (first stamp on ties); null below two.",
                    "drawdown": "Chronological additive fixed-unit-notional drawdown, starting at zero; not account equity.",
                },
                "symbols": symbols,
            },
            default=_json_value,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
