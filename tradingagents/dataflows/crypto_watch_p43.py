"""Report P4.3A (zero/proxy), B and D from local P4.1 evidence only."""

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Context, Decimal, localcontext
from itertools import pairwise
from pathlib import Path
from typing import Final, Literal, TypedDict
from zipfile import BadZipFile

from .crypto_models import ContextContractError
from .crypto_watch_archive import load_watch_archive
from .crypto_watch_backtest import _watch_prefixes
from .crypto_watch_benchmark import ASSETS, SIDES, Window, _json_value
from .crypto_watch_benchmark_scoring import COSTS, ZERO, Return, Stats, _axis
from .crypto_watch_evaluator import evaluate_watch
from .crypto_watch_models import WatchSnapshot
from .crypto_watch_p43_paths import (
    HORIZONS,
    MULTIPLES,
    Exit,
    Geometry,
    PathMarks,
    Reach,
    Recovery,
    geometry,
    mark_path,
)

CohortName = Literal["combined", "long", "short"]
PROTOCOL: Final = "P4.3A-zero-proxy/B/D-v1"


class FrozenAxis(TypedDict):
    gross: dict[str, str | None]
    net: dict[str, str | None]


class Frozen168(TypedDict):
    selected_count: int
    selected_stamps: list[str]
    fixed: FrozenAxis
    stop_or_expiry: FrozenAxis
    mean_gross_mae: str | None
    mean_gross_mfe: str | None
    stopped_count: int
    stop_rate: str | None


class FrozenBaseline(TypedDict):
    horizons: dict[str, Frozen168]


class FrozenSymbol(TypedDict):
    symbol: str
    baseline: FrozenBaseline
    baseline_by_side: dict[str, FrozenBaseline]


class FrozenReport(TypedDict):
    protocol: str
    costs: dict[str, str]
    start_inclusive_utc: str
    end_exclusive_utc: str
    symbols: list[FrozenSymbol]


@dataclass(frozen=True, slots=True)
class ExitSummary:
    zero: Stats
    proxy: Stats
    mean_gross_mae: Decimal | None
    mean_gross_mfe: Decimal | None
    stopped_count: int


@dataclass(frozen=True, slots=True)
class CohortReport:
    selected_count: int
    selected_stamps: tuple[datetime, ...]
    parity_168h: Literal[True]
    fixed: dict[int, ExitSummary]
    stop_or_horizon: dict[int, ExitSummary]
    stop_hours: dict[int, int]
    post_stop_evaluable_count: int
    post_stop_missing_count: int
    post_stop_recovered_count: int
    post_stop_entry_touched_count: int
    post_stop_recovered_beyond_entry_count: int
    post_stop_gap_over_entry_count: int
    post_stop_positive_168h_count: int
    r_before_stop: dict[int, dict[str, int]]


class RowDocument(TypedDict):
    stamp: datetime
    start: datetime
    entry: Decimal
    direction: Literal["long", "short"]
    stop_level: Decimal
    stop_hour: int | None
    post_stop: Recovery | None
    r_before_stop: dict[int, Reach]
    fixed: dict[int, Exit]
    stop_or_horizon: dict[int, Exit]
    geometry: Geometry
    cohorts: tuple[CohortName, ...]


@dataclass(frozen=True, slots=True)
class SymbolReport:
    symbol: str
    cohorts: dict[CohortName, CohortReport]
    rows: tuple[RowDocument, ...]


def _summarize(exits: tuple[Exit, ...]) -> ExitSummary:
    axis = _axis(tuple(Return(exit.gross, exit.proxy_net) for exit in exits))
    return ExitSummary(
        axis.gross,
        axis.net,
        sum((exit.gross_mae for exit in exits), ZERO) / len(exits) if exits else None,
        sum((exit.gross_mfe for exit in exits), ZERO) / len(exits) if exits else None,
        sum(exit.stopped for exit in exits),
    )


def _cohort(rows: tuple[PathMarks, ...], expected: Frozen168, name: str) -> CohortReport:
    with localcontext(Context(prec=28)):
        fixed = {h: _summarize(tuple(row.fixed[h] for row in rows)) for h in HORIZONS}
        stop = {h: _summarize(tuple(row.stop_or_horizon[h] for row in rows)) for h in HORIZONS}
        count = len(rows)
        stamps = tuple(row.stamp for row in rows)
        checks = {
            "selected_count": count,
            "selected_stamps": stamps,
            "fixed": {"gross": asdict(fixed[168].zero), "net": asdict(fixed[168].proxy)},
            "stop_or_expiry": {"gross": asdict(stop[168].zero), "net": asdict(stop[168].proxy)},
            "mean_gross_mae": fixed[168].mean_gross_mae,
            "mean_gross_mfe": fixed[168].mean_gross_mfe,
            "stopped_count": stop[168].stopped_count,
            "stop_rate": Decimal(stop[168].stopped_count) / count if count else None,
        }
    for key, value in json.loads(json.dumps(checks, default=_json_value)).items():
        if expected[key] != value:
            raise ContextContractError(field=f"P4.1 parity mismatch: {name} 168h {key}")
    if any(right.start <= left.fixed[168].exit_bar_close for left, right in pairwise(rows)):
        raise ContextContractError(field=f"P4.1 overlapping or unordered stamps: {name}")
    recovery = tuple(row.post_stop for row in rows if row.post_stop is not None)
    timing = Counter(row.stop_hour for row in rows if row.stop_hour is not None)
    return CohortReport(
        count,
        stamps,
        True,
        fixed,
        stop,
        dict(timing),
        len(recovery),
        stop[168].stopped_count - len(recovery),
        sum(mark.recovered_entry for mark in recovery),
        sum(mark.entry_touched for mark in recovery),
        sum(mark.recovered_beyond_entry for mark in recovery),
        sum(mark.gap_over_entry for mark in recovery),
        sum(mark.positive_at_168h for mark in recovery),
        {r: dict(Counter(row.r_before_stop[r] for row in rows)) for r in MULTIPLES},
    )


def replay_symbol(archive: WatchSnapshot, window: Window, frozen: FrozenSymbol) -> SymbolReport:
    if archive.symbol != frozen["symbol"] or archive.cutoff != window.end:
        raise ContextContractError(field=f"P4.3 archive scope: {archive.symbol}")
    baseline: dict[CohortName, FrozenBaseline] = {
        "combined": frozen["baseline"],
        "long": frozen["baseline_by_side"]["long"],
        "short": frozen["baseline_by_side"]["short"],
    }
    expected = {name: record["horizons"]["168"] for name, record in baseline.items()}
    selections = {
        name: tuple(datetime.fromisoformat(raw) for raw in summary["selected_stamps"])
        for name, summary in expected.items()
    }
    stamps = tuple(sorted(set().union(*selections.values())))
    if not set(stamps).issubset(window.stamps()):
        raise ContextContractError(field=f"P4.1 stamp outside decision clock: {archive.symbol}")
    memberships = {name: set(selected) for name, selected in selections.items()}
    paths: dict[datetime, PathMarks] = {}
    rows: list[RowDocument] = []
    for prefix in _watch_prefixes(archive, stamps):
        plan = evaluate_watch(prefix).hypothetical
        if plan is None:
            raise ContextContractError(
                field=f"P4.1 missing baseline direction: {archive.symbol} {prefix.observable_at}"
            )
        path = mark_path(plan, archive.series[2], window.end)
        cohorts = tuple(name for name, selected in memberships.items() if path.stamp in selected)
        if any(side in cohorts and side != path.direction for side in SIDES):
            raise ContextContractError(field=f"P4.1 side mismatch: {archive.symbol} {path.stamp}")
        paths[path.stamp] = path
        rows.append(
            {
                "stamp": path.stamp,
                "start": path.start,
                "entry": path.entry,
                "direction": path.direction,
                "stop_level": path.stop_level,
                "stop_hour": path.stop_hour,
                "post_stop": path.post_stop,
                "r_before_stop": path.r_before_stop,
                "fixed": path.fixed,
                "stop_or_horizon": path.stop_or_horizon,
                "cohorts": cohorts,
                "geometry": geometry(path, prefix.series[1].candles),
            }
        )
    return SymbolReport(
        archive.symbol,
        {
            name: _cohort(
                tuple(paths[stamp] for stamp in selected),
                expected[name],
                f"{archive.symbol}/{name}",
            )
            for name, selected in selections.items()
        },
        tuple(rows),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--baseline-json", required=True, type=Path)
    args = parser.parse_args()
    try:
        frozen: FrozenReport = json.loads(args.baseline_json.read_bytes())
        if frozen["protocol"] != "P4.1/P4.2-v1" or frozen["costs"] != COSTS.model_dump(mode="json"):
            raise ContextContractError(field="P4.1 frozen protocol or proxy cost mismatch")
        window = Window(
            datetime.fromisoformat(frozen["start_inclusive_utc"]),
            datetime.fromisoformat(frozen["end_exclusive_utc"]),
        )
        assets = {f"{asset}USDT": asset for asset in ASSETS}
        symbols = [row["symbol"] for row in frozen["symbols"]]
        if not symbols or len(set(symbols)) != len(symbols) or not set(symbols) <= assets.keys():
            raise ContextContractError(field="P4.1 missing, duplicate, or unsupported symbols")
        results = [
            replay_symbol(
                load_watch_archive(args.archive_root, assets[row["symbol"]], window.end),
                window,
                row,
            )
            for row in frozen["symbols"]
        ]
    except (OSError, BadZipFile, csv.Error, KeyError, TypeError, ValueError) as exc:
        parser.error(f"P4.3 evidence rejected: {exc}")
    report = {
        "protocol": PROTOCOL,
        "start_inclusive_utc": window.start,
        "end_exclusive_utc": window.end,
        "horizons_hours": HORIZONS,
        "proxy_costs": COSTS.model_dump(mode="json"),
        "definitions": {
            "selection": "P4.1 frozen 168h stamps per symbol and cohort, never reselected",
            "zero": "Gross returns with zero fees, slippage and funding",
            "proxy": "P4.1 fees, slippage and both-side funding debit prorated by closed hours",
            "gross_mae_mfe": "Fixed uses full bar extremes; stopped uses prior bars plus stop-bar open/fill only (provable bounds)",
            "stop_timing": "1-indexed closed holding hours; exact intrabar fill time unknown",
            "post_stop": "Bars after the stop bar through original 168h only; null if not stopped or no later bars",
            "entry_touched": "Any later bar has low <= entry <= high",
            "recovered_beyond_entry": "Any later bar has high > entry for long or low < entry for short",
            "gap_over_entry": (
                "Any later bar opens > entry after its immediately preceding close <= entry for long; "
                "opens < entry after preceding close >= entry for short. Stop-bar close can seed the "
                "first later bar; stop-bar intrabar prices never count. A gap bar can also touch entry."
            ),
            "recovered_entry": "Legacy at-or-beyond flag: entry_touched or recovered_beyond_entry",
            "positive_at_168h": "Original 168h close strictly favorable to entry, before costs",
            "post_stop_counts": (
                "Evaluable: stopped paths with later bars; missing: stopped paths without later bars. "
                "Each flag count is the number of evaluable paths with that flag true; counts can overlap. "
                "post_stop_recovered_count counts the legacy recovered_entry flag."
            ),
            "r_before_stop": "Opening stop has priority; opening target is known; both levels intrabar are ambiguous unless already reached; no-stop uses through 168h",
            "entry_vs_ema20": "direction sign * (entry - 4h EMA20) / EMA20; Watch first-close seed and alpha 2/21 on decision prefix",
            "stop_over_atr14": "abs(entry - stop) / 4h Wilder ATR14; first 14 true ranges with previous closes seeded by SMA, same decision prefix",
        },
        "symbols": [asdict(result) for result in results],
    }
    print(json.dumps(report, default=_json_value, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
