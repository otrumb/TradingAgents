"""Describe locked daily regimes on offline Watch hours and frozen P4.3 paths."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from datetime import datetime
from decimal import Context, Decimal, DecimalException, localcontext
from hashlib import sha256
from pathlib import Path
from typing import Final, TypedDict
from zipfile import BadZipFile

from .crypto_derivatives_models import Symbol
from .crypto_p43a_funding import _price
from .crypto_p43a_funding_input import Exit
from .crypto_p52a_paths import FEE_SLIPPAGE, FrozenRow
from .crypto_p52a_report import FrozenSelection, _net_stats
from .crypto_p54_regime import Regime, classify_hour
from .crypto_watch_archive import load_watch_archive
from .crypto_watch_backtest import _watch_prefixes
from .crypto_watch_benchmark import ASSETS, Window, _json_value
from .crypto_watch_benchmark_scoring import COSTS
from .crypto_watch_evaluator import evaluate_watch
from .crypto_watch_funding import FundingHistory, FundingReplayError, load_funding_history
from .crypto_watch_models import WatchSnapshot
from .crypto_watch_p43 import CohortName, FrozenReport, FrozenSymbol, _cohort
from .crypto_watch_p43_paths import MULTIPLES, PathMarks, Reach, mark_path
from .crypto_watch_p52a import _read_frozen

_ASSETS: Final = {f"{asset}USDT": asset for asset in ASSETS}
_REACH: Final[tuple[Reach, ...]] = ("reached", "ambiguous", "not_reached")


@dataclass(frozen=True, slots=True)
class _Labeled:
    regime: Regime
    row: FrozenRow
    path: PathMarks


def _decision_hours(
    archive: WatchSnapshot, window: Window, selected: Mapping[datetime, FrozenRow]
) -> tuple[dict[str, Counter[str]], dict[datetime, _Labeled]]:
    coverage: defaultdict[str, Counter[str]] = defaultdict(Counter)
    labeled: dict[datetime, _Labeled] = {}
    daily_cache: dict[datetime, Regime] = {}
    for prefix in _watch_prefixes(archive, window.stamps()):
        assert prefix.cutoff is not None and prefix.observable_at is not None
        regime = classify_hour(prefix.series[0].candles, prefix.cutoff, daily_cache)
        decision = evaluate_watch(prefix)
        for group in regime.groups():
            coverage[group][decision.action] += 1
        row = selected.get(prefix.observable_at)
        if row is None:
            continue
        plan = decision.hypothetical
        if plan is None or plan.direction != row.direction:
            raise FundingReplayError(f"P5.4 frozen Watch direction mismatch at {row.stamp}")
        path = mark_path(plan, archive.series[2], window.end)
        if (path.start, path.entry, path.stop_level, path.stop_hour) != (
            row.start,
            row.entry,
            row.stop_level,
            row.stop_hour,
        ) or any(
            Exit.model_validate(asdict(marks[168])) != frozen["168"]
            for marks, frozen in (
                (path.fixed, row.fixed),
                (path.stop_or_horizon, row.stop_or_horizon),
            )
        ):
            raise FundingReplayError(f"P5.4 frozen path parity mismatch at {row.stamp}")
        labeled[row.stamp] = _Labeled(regime, row, path)
    if labeled.keys() != selected.keys():
        raise FundingReplayError(f"P5.4 missing frozen decisions: {archive.symbol}")
    return dict(coverage), labeled


class _Matched(TypedDict):
    covered_count: int
    covered_stamps: tuple[datetime, ...]
    missing_count: int
    missing_stamps: tuple[datetime, ...]
    proxy_nominal: Mapping[str, int | Decimal | None | Mapping[str, Decimal | None]]
    proxy_double: Mapping[str, int | Decimal | None | Mapping[str, Decimal | None]]
    exact_nominal: Mapping[str, int | Decimal | None | Mapping[str, Decimal | None]]
    exact_double: Mapping[str, int | Decimal | None | Mapping[str, Decimal | None]]


class _Performance(TypedDict):
    selected_count: int
    selected_stamps: tuple[datetime, ...]
    stopped_count: int
    stop_rate: Decimal | None
    r_before_stop: dict[int, dict[Reach, int]]
    proxy_full: dict[str, Mapping[str, int | Decimal | None | Mapping[str, Decimal | None]]]
    exact_matched: _Matched


def _performance(
    rows: list[_Labeled], exact: Mapping[datetime, tuple[Decimal, Decimal]]
) -> _Performance:
    proxy = tuple(item.row.stop_or_horizon["168"].proxy_net for item in rows)
    stamps = tuple(item.row.stamp for item in rows)
    covered = tuple(stamp for stamp in stamps if stamp in exact)
    missing = tuple(stamp for stamp in stamps if stamp not in exact)
    matched_proxy = tuple(
        value for stamp, value in zip(stamps, proxy, strict=True) if stamp in exact
    )
    paired = tuple(exact[stamp] for stamp in covered)
    stopped = sum(item.path.stop_hour is not None for item in rows)
    return {
        "selected_count": len(rows),
        "selected_stamps": stamps,
        "stopped_count": stopped,
        "stop_rate": Decimal(stopped) / len(rows) if rows else None,
        "r_before_stop": {
            r: {
                state: sum(item.path.r_before_stop[r] == state for item in rows) for state in _REACH
            }
            for r in MULTIPLES
        },
        "proxy_full": {
            "nominal": asdict(_net_stats(proxy)),
            "double": asdict(_net_stats(tuple(value - FEE_SLIPPAGE for value in proxy))),
        },
        "exact_matched": {
            "covered_count": len(covered),
            "covered_stamps": covered,
            "missing_count": len(missing),
            "missing_stamps": missing,
            "proxy_nominal": asdict(_net_stats(matched_proxy)),
            "proxy_double": asdict(
                _net_stats(tuple(value - FEE_SLIPPAGE for value in matched_proxy))
            ),
            "exact_nominal": asdict(_net_stats(tuple(pair[0] for pair in paired))),
            "exact_double": asdict(_net_stats(tuple(pair[1] for pair in paired))),
        },
    }


@dataclass(frozen=True, slots=True)
class _Inputs:
    selection: FrozenSelection
    baseline: FrozenSymbol
    history: FundingHistory | None


class _Summary(TypedDict):
    coverage: dict[str, dict[str, int]]
    cohorts: dict[CohortName, dict[str, _Performance]]


def _summarize(archive: WatchSnapshot, window: Window, inputs: _Inputs) -> _Summary:
    selection, baseline, history = inputs.selection, inputs.baseline, inputs.history
    coverage, labeled = _decision_hours(archive, window, {row.stamp: row for row in selection.rows})
    cohorts: dict[CohortName, dict[str, _Performance]] = {}
    with localcontext(Context(prec=28)):
        exact = {}
        if history is not None:
            for stamp, item in labeled.items():
                prices = _price(item.row, item.row.stop_or_horizon["168"], history)
                if prices is not None:
                    exact[stamp] = (prices["exact_nominal"], prices["exact_double"])
        for name, cohort in selection.cohorts.items():
            expected = (
                baseline["baseline"] if name == "combined" else baseline["baseline_by_side"][name]
            )
            rows = tuple(labeled[stamp] for stamp in cohort.selected_stamps)
            _cohort(
                tuple(item.path for item in rows),
                expected["horizons"]["168"],
                f"{selection.symbol}/{name}",
            )
            groups: dict[str, list[_Labeled]] = {group: [] for group in coverage}
            groups.setdefault("all", [])
            for item in rows:
                for group in item.regime.groups():
                    groups[group].append(item)
            cohorts[name] = {
                group: _performance(members, exact) for group, members in groups.items()
            }
    return {
        "coverage": {
            group: {
                "hours": sum(counts.values()),
                **{
                    action: counts[action] for action in ("consider_long", "consider_short", "wait")
                },
            }
            for group, counts in coverage.items()
        },
        "cohorts": cohorts,
    }


def _read_funding_wire(path: Path, symbol: Symbol) -> tuple[FundingHistory | None, str | None]:
    """Guard the path-based loader against changes between hashing and parsing."""
    try:
        before = path.stat()
    except FileNotFoundError:
        return None, None
    raw = path.read_bytes()
    history = load_funding_history(path, symbol)
    unchanged_bytes = path.read_bytes() == raw
    after = path.stat()
    if (
        not unchanged_bytes
        or (after.st_dev, after.st_ino) != (before.st_dev, before.st_ino)
        or (after.st_mtime_ns, after.st_ctime_ns) != (before.st_mtime_ns, before.st_ctime_ns)
    ):
        raise FundingReplayError(f"Funding wire changed during read: {path}")
    return history, sha256(raw).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("p43-json", "baseline-json", "archive-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--funding-root", type=Path)
    args = parser.parse_args()
    try:
        source, original = args.p43_json.read_bytes(), args.baseline_json.read_bytes()
        frozen = _read_frozen(source)
        baseline: FrozenReport = json.loads(original)
        window = Window(frozen.start_inclusive_utc, frozen.end_exclusive_utc)
        symbols = {item["symbol"]: item for item in baseline["symbols"]}
        if (
            baseline["protocol"] != "P4.1/P4.2-v1"
            or baseline["costs"] != COSTS.model_dump(mode="json")
            or datetime.fromisoformat(baseline["start_inclusive_utc"]) != window.start
            or datetime.fromisoformat(baseline["end_exclusive_utc"]) != window.end
            or len(symbols) != len(baseline["symbols"])
            or symbols.keys() != {item.symbol for item in frozen.symbols}
        ):
            raise FundingReplayError(
                "P5.4 original P4 protocol, costs, window or symbol scope mismatch"
            )
        results = {}
        for selection in frozen.symbols:
            symbol = selection.symbol
            archive = load_watch_archive(args.archive_root, _ASSETS[symbol], window.end)
            history = path = digest = None
            if args.funding_root is not None:
                path = args.funding_root / f"p43a-{symbol}-funding-wire.json"
                history, digest = _read_funding_wire(path, symbol)
            results[symbol] = {
                "funding_wire": {
                    "path": str(path) if path is not None else None,
                    "loaded_slots": len(history.by_slot) if history is not None else None,
                    "sha256": digest,
                },
                **_summarize(archive, window, _Inputs(selection, symbols[symbol], history)),
            }
    except (
        OSError,
        BadZipFile,
        csv.Error,
        KeyError,
        TypeError,
        ValueError,
        DecimalException,
        OverflowError,
    ) as exc:
        parser.error(f"P5.4 evidence rejected: {exc}")
    print(
        json.dumps(
            {
                "protocol": "P5.4-daily-regime-v1",
                "window_use": "historical diagnostic only; not an independent holdout",
                "start_inclusive_utc": window.start,
                "end_exclusive_utc": window.end,
                "sources": {
                    "p43_sha256": sha256(source).hexdigest(),
                    "p4_sha256": sha256(original).hexdigest(),
                    "archive_root": str(args.archive_root.resolve()),
                },
                "proxy_costs": frozen.proxy_costs,
                "definitions": {
                    "coverage": "All Watch UTC :00:09 evaluation hours; labels use only the same strictly finalized daily prefix (up to 100 candles). Stale (>48h), gapped or short daily history stays unavailable by axis.",
                    "trend": "Watch first-close-seeded EMA20/EMA50; minimum 50 daily bars. Range if abs(EMA20-EMA50) <= 1% of EMA50. Otherwise strict close above EMA20 in rising EMA order is uptrend, else pullback; strict below in falling EMA order is downtrend, else recovery.",
                    "volatility": "Wilder ATR14 seeded by the mean of the first 14 true ranges with previous closes, divided by each daily close. Rank current against the preceding 60 normalized values only (minimum 75 bars): any exact tie is normal; otherwise <=20 strictly below is low, >=40 high, else normal.",
                    "performance": "Frozen P4.3 168h stamps, independently per symbol and combined/long/short cohort; original P4 fixed and stop-or-expiry parity required. No reselection. Scores use stop-or-expiry, not target exits.",
                    "reach": "P4.3 pre-stop 1R/2R/3R path marks through 168h. Same-bar touch of stop and target is ambiguous unless resolved at open or target already reached.",
                    "funding": "Proxy uses every frozen stamp. Exact arms and matched proxy share only stamps with all held signed mark-priced slots; no fallback. Entry slot, next open after expiry and full stop bar excluded. Double fees/slippage only.",
                    "sensitivity": "Remove one largest net return per arm; null below two trades. Drawdown is chronological additive fixed-unit-notional exit-to-exit drawdown, not account equity.",
                },
                "symbols": results,
            },
            default=_json_value,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
