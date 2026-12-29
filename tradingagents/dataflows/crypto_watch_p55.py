"""Audit frozen P5.4 group returns, funding coverage and UTC-year stability offline."""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from decimal import Context, DecimalException, localcontext
from hashlib import sha256
from pathlib import Path
from typing import Literal, get_args

from pydantic import AwareDatetime, BaseModel

from .crypto_p43a_funding_input import Selection
from .crypto_p52a_report import _NetStats
from .crypto_p54_regime import Trend, Volatility
from .crypto_p55_metrics import _price_rows, _Sample, _sample
from .crypto_watch_benchmark import Window, _json_value
from .crypto_watch_funding import FundingHistory, FundingReplayError
from .crypto_watch_p43 import CohortName
from .crypto_watch_p52a import _read_frozen
from .crypto_watch_p54 import _read_funding_wire


class _Matched(BaseModel, frozen=True):
    covered_count: int
    covered_stamps: tuple[AwareDatetime, ...]
    missing_count: int
    missing_stamps: tuple[AwareDatetime, ...]
    proxy_nominal: _NetStats
    proxy_double: _NetStats
    exact_nominal: _NetStats
    exact_double: _NetStats


class _Cell(BaseModel, frozen=True):
    selected_count: int
    selected_stamps: tuple[AwareDatetime, ...]
    stopped_count: int
    proxy_full: dict[Literal["nominal", "double"], _NetStats]
    exact_matched: _Matched


class _Wire(BaseModel, frozen=True):
    loaded_slots: int | None
    sha256: str | None = None


class _Symbol(BaseModel, frozen=True):
    funding_wire: _Wire
    coverage: dict[str, dict[str, int]]
    cohorts: dict[CohortName, dict[str, _Cell]]


class _P54(BaseModel, frozen=True):
    protocol: Literal["P5.4-daily-regime-v1"]
    start_inclusive_utc: AwareDatetime
    end_exclusive_utc: AwareDatetime
    sources: dict[str, str]
    proxy_costs: dict[str, str]
    symbols: dict[str, _Symbol]


@dataclass(frozen=True, slots=True)
class _Group:
    window: _Sample
    by_utc_decision_year: dict[int, _Sample]


def _verify_parity(p54: _Cell, sample: _Sample, label: str) -> None:
    matched = p54.exact_matched
    if (
        (p54.selected_count, p54.selected_stamps, p54.stopped_count)
        != (sample.selected_count, sample.selected_stamps, sample.stopped_count)
        or (
            matched.covered_count,
            matched.covered_stamps,
            matched.missing_count,
            matched.missing_stamps,
        )
        != (
            sample.covered_count,
            sample.covered_stamps,
            sample.missing_count,
            sample.missing_stamps,
        )
        or any(
            stamp.utcoffset() != timedelta(0)
            for stamp in (*p54.selected_stamps, *matched.covered_stamps, *matched.missing_stamps)
        )
    ):
        raise FundingReplayError(f"P5.4 stamp/coverage parity mismatch: {label}")
    nominal, double = sample.costs["nominal"], sample.costs["double"]
    if p54.proxy_full != {name: cost.full_proxy.net for name, cost in sample.costs.items()} or (
        matched.proxy_nominal,
        matched.proxy_double,
        matched.exact_nominal,
        matched.exact_double,
    ) != (nominal.covered_proxy.net, double.covered_proxy.net, nominal.exact.net, double.exact.net):
        raise FundingReplayError(f"P5.4 nominal/double return parity mismatch: {label}")


def _verify_membership(p54: _Symbol, selection: Selection) -> None:
    if p54.cohorts.keys() != selection.cohorts.keys():
        raise FundingReplayError(f"P5.4 cohort scope mismatch: {selection.symbol}")
    trends, volatilities = get_args(Trend), get_args(Volatility)
    joints = {
        f"joint:{trend}/{vol}": (f"trend:{trend}", f"volatility:{vol}")
        for trend in trends
        for vol in volatilities
    }
    groups = p54.coverage.keys() | {"all"}
    axes = {axis for pair in joints.values() for axis in pair}
    if not groups <= {"all", *joints, *axes}:
        raise FundingReplayError(f"P5.4 group scope mismatch: {selection.symbol}")

    labels: dict[datetime, str] = {}
    for name, cells in p54.cohorts.items():
        stamps = selection.cohorts[name].selected_stamps
        label = f"{selection.symbol}/{name}"
        if cells.keys() != groups or cells["all"].selected_stamps != stamps:
            raise FundingReplayError(f"P5.4 frozen cohort/group mismatch: {label}")
        observed: dict[datetime, str] = {}
        for joint in cells.keys() & joints.keys():
            for stamp in cells[joint].selected_stamps:
                if stamp in observed or labels.setdefault(stamp, joint) != joint:
                    raise FundingReplayError(f"P5.4 joint group overlap or drift: {label}/{stamp}")
                observed[stamp] = joint
        if observed.keys() != set(stamps):
            raise FundingReplayError(f"P5.4 joint groups do not partition frozen cohort: {label}")

        expected: defaultdict[str, list[datetime]] = defaultdict(list)
        for stamp in stamps:
            joint = observed[stamp]
            for group in (joint, *joints[joint]):
                expected[group].append(stamp)
        if expected.keys() - cells.keys() or any(
            cell.selected_stamps != tuple(expected[group])
            for group, cell in cells.items()
            if group != "all"
        ):
            raise FundingReplayError(f"P5.4 group projection/order mismatch: {label}")


def _audit_symbol(
    p54: _Symbol, selection: Selection, window: Window, *, history: FundingHistory | None
) -> dict[CohortName, dict[str, _Group]]:
    _verify_membership(p54, selection)
    years = range(window.start.year, (window.end - timedelta(microseconds=1)).year + 1)
    rows = _price_rows(selection, history)
    result: dict[CohortName, dict[str, _Group]] = {}
    for name, cells in p54.cohorts.items():
        result[name] = {}
        for group, cell in cells.items():
            members = tuple(rows[stamp] for stamp in cell.selected_stamps)
            full = _sample(members)
            _verify_parity(cell, full, f"{selection.symbol}/{name}/{group}")
            result[name][group] = _Group(
                full,
                {
                    year: _sample(tuple(row for row in members if row.stamp.year == year))
                    for year in years
                },
            )
    return result


def _load_wire(
    path: Path, selection: Selection, expected: _Wire
) -> tuple[FundingHistory | None, str | None]:
    history, digest = _read_funding_wire(path, selection.symbol)
    if expected.sha256 is not None and expected.sha256 != digest:
        raise FundingReplayError(f"P5.4 funding wire SHA-256 mismatch: {path}")
    slots = len(history.by_slot) if history is not None else None
    if slots != expected.loaded_slots:
        raise FundingReplayError(f"P5.4 funding wire slot count mismatch: {path}")
    return history, digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("p54-json", "p43-json", "funding-root"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        p54_bytes, p43_bytes = args.p54_json.read_bytes(), args.p43_json.read_bytes()
        p43_digest = sha256(p43_bytes).hexdigest()
        p54 = _P54.model_validate_json(json.dumps(json.loads(p54_bytes)), strict=True)
        p43 = _read_frozen(p43_bytes)
        window = Window(p54.start_inclusive_utc, p54.end_exclusive_utc)
        if (
            p54.sources.get("p43_sha256") != p43_digest
            or (window.start, window.end) != (p43.start_inclusive_utc, p43.end_exclusive_utc)
            or p54.proxy_costs != p43.proxy_costs
            or p54.symbols.keys() != {selection.symbol for selection in p43.symbols}
        ):
            raise FundingReplayError("P5.4 P4.3 source, window, cost or symbol lineage mismatch")
        symbols = {}
        wires = {
            selection.symbol: _load_wire(
                args.funding_root / f"p43a-{selection.symbol}-funding-wire.json",
                selection,
                p54.symbols[selection.symbol].funding_wire,
            )
            for selection in p43.symbols
        }
        with localcontext(Context(prec=28)):
            for selection in p43.symbols:
                source = p54.symbols[selection.symbol]
                history, digest = wires[selection.symbol]
                provenance = "unpinned" if digest is not None else "absent"
                if source.funding_wire.sha256 is not None:
                    provenance = "verified"
                cohorts = _audit_symbol(source, selection, window, history=history)
                symbols[selection.symbol] = {
                    "funding_wire": {
                        "sha256": digest,
                        "loaded_slots": source.funding_wire.loaded_slots,
                        "provenance": provenance,
                    },
                    "cohorts": {
                        name: {group: asdict(value) for group, value in cells.items()}
                        for name, cells in cohorts.items()
                    },
                }
    except (OSError, ValueError, DecimalException, OverflowError) as exc:
        parser.error(f"P5.5 evidence rejected: {exc}")

    print(
        json.dumps(
            {
                "protocol": "P5.5-audit-v1",
                "start_inclusive_utc": window.start,
                "end_exclusive_utc": window.end,
                "sources": {"p54_sha256": sha256(p54_bytes).hexdigest(), "p43_sha256": p43_digest},
                "proxy_costs": p43.proxy_costs,
                "definitions": {
                    "P5.5A": "Frozen 168h stop-or-expiry. Missing exact has no proxy fallback. With a loaded wire, zero held slots are exact with zero funding; without a wire, exact is unavailable as in P5.4.",
                    "P5.5B": "Expectancy decomposition: selection = covered proxy minus full proxy; funding = exact minus covered proxy. Double fees and slippage only. Median, leave-outs and effects are null below two observations in a contributing arm.",
                    "P5.5C": "Historical stability, not walk-forward or out-of-sample. Partition by UTC frozen decision year, retaining original exits and window cutoff with no reselection.",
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
