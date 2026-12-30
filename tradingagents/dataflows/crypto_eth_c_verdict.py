"""Apply the locked ETHUSDT C research rule to an already verified replay report."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Context, Decimal, localcontext
from typing import TYPE_CHECKING, Final, Literal

from .crypto_p55d_paths import HOLD

if TYPE_CHECKING:
    from .crypto_p55d_strategy import PairedStats, StrategyReport, Unresolved
    from .crypto_watch_p55d import SymbolReport

VerdictStatus = Literal["INCONCLUSIVE", "DOES_NOT_MEET_CRITERIA", "ADVANCE_TO_RESEARCH"]
SYMBOL: Final = "ETHUSDT"
COHORT: Final = "C_missing_trigger"
MIN_COVERED: Final = 20


@dataclass(frozen=True, slots=True)
class HoldoutVerdict:
    """Confirmatory result for offline research only, with replay evidence for audit."""

    status: VerdictStatus
    reasons: tuple[str, ...]
    live_authority: Literal[False] = field(default=False, init=False)
    candidate_count: int | None = None
    overlap_excluded_count: int | None = None
    reserved_count: int | None = None
    resolved_count: int | None = None
    unresolved_counts: dict[Unresolved, int] | None = None
    funding_covered_count: int | None = None
    funding_missing_count: int | None = None
    funding_covered_stamps: tuple[datetime, ...] = ()
    funding_missing_stamps: tuple[datetime, ...] = ()
    coverage_ratio: Decimal | None = None
    signed_nominal: PairedStats | None = None
    signed_double: PairedStats | None = None


def _valid_counts(*counts: int) -> bool:
    return all(type(count) is int and count >= 0 for count in counts)


def _cohort_issues(cell: StrategyReport) -> list[str]:
    issues = []
    selected = set(cell.selected_stamps)
    resolved = set(cell.proxy_full_stamps)
    covered = set(cell.funding_covered_stamps)
    missing = set(cell.funding_missing_stamps)
    if (
        not _valid_counts(cell.candidate_count, cell.overlap_excluded_count, cell.selected_count)
        or cell.candidate_count != cell.selected_count + cell.overlap_excluded_count
        or cell.selected_count != len(cell.selected_stamps)
        or any(stamp.utcoffset() is None for stamp in cell.selected_stamps)
        or any(
            right - left < timedelta(hours=HOLD)
            for left, right in zip(cell.selected_stamps, cell.selected_stamps[1:], strict=False)
        )
    ):
        issues.append("inconsistent_reservations")
    if (
        not _valid_counts(*cell.unresolved_counts.values())
        or not resolved <= selected
        or len(resolved) != len(cell.proxy_full_stamps)
        or len(resolved) + sum(cell.unresolved_counts.values()) != cell.selected_count
    ):
        issues.append("inconsistent_resolved_count")
    if (
        not _valid_counts(cell.funding_covered_count, cell.funding_missing_count)
        or cell.funding_covered_count != len(cell.funding_covered_stamps)
        or cell.funding_missing_count != len(cell.funding_missing_stamps)
        or len(covered) != cell.funding_covered_count
        or len(missing) != cell.funding_missing_count
        or covered & missing
        or covered | missing != resolved
    ):
        issues.append("inconsistent_funding_partition")
    return issues


def _valid_stats(stats: PairedStats, expected: int) -> bool:
    wins, losses, ties = stats.wins_vs_abstain, stats.losses_vs_abstain, stats.ties_vs_abstain
    stops = stats.stopped_count
    if (
        not _valid_counts(stats.comparable_count, wins, losses, ties, stops)
        or stats.comparable_count != expected
        or wins + losses + ties != expected
        or stops > expected
    ):
        return False
    metrics = (
        (stats.abstain_return_per_case, expected > 0),
        (stats.expectancy_vs_abstain, expected > 0),
        (stats.median_vs_abstain, expected > 0),
        (stats.stop_rate, expected > 0),
        (stats.profit_factor, losses > 0),
        (stats.leave_best_out_expectancy, expected > 1),
    )
    if not all(
        isinstance(value, Decimal) and value.is_finite() if required else value is None
        for value, required in metrics
    ):
        return False
    return (
        stats.abstain_return_per_case == (Decimal(0) if expected else None)
        and stats.stop_rate == (Decimal(stops) / expected if expected else None)
        and (stats.profit_factor is None or stats.profit_factor >= 0)
    )


def _panel_issues(cell: StrategyReport) -> list[str]:
    issues = []
    stops: dict[str, int] = {}
    for name, panels, expected in (
        ("proxy_full", cell.proxy_full, len(cell.proxy_full_stamps)),
        ("proxy_matched", cell.proxy_matched, len(cell.funding_covered_stamps)),
        ("signed_matched", cell.signed_matched, len(cell.funding_covered_stamps)),
    ):
        nominal, double = panels.get("nominal"), panels.get("double")
        if nominal is None or not _valid_stats(nominal, expected):
            issues.append(f"invalid_{name}_nominal_stats")
        if double is None or not _valid_stats(double, expected):
            issues.append(f"invalid_{name}_double_stats")
        if nominal is not None and double is not None:
            if nominal.stopped_count != double.stopped_count:
                issues.append(f"inconsistent_{name}_stop_counts")
            stops[name] = nominal.stopped_count
    if len(stops) == 3 and (
        stops["signed_matched"] != stops["proxy_matched"]
        or not 0 <= stops["proxy_full"] - stops["proxy_matched"] <= len(cell.funding_missing_stamps)
    ):
        issues.append("inconsistent_stop_counts_across_panels")
    return issues


def _decision(
    cell: StrategyReport, *, coverage_available: bool
) -> tuple[VerdictStatus, tuple[str, ...]]:
    issues = _cohort_issues(cell) + _panel_issues(cell)
    resolved = len(cell.proxy_full_stamps)
    covered = len(cell.funding_covered_stamps)
    if not coverage_available:
        issues.append("funding_history_unavailable")
    if covered < MIN_COVERED:
        issues.append("fewer_than_20_funding_covered_resolved")
    if not resolved or 10 * covered < 9 * resolved:
        issues.append("funding_coverage_below_90_percent")
    if issues:
        return "INCONCLUSIVE", tuple(issues)

    nominal = cell.signed_matched["nominal"]
    double = cell.signed_matched["double"]
    failures = tuple(
        reason
        for value, reason in (
            (nominal.expectancy_vs_abstain, "signed_nominal_expectancy_not_positive"),
            (double.expectancy_vs_abstain, "signed_double_expectancy_not_positive"),
            (nominal.leave_best_out_expectancy, "signed_nominal_leave_best_out_not_positive"),
        )
        if value is not None and value <= 0
    )
    if failures:
        return "DOES_NOT_MEET_CRITERIA", failures
    return "ADVANCE_TO_RESEARCH", ("all_locked_research_criteria_met",)


def evaluate_verdict(report: SymbolReport) -> HoldoutVerdict:
    """Score ETHUSDT C only; caller verifies archive integrity and holdout window."""
    if report.symbol != SYMBOL:
        return HoldoutVerdict("INCONCLUSIVE", ("expected_ethusdt_report",))
    cell = report.strategy_168h_by_cohort.get(COHORT)
    if cell is None:
        return HoldoutVerdict("INCONCLUSIVE", ("missing_c_missing_trigger_cohort",))

    resolved = len(cell.proxy_full_stamps)
    with localcontext(Context(prec=28)):
        status, reasons = _decision(cell, coverage_available=report.funding_history_available)
        coverage = Decimal(len(cell.funding_covered_stamps)) / resolved if resolved else None
    return HoldoutVerdict(
        status=status,
        reasons=reasons,
        candidate_count=cell.candidate_count,
        overlap_excluded_count=cell.overlap_excluded_count,
        reserved_count=cell.selected_count,
        resolved_count=resolved,
        unresolved_counts=dict(cell.unresolved_counts),
        funding_covered_count=cell.funding_covered_count,
        funding_missing_count=cell.funding_missing_count,
        funding_covered_stamps=cell.funding_covered_stamps,
        funding_missing_stamps=cell.funding_missing_stamps,
        coverage_ratio=coverage,
        signed_nominal=cell.signed_matched.get("nominal"),
        signed_double=cell.signed_matched.get("double"),
    )
