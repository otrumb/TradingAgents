from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from tradingagents.dataflows.crypto_eth_c_verdict import evaluate_verdict
from tradingagents.dataflows.crypto_p55d_strategy import PairedStats, StrategyReport, _paired
from tradingagents.dataflows.crypto_watch_p55d import SymbolReport

STAMP = datetime(2020, 1, 1, 0, 0, 9, tzinfo=UTC)


def _panels(nominal: list[Decimal]) -> dict[str, PairedStats]:
    return {
        "nominal": _paired(nominal, 0),
        "double": _paired([value - Decimal("0.002") for value in nominal], 0),
    }


def _cell(nominal: list[Decimal], *, missing: int = 0) -> StrategyReport:
    covered = len(nominal)
    resolved = covered + missing
    selected = tuple(STAMP + timedelta(days=7 * index) for index in range(resolved + 1))
    return StrategyReport(
        candidate_count=resolved + 3,
        overlap_excluded_count=2,
        selected_count=resolved + 1,
        selected_stamps=selected,
        unresolved_counts={"incomplete_path": 1},
        proxy_full_stamps=selected[:resolved],
        funding_covered_stamps=selected[:covered],
        funding_missing_stamps=selected[covered:resolved],
        funding_covered_count=covered,
        funding_missing_count=missing,
        proxy_full=_panels([Decimal("0.02")] * resolved),
        proxy_matched=_panels([Decimal("0.02")] * covered),
        signed_matched=_panels(nominal),
    )


def _report(cell: StrategyReport) -> SymbolReport:
    return SymbolReport(
        symbol="ETHUSDT",
        decision_count=8760,
        wait_count=8000,
        directional_count=760,
        strategy_exclusions={},
        descriptive_by_wait_reason={},
        strategy_168h_by_cohort={"C_missing_trigger": cell},
        funding_history_available=True,
    )


@pytest.mark.parametrize(
    ("covered", "missing", "status", "reason"),
    [
        (19, 0, "INCONCLUSIVE", "fewer_than_20_funding_covered_resolved"),
        (20, 0, "ADVANCE_TO_RESEARCH", "all_locked_research_criteria_met"),
        (27, 4, "INCONCLUSIVE", "funding_coverage_below_90_percent"),
        (27, 3, "ADVANCE_TO_RESEARCH", "all_locked_research_criteria_met"),
    ],
)
def test_applies_inclusive_funding_floors_to_resolved_rows_only(
    covered: int, missing: int, status: str, reason: str
) -> None:
    cell = _cell([Decimal("0.01")] * covered, missing=missing)

    verdict = evaluate_verdict(_report(cell))

    assert (verdict.status, verdict.reasons) == (status, (reason,))
    assert verdict.live_authority is False
    assert (verdict.candidate_count, verdict.reserved_count, verdict.resolved_count) == (
        covered + missing + 3,
        covered + missing + 1,
        covered + missing,
    )
    assert verdict.unresolved_counts == {"incomplete_path": 1}
    assert (verdict.funding_covered_count, verdict.funding_missing_count) == (covered, missing)
    assert verdict.funding_covered_stamps == cell.funding_covered_stamps
    assert verdict.funding_missing_stamps == cell.funding_missing_stamps
    assert verdict.coverage_ratio == Decimal(covered) / (covered + missing)


@pytest.mark.parametrize(
    ("ordinary", "best", "reason"),
    [
        ("0", "0", "signed_nominal_expectancy_not_positive"),
        ("-0.001", "-0.001", "signed_nominal_expectancy_not_positive"),
        ("0.002", "0.002", "signed_double_expectancy_not_positive"),
        ("0.001", "0.001", "signed_double_expectancy_not_positive"),
        ("0", "0.06", "signed_nominal_leave_best_out_not_positive"),
        ("-0.001", "0.06", "signed_nominal_leave_best_out_not_positive"),
    ],
)
def test_zero_or_negative_signed_metric_fails_research_criteria(
    ordinary: str, best: str, reason: str
) -> None:
    report = _report(_cell([Decimal(ordinary)] * 19 + [Decimal(best)]))

    verdict = evaluate_verdict(report)

    assert verdict.status == "DOES_NOT_MEET_CRITERIA"
    assert reason in verdict.reasons


def test_double_leave_best_out_and_other_arms_do_not_gate_advancement() -> None:
    cell = _cell([Decimal("0.001")] * 19 + [Decimal("0.061")])
    report = _report(cell)
    report.strategy_168h_by_cohort["B_neutral_bias"] = replace(cell, signed_matched={})

    verdict = evaluate_verdict(report)

    assert verdict.status == "ADVANCE_TO_RESEARCH"
    assert verdict.signed_nominal is not None and verdict.signed_double is not None
    assert verdict.signed_nominal.expectancy_vs_abstain == Decimal("0.004")
    assert verdict.signed_double.expectancy_vs_abstain == Decimal("0.002")
    assert verdict.signed_nominal.leave_best_out_expectancy == Decimal("0.001")
    assert verdict.signed_double.leave_best_out_expectancy == Decimal("-0.001")


@pytest.mark.parametrize(
    "reason",
    [
        "inconsistent_reservations",
        "inconsistent_resolved_count",
        "inconsistent_funding_partition",
        "invalid_proxy_full_nominal_stats",
        "invalid_proxy_matched_double_stats",
        "invalid_signed_matched_double_stats",
        "invalid_signed_matched_nominal_stats",
        "inconsistent_stop_counts_across_panels",
    ],
)
def test_inconsistent_replay_cannot_advance(reason: str) -> None:
    cell = _cell([Decimal("0.01")] * 20, missing=1)
    match reason:
        case "inconsistent_reservations":
            stamp = cell.selected_stamps[1]
            cell = replace(cell, selected_stamps=(stamp, *cell.selected_stamps[1:]))
        case "inconsistent_resolved_count":
            cell = replace(cell, unresolved_counts={})
        case "inconsistent_funding_partition":
            cell = replace(cell, funding_missing_stamps=cell.funding_covered_stamps[:1])
        case "invalid_proxy_full_nominal_stats":
            cell.proxy_full["nominal"] = cell.proxy_matched["nominal"]
        case "invalid_proxy_matched_double_stats":
            cell.proxy_matched["double"] = cell.proxy_full["double"]
        case "invalid_signed_matched_double_stats":
            del cell.signed_matched["double"]
        case "invalid_signed_matched_nominal_stats":
            cell.signed_matched["nominal"] = replace(
                cell.signed_matched["nominal"], leave_best_out_expectancy=Decimal("NaN")
            )
        case "inconsistent_stop_counts_across_panels":
            for cost, stats in cell.proxy_matched.items():
                cell.proxy_matched[cost] = replace(
                    stats, stopped_count=1, stop_rate=Decimal("0.05")
                )

    verdict = evaluate_verdict(_report(cell))

    assert verdict.status == "INCONCLUSIVE"
    assert reason in verdict.reasons


def test_missing_signed_metric_is_not_a_failed_performance_criterion() -> None:
    cell = _cell([Decimal("0.01")] * 20)
    cell.signed_matched["nominal"] = replace(
        cell.signed_matched["nominal"], expectancy_vs_abstain=None
    )

    verdict = evaluate_verdict(_report(cell))

    assert (verdict.status, verdict.reasons) == (
        "INCONCLUSIVE",
        ("invalid_signed_matched_nominal_stats",),
    )


def test_missing_funding_history_cannot_fall_back_to_proxy() -> None:
    report = replace(_report(_cell([], missing=20)), funding_history_available=False)

    verdict = evaluate_verdict(report)

    assert verdict.status == "INCONCLUSIVE"
    assert "funding_history_unavailable" in verdict.reasons
    assert verdict.coverage_ratio == 0


@pytest.mark.parametrize("symbol", ["ETHUSDT", "BTCUSDT"])
def test_only_ethusdt_c_is_eligible(symbol: str) -> None:
    cell = _cell([Decimal("0.01")] * 20)
    report = replace(_report(cell), symbol=symbol)
    if symbol == "ETHUSDT":
        report.strategy_168h_by_cohort["B_neutral_bias"] = report.strategy_168h_by_cohort.pop(
            "C_missing_trigger"
        )

    verdict = evaluate_verdict(report)

    assert verdict.status == "INCONCLUSIVE"
    assert verdict.resolved_count is None
