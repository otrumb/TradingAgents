from datetime import timedelta
from decimal import Decimal
from typing import Literal

import pytest

from tests.test_report_futures_mark import _context, _snapshot, _state
from tradingagents.agents.schemas import SpotAdvisor
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.report_composition import structured_parts
from tradingagents.report_futures_observation import ObservationEvidence, render_observation_group
from tradingagents.report_language import ReportLanguage
from tradingagents.report_prior_levels import OldBoundaryEvidence, PriorLevelObservation


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("mark_case", ["fresh", "absent", "stale"])
def test_advisor_uses_only_eligible_mark_to_select_reaction_levels_without_changing_wait(
    language: ReportLanguage, mark_case: Literal["fresh", "absent", "stale"]
) -> None:
    source = _snapshot("ETH")
    daily, four, hour = source.series
    latest = hour.candles[-1].model_copy(update={"high": Decimal("1591.25")})
    hour = hour.model_copy(update={"candles": (*hour.candles[:-1], latest)})
    source = source.model_copy(update={"series": (daily, four, hour)})
    context = _context(source)
    row = context.snapshots[0]
    mark = row.metrics[0].model_copy(update={"value": Decimal("1594.02")})
    assert mark.observed_at is not None
    fetched_at = row.fetched_at + (timedelta(minutes=3) if mark_case == "stale" else timedelta())
    context = context.model_copy(
        update={
            "snapshots": (row.model_copy(update={"metrics": (mark,), "fetched_at": fetched_at}),)
        }
    )
    state = _state(source, None if mark_case == "absent" else context)
    state["spot_advisor_data"] = SpotAdvisor(
        rationale="Liquidity remains shallow."
    ).model_dump_json()

    summary = structured_parts(state, language)[0][2][0][2]

    assert "WAIT" in summary
    lines = summary.splitlines()
    scenarios = [line for line in lines if line.startswith(("  - Long:", "  - Short:"))]
    long, short = scenarios
    assert long.startswith("  - Long:") and short.startswith("  - Short:")
    assert ("1549.56" in summary) and ("premiumIndex" in summary) == (mark_case == "fresh")
    if mark_case == "fresh":
        assert "1594.02" in summary and mark.observed_at.isoformat() in summary
        opposite = "on opposite sides" if language == "en" else "ở hai phía"
        (comparison,) = [line for line in lines if opposite in line]
        assert "1589.99" in comparison and "1591.25" in comparison
        assert "> 1591.25" in long and "≤ 1591.25" in long and "2.77 USDT" in long
        assert not any(char.isdecimal() for char in short)
    else:
        assert "1594.02" not in summary
        assert "> 1530.02" in long and "≤ 1530.02" in long and "19.54 USDT" in long
        assert "< 1591.25" in short and "≥ 1591.25" in short


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("at_gate", [False, True])
def test_advisor_uses_crossed_rolling_gate_and_authenticated_opposite_level(
    mirror: bool, at_gate: bool
) -> None:
    source = _snapshot("ETH")
    daily, four, hour = source.series

    def price(value: str) -> Decimal:
        return Decimal(3100) - Decimal(value) if mirror else Decimal(value)

    bars = tuple(
        bar.model_copy(
            update={
                "open": price("1543.13"),
                "close": price("1543.13"),
                "low": price("1563.42" if mirror else "1523.09"),
                "high": price("1523.09" if mirror else "1563.42"),
            }
        )
        for bar in hour.candles
    )
    snapshot = source.model_copy(
        update={"series": (daily, four, hour.model_copy(update={"candles": bars}))}
    )
    lower, upper = sorted((price("1523.09"), price("1573.31")))
    prior = PriorLevelObservation(
        status="available",
        reason="available",
        observation_end=bars[-1].close_time,
        support=OldBoundaryEvidence(side="support", level=lower, status="not_touched"),
        resistance=OldBoundaryEvidence(side="resistance", level=upper, status="not_touched"),
    )
    mark = (
        _context(snapshot)
        .snapshots[0]
        .metrics[0]
        .model_copy(update={"value": price("1563.42" if at_gate else "1569.95")})
    )

    report = render_observation_group(
        snapshot,
        ObservationEvidence(evaluate_watch(snapshot), None, prior, mark),
        "en",
        advisor=True,
    )

    long, short = [
        line for line in report.splitlines() if line.startswith(("  - Long:", "  - Short:"))
    ]
    gate = price("1563.42")
    if at_gate:
        assert "equal to" in long and "equal to" in short
        assert f"> {gate}" in long and f"< {gate}" in short
        assert "retest" not in long + short
    else:
        reclaim, rejection = (short, long) if mirror else (long, short)
        confirm, invalidate = ("<", "≥") if mirror else (">", "≤")
        assert f"{confirm} {gate}" in reclaim and f"{invalidate} {gate}" in reclaim
        assert "retest" in reclaim and "frozen" not in reclaim
        old = price("1573.31")
        assert f"{('>' if mirror else '<')} {old}" in rejection
        assert f"{('≤' if mirror else '≥')} {old}" in rejection and "frozen prior" in rejection
        assert "retest" not in rejection
