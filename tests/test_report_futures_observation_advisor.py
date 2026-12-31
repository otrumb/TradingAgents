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
    close, mark_price, evaluated, high, fresh_gap, lower, close_gap = (
        ("1,549.56", "1,594.02", "1,589.99", "1,591.25", "2.77", "1,530.02", "19.54")
        if language == "en"
        else ("1.549,56", "1.594,02", "1.589,99", "1.591,25", "2,77", "1.530,02", "19,54")
    )
    assert (close in summary) and ("premiumIndex" in summary) == (mark_case == "fresh")
    if mark_case == "fresh":
        assert mark_price in summary and mark.observed_at.isoformat() in summary
        opposite = "on opposite sides" if language == "en" else "ở hai phía"
        (comparison,) = [line for line in lines if opposite in line]
        assert evaluated in comparison and high in comparison
        assert f"> {high}" in long and f"≤ {high}" in long and f"+{fresh_gap} USDT" in long
        assert not any(char.isdecimal() for char in short)
    else:
        assert mark_price not in summary
        assert f"> {lower}" in long and f"≤ {lower}" in long and f"+{close_gap} USDT" in long
        assert f"< {high}" in short and f"≥ {high}" in short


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
        assert f"> {gate:,.2f}" in long and f"< {gate:,.2f}" in short
        assert "retest" not in long + short
    else:
        reclaim, rejection = (short, long) if mirror else (long, short)
        confirm, invalidate = ("<", "≥") if mirror else (">", "≤")
        assert f"{confirm} {gate:,.2f}" in reclaim and f"{invalidate} {gate:,.2f}" in reclaim
        assert "retest" in reclaim and "frozen" not in reclaim
        old = price("1573.31")
        assert f"{('>' if mirror else '<')} {old:,.2f}" in rejection
        assert f"{('≤' if mirror else '≥')} {old:,.2f}" in rejection and "frozen prior" in rejection
        assert "retest" not in rejection


@pytest.mark.parametrize(
    ("language", "raw_mark", "display"),
    [
        ("vi", "50918.24450388", ("50.918,24", "50.469,10", "trên (+449,14 USDT)")),
        ("en", "50918.24450388", ("50,918.24", "50,469.10", "above (+449.14 USDT)")),
        ("vi", "50469.10000001", ("50.469,10", "50.469,10", "trên (+0,00000001 USDT)")),
        ("en", "50469.09999999", ("50,469.10", "50,469.10", "below (−0.00000001 USDT)")),
        ("vi", "50469.10000000", ("50.469,10", "50.469,10", "bằng (0,00 USDT)")),
    ],
)
def test_advisor_localizes_btc_prices_without_rounding_away_gap_direction(
    language: ReportLanguage, raw_mark: str, display: tuple[str, str, str]
) -> None:
    source = _snapshot("BTC")
    daily, four, hour = source.series
    bars = tuple(bar.model_copy(update={"high": Decimal("50469.10")}) for bar in hour.candles)
    source = source.model_copy(
        update={"series": (daily, four, hour.model_copy(update={"candles": bars}))}
    )
    mark = _context(source).snapshots[0].metrics[0].model_copy(update={"value": Decimal(raw_mark)})
    assert mark.observed_at is not None

    report = render_observation_group(
        source,
        ObservationEvidence(evaluate_watch(source), None, None, mark),
        language,
        advisor=True,
    )

    price, level, relation = display
    assert f"{price} (premiumIndex; {mark.observed_at.isoformat()})" in report
    assert any(f"{level} (" in line and relation in line for line in report.splitlines())


@pytest.mark.parametrize(
    ("language", "raw_mark", "expected"),
    [
        (
            "en",
            "1638.49879167",
            ("1,637.76", "1,655.60", "above (+0.74 USDT)", "below (−17.10 USDT)"),
        ),
        (
            "vi",
            "1638.49879167",
            ("1.637,76", "1.655,60", "trên (+0,74 USDT)", "dưới (−17,10 USDT)"),
        ),
        (
            "en",
            "1637.75999999",
            ("1,637.76", "1,655.60", "below (−0.00000001 USDT)", "below (−17.84 USDT)"),
        ),
        ("vi", "1656.60", ("1.637,76", "1.655,60", "trên (+18,84 USDT)", "trên (+1,00 USDT)")),
        ("en", None, ("1,637.76", "1,655.60")),
        ("vi", None, ("1.637,76", "1.655,60")),
    ],
)
def test_compact_advisor_renders_one_finalized_4h_range_with_eligible_mark_distances(
    language: ReportLanguage, raw_mark: str | None, expected: tuple[str, ...]
) -> None:
    source = _snapshot("ETH")
    daily, four, hour = source.series
    candle = four.candles[-1].model_copy(
        update={
            "low": Decimal("1637.76"),
            "high": Decimal("1655.60"),
            "open": Decimal("1640"),
            "close": Decimal("1640"),
        }
    )
    source = source.model_copy(
        update={
            "series": (
                daily,
                four.model_copy(update={"candles": (*four.candles[:-1], candle)}),
                hour,
            )
        }
    )
    context = _context(source)
    (row,) = context.snapshots
    (mark,) = row.metrics
    if raw_mark is not None:
        row = row.model_copy(
            update={"metrics": (mark.model_copy(update={"value": Decimal(raw_mark)}),)}
        )
    else:
        row = row.model_copy(update={"fetched_at": row.fetched_at + timedelta(minutes=3)})
    state = _state(source, context.model_copy(update={"snapshots": (row,)}))
    state["spot_advisor_data"] = SpotAdvisor(
        rationale="Liquidity remains shallow."
    ).model_dump_json()

    summary = structured_parts(state, language)[0][2][0][2]

    table_rows = [line for line in summary.splitlines() if line.startswith("| ")]
    _, _, data = table_rows
    assert tuple(cell.strip() for cell in data.strip("|").split("|")) == expected


@pytest.mark.parametrize("at_cutoff", [False, True])
def test_compact_advisor_omits_4h_range_if_watch_unhealthy_or_candle_at_cutoff(
    at_cutoff: bool,
) -> None:
    source = _snapshot("ETH")
    daily, four, hour = source.series
    if at_cutoff:
        candle = four.candles[-1].model_copy(update={"close_time": source.cutoff})
        four = four.model_copy(update={"candles": (*four.candles[:-1], candle)})
    else:
        four = four.model_copy(update={"candles": four.candles[-1:]})
    source = source.model_copy(update={"series": (daily, four, hour)})

    report = render_observation_group(
        source, ObservationEvidence(evaluate_watch(source), None, None, None), "en", advisor=True
    )

    assert "Finalized 1h close" in report
    assert not any(line.startswith("| ") for line in report.splitlines())
