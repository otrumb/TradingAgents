from dataclasses import FrozenInstanceError, replace
from decimal import Decimal

import pytest

from tests.double_turn_fixtures import FLAT, TOP, Row, inputs, reflect
from tradingagents.dataflows.crypto_double_turn import DoubleTurnInput, detect_double_turns
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_watch_models import Interval


@pytest.mark.parametrize("bottom", [False, True])
def test_hand_authored_geometry_and_delayed_pivot(bottom: bool) -> None:
    source = inputs(reflect(TOP) if bottom else TOP)
    for end in range(13):
        assert detect_double_turns(replace(source, candles=source.candles[:end])).events == ()
    events = detect_double_turns(source).events
    assert len(events) == 1
    event = events[0]
    assert event.status == "forming" and event.reason == "formed"
    assert event.geometry.kind == ("chart.double_bottom" if bottom else "chart.double_top")
    assert (event.geometry.first_index, event.geometry.second_index) == (2, 10)
    assert event.geometry.neckline_index == 5
    assert event.geometry.neckline == Decimal(110 if bottom else 90)
    assert event.signal_at == event.geometry.formed_at == source.candles[12].close_time
    assert event.confirmation_at is None


@pytest.mark.parametrize("interval,minimum,maximum", [("1d", 5, 60), ("4h", 6, 90), ("1h", 8, 120)])
@pytest.mark.parametrize("boundary", ["below", "minimum", "maximum", "above"])
@pytest.mark.parametrize("bottom", [False, True])
def test_separation_boundaries(
    interval: Interval, minimum: int, maximum: int, boundary: str, bottom: bool
) -> None:
    gaps = {"below": minimum - 1, "minimum": minimum, "maximum": maximum, "above": maximum + 1}
    gap = gaps[boundary]
    rows = TOP[:3] + (FLAT,) * (gap - 1) + TOP[10:]
    events = detect_double_turns(inputs(reflect(rows) if bottom else rows, interval)).events
    assert len(events) == (1 if minimum <= gap <= maximum else 0)


@pytest.mark.parametrize(
    "price,accepted", [("98", True), ("102", True), ("97.999", False), ("102.001", False)]
)
@pytest.mark.parametrize("bottom", [False, True])
def test_exact_level_tolerance(price: str, accepted: bool, bottom: bool) -> None:
    rows = list(TOP)
    rows[8] = FLAT
    rows[9] = FLAT
    rows[10] = ("97", price, "96", "97")
    rows[11] = FLAT
    events = detect_double_turns(inputs(reflect(tuple(rows)) if bottom else tuple(rows))).events
    assert bool(events) is accepted


@pytest.mark.parametrize("bottom", [False, True])
@pytest.mark.parametrize("neck,accepted", [("97", True), ("97.001", False), ("96.999", True)])
def test_exact_prominence(neck: str, accepted: bool, bottom: bool) -> None:
    rows: tuple[Row, ...] = tuple(("99", "99", neck, "99") for _ in range(13))
    rows = (
        rows[:2]
        + (("99", "100", "99", "99"),)
        + rows[3:10]
        + (("99", "100", "99", "99"),)
        + rows[11:]
    )
    if bottom:
        rows = reflect(rows)
    events = detect_double_turns(inputs(rows)).events
    assert bool(events) is accepted
    if accepted:
        assert events[0].geometry.neckline_index == 3


@pytest.mark.parametrize("index", [1, 3, 8, 9, 11, 12])
def test_plateau_rejects_nonunique_extremum(index: int) -> None:
    rows = list(TOP)
    rows[index] = ("98", "100", "94", "98")
    assert detect_double_turns(inputs(tuple(rows))).events == ()


def test_most_recent_qualifying_first_pivot() -> None:
    rows = TOP + (FLAT,) * 5 + TOP[10:]
    events = detect_double_turns(inputs(rows)).events
    latest = events[-1].geometry
    assert (latest.first_index, latest.second_index) == (10, 18)


def test_immutable_input_and_result() -> None:
    source = inputs(TOP)
    result = detect_double_turns(source)
    with pytest.raises(FrozenInstanceError):
        source.interval = "1h"
    with pytest.raises(FrozenInstanceError):
        result.events[0].geometry.neckline = Decimal(1)


def test_input_rejects_gap_order_duplicates_and_interval_mismatch() -> None:
    source = inputs(TOP)
    for bars in (source.candles[::2], source.candles[::-1], source.candles[:1] * 2):
        with pytest.raises(ContextContractError):
            DoubleTurnInput("1d", bars, source.as_of)
    with pytest.raises(ContextContractError):
        replace(source, interval="1h")
    with pytest.raises(ContextContractError):
        replace(source, as_of=source.as_of.replace(tzinfo=None))
