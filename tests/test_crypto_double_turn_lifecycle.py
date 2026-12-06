from dataclasses import replace
from datetime import timedelta
from decimal import Decimal

import pytest

from tests.double_turn_fixtures import FLAT, TOP, inputs, reflect
from tradingagents.dataflows.crypto_double_turn import detect_double_turns
from tradingagents.dataflows.crypto_spot_models import CompletedDailyCandle
from tradingagents.dataflows.crypto_watch_models import Interval


@pytest.mark.parametrize("bottom", [False, True])
def test_strict_crossing_after_formation_and_terminal_stability(bottom: bool) -> None:
    rows = TOP + (("95", "96", "90", "90"), ("90", "95", "88", "89"))
    source = inputs(reflect(rows) if bottom else rows)
    events = detect_double_turns(source).events
    assert [e.status for e in events] == ["forming", "confirmed"]
    assert events[-1].signal_at == events[-1].confirmation_at == source.candles[14].close_time
    assert events[-1].geometry.formed_at == source.candles[12].close_time
    future = inputs((reflect(rows) if bottom else rows) + (("110", "150", "50", "110"),) * 50)
    terminal = tuple(
        e for e in detect_double_turns(future).events if e.geometry == events[-1].geometry
    )
    assert terminal == events


@pytest.mark.parametrize("bottom", [False, True])
def test_preformed_crossing_requires_new_crossing(bottom: bool) -> None:
    rows = TOP[:11] + (("95", "98", "88", "89"), ("89", "96", "87", "90"), ("88", "95", "86", "87"))
    source = inputs(reflect(rows) if bottom else rows)
    assert [e.status for e in detect_double_turns(source).events] == ["forming", "confirmed"]
    rows += (("89", "95", "88", "90"), ("90", "95", "88", "89"))
    events = detect_double_turns(inputs(reflect(rows) if bottom else rows)).events
    assert [e.status for e in events] == ["forming", "confirmed"]


@pytest.mark.parametrize("bottom", [False, True])
@pytest.mark.parametrize("close,eligible", [("89", False), ("90", True)])
def test_formed_at_close_must_remain_on_eligible_side_of_neckline(
    bottom: bool, close: str, eligible: bool
) -> None:
    rows = list(TOP)
    rows[12] = ("95", "96", "88", close)
    if bottom:
        rows = list(reflect(tuple(rows)))
    events = detect_double_turns(inputs(tuple(rows))).events
    assert [event.status for event in events] == (["forming"] if eligible else [])
    if eligible:
        assert events[0].geometry.neckline == Decimal(110 if bottom else 90)
        assert events[0].signal_at == events[0].geometry.formed_at


@pytest.mark.parametrize("bottom", [False, True])
@pytest.mark.parametrize("price,terminal", [("102", False), ("102.001", True)])
def test_close_only_invalidation_boundary(bottom: bool, price: str, terminal: bool) -> None:
    rows = TOP + (("100", "110", "94", price),)
    events = detect_double_turns(inputs(reflect(rows) if bottom else rows)).events
    assert [e.status for e in events] == (["forming", "invalidated"] if terminal else ["forming"])
    if terminal:
        assert events[-1].reason == "extrema_breach"


@pytest.mark.parametrize("interval,window", [("1d", 20), ("4h", 30), ("1h", 40)])
@pytest.mark.parametrize("crossing", [False, True])
def test_timeout_boundary_confirmation_precedes_expiry(
    interval: Interval, window: int, crossing: bool
) -> None:
    rows = TOP + (FLAT,) * (window - 1)
    assert [e.status for e in detect_double_turns(inputs(rows, interval)).events] == ["forming"]
    final = ("95", "96", "88", "89") if crossing else FLAT
    source = inputs(rows + (final,), interval)
    events = detect_double_turns(source).events
    assert [e.status for e in events] == ["forming", "confirmed" if crossing else "expired"]
    assert events[-1].signal_at == source.candles[-1].close_time


def test_invalidation_precedes_timeout() -> None:
    rows = TOP + (FLAT,) * 19 + (("100", "105", "94", "103"),)
    events = detect_double_turns(inputs(rows)).events
    assert [(e.status, e.reason) for e in events] == [
        ("forming", "formed"),
        ("invalidated", "extrema_breach"),
    ]


def test_supersession_and_most_recent_candidate() -> None:
    source = inputs(TOP + (FLAT,) * 5 + TOP[10:])
    events = detect_double_turns(source).events
    assert [(e.status, e.reason) for e in events] == [
        ("forming", "formed"),
        ("invalidated", "superseded"),
        ("forming", "formed"),
    ]
    assert events[1].geometry == events[0].geometry
    assert events[1].signal_at == events[2].signal_at == source.candles[20].close_time
    assert events[2].geometry.first_index == 10


def test_confirmation_precedes_replacement_at_same_close() -> None:
    rows = TOP + (FLAT,) * 5 + TOP[10:12] + (("95", "96", "88", "89"),)
    events = detect_double_turns(inputs(rows)).events
    assert [e.status for e in events] == ["forming", "confirmed"]


@pytest.mark.parametrize("interval", ["1d", "4h", "1h"])
@pytest.mark.parametrize("bottom", [False, True])
def test_every_prefix_and_future_suffix_invariance(interval: Interval, bottom: bool) -> None:
    rows = TOP + (FLAT,) * 5 + TOP[10:] + (("95", "96", "88", "89"),) * 46
    if bottom:
        rows = reflect(rows)
    source = inputs(rows, interval)
    full = detect_double_turns(source).events
    assert [e.status for e in full] == ["forming", "invalidated", "forming", "confirmed"]
    adversarial = inputs(rows + (("100", "1000", "1", "500"),) * 10, interval)
    for end in range(1, len(source.candles) + 1):
        cutoff = source.candles[end - 1].close_time
        expected = tuple(e for e in full if e.signal_at <= cutoff)
        prefix = replace(source, candles=source.candles[:end], as_of=cutoff)
        assert detect_double_turns(prefix).events == expected
        assert detect_double_turns(replace(adversarial, as_of=cutoff)).events == expected
    for event in full:
        assert event.signal_at in {c.close_time for c in source.candles}
        assert event.signal_at >= source.candles[event.geometry.second_index + 2].close_time


def test_reflection_symmetry_of_lifecycle_geometry() -> None:
    rows = TOP + (FLAT,) * 5 + TOP[10:] + (("95", "96", "88", "89"),)
    tops = detect_double_turns(inputs(rows)).events
    bottoms = detect_double_turns(inputs(reflect(rows))).events
    assert len(tops) == len(bottoms) == 4
    for top, bottom in zip(tops, bottoms, strict=True):
        assert (top.status, top.reason, top.signal_at, top.confirmation_at) == (
            bottom.status,
            bottom.reason,
            bottom.signal_at,
            bottom.confirmation_at,
        )
        assert (
            top.geometry.first_index,
            top.geometry.second_index,
            top.geometry.neckline_index,
        ) == (
            bottom.geometry.first_index,
            bottom.geometry.second_index,
            bottom.geometry.neckline_index,
        )
        assert top.geometry.neckline + bottom.geometry.neckline == 200


def test_cutoff_includes_exact_finalized_close_and_reuses_daily_contract() -> None:
    source = inputs(TOP)
    cutoff = source.as_of
    daily = tuple(
        CompletedDailyCandle(
            asset="BTC",
            symbol="BTCUSDT",
            retrieved_at=cutoff,
            server_time=None,
            analysis_date=cutoff.date() - timedelta(days=1),
            finality_lag_ms=0,
            cutoff=cutoff,
            open_time=c.open_time,
            close_time=c.close_time,
            open=c.open,
            high=c.high,
            low=c.low,
            close=c.close,
            volume=Decimal(1),
        )
        for c in source.candles
    )
    source = replace(source, candles=daily, as_of=daily[-1].close_time)
    assert len(detect_double_turns(source).events) == 1
    assert (
        detect_double_turns(replace(source, as_of=source.as_of - timedelta(microseconds=1))).events
        == ()
    )
