import json
import os
import sys
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tests.crypto_watch_fixtures import CUTOFF, MS, wire_rows
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_watch_benchmark import Side, Window, _json_value, benchmark
from tradingagents.dataflows.crypto_watch_models import (
    EPOCH,
    INTERVALS,
    WatchCandle,
    WatchSeries,
    WatchSnapshot,
)
from tradingagents.dataflows.crypto_watch_p43 import FrozenSymbol, main, replay_symbol
from tradingagents.dataflows.crypto_watch_p43_paths import geometry, mark_path
from tradingagents.dataflows.crypto_watch_scenario_models import HypotheticalPlan

HOUR = timedelta(hours=1)
STAMP = CUTOFF + timedelta(seconds=9)
START = CUTOFF + HOUR
END = START + 168 * HOUR


def _plan(side: Side = "long") -> HypotheticalPlan:
    return HypotheticalPlan(
        direction=side,
        decision_as_of=CUTOFF,
        observable_at=STAMP,
        invalidation=Decimal(95 if side == "long" else 105),
        swing_start=CUTOFF - 16 * HOUR,
        swing_end=CUTOFF - 4 * HOUR - MS,
        confirmed_at=CUTOFF - MS,
    )


Prices = tuple[int, int, int, int]


def _future(overrides: dict[int, Prices]) -> tuple[WatchCandle, ...]:
    return tuple(
        WatchCandle(
            interval="1h",
            open_time=START + (hour - 1) * HOUR,
            close_time=START + hour * HOUR - MS,
            open=Decimal(opened),
            high=Decimal(high),
            low=Decimal(low),
            close=Decimal(close),
            volume=Decimal(1),
        )
        for hour in range(1, 169)
        for opened, high, low, close in (overrides.get(hour, (98, 99, 97, 98)),)
    )


@pytest.mark.parametrize(
    ("opening", "expected", "gross", "mfe"),
    [
        (94, {1: "reached", 2: "not_reached", 3: "not_reached"}, "-0.06", "0.05"),
        (95, {1: "reached", 2: "not_reached", 3: "not_reached"}, "-0.05", "0.05"),
        (98, {1: "reached", 2: "ambiguous", 3: "ambiguous"}, "-0.05", "0.05"),
        (110, {1: "reached", 2: "reached", 3: "ambiguous"}, "-0.05", "0.10"),
    ],
)
def test_stop_bar_opening_resolves_only_known_r_order(
    opening: int, expected: dict[int, str], gross: str, mfe: str
) -> None:
    bars = _future({1: (100, 105, 98, 100), 5: (opening, 117, 93, 110)})

    row = mark_path(_plan(), WatchSeries(interval="1h", candles=bars), END)

    assert row.r_before_stop == expected
    assert row.stop_hour == 5
    assert row.stop_or_horizon[4] == row.fixed[4]
    mark = row.stop_or_horizon[8]
    assert (mark.closed_holding_hours, mark.stopped, mark.exit_bar_close) == (
        5,
        True,
        bars[4].close_time,
    )
    assert mark.gross == Decimal(gross)
    assert mark.proxy_net == Decimal(gross) - Decimal("0.0020625")
    assert mark.gross_mae == Decimal(gross)
    assert mark.gross_mfe == Decimal(mfe)
    assert row.fixed[8].gross_mfe == Decimal("0.17")
    assert row.post_stop is not None
    assert not row.post_stop.recovered_entry and not row.post_stop.positive_at_168h


@pytest.mark.parametrize("stop_hour", [167, 168])
def test_short_recovery_and_positive_close_require_later_bar(stop_hour: int) -> None:
    bars = _future({1: (100, 101, 99, 100), stop_hour: (103, 106, 96, 96)})

    row = mark_path(_plan("short"), WatchSeries(interval="1h", candles=bars), END)

    assert row.stop_or_horizon[168].gross == Decimal("-0.05")
    assert row.fixed[168].gross > 0
    if stop_hour == 168:
        assert row.post_stop is None
    else:
        assert row.post_stop is not None
        assert (
            row.post_stop.bars_after_stop,
            row.post_stop.recovered_entry,
            row.post_stop.positive_at_168h,
        ) == (1, True, True)


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize(
    ("stop_close", "later", "expected"),
    [
        pytest.param(100, (), None, id="no-later-bars"),
        pytest.param(98, ((98, 100, 97, 99),), (True, False, False), id="touch-at-extreme"),
        pytest.param(98, ((100, 102, 100, 101),), (True, True, False), id="open-at-entry"),
        pytest.param(100, ((102, 104, 101, 103),), (False, True, True), id="first-gap"),
        pytest.param(103, ((102, 104, 101, 103),), (False, True, False), id="already-beyond"),
        pytest.param(
            98, ((102, 104, 101, 103), (102, 103, 100, 101)), (True, True, True), id="later-touch"
        ),
        pytest.param(
            103, ((98, 99, 97, 98), (102, 104, 101, 103)), (False, True, True), id="later-gap"
        ),
    ],
)
def test_post_stop_touch_excursion_and_adjacent_open_gap(
    side: Side,
    stop_close: int,
    later: tuple[Prices, ...],
    expected: tuple[bool, bool, bool] | None,
) -> None:
    stop_hour = 168 - len(later)
    prices = {1: (100, 101, 99, 100), stop_hour: (98, 105, 94, stop_close)}
    prices.update(enumerate(later, stop_hour + 1))
    if side == "short":
        prices = {
            hour: (200 - o, 200 - low, 200 - high, 200 - c)
            for hour, (o, high, low, c) in prices.items()
        }

    row = mark_path(_plan(side), WatchSeries(interval="1h", candles=_future(prices)), END)

    assert row.stop_hour == stop_hour
    recovery = row.post_stop
    if expected is None:
        assert recovery is None
    else:
        assert recovery is not None
        assert (
            recovery.entry_touched,
            recovery.recovered_beyond_entry,
            recovery.gap_over_entry,
        ) == expected
        assert recovery.recovered_entry == (expected[0] or expected[1])


@pytest.mark.parametrize("case", ["gap", "cutoff"])
def test_early_stop_does_not_make_incomplete_path_eligible(case: str) -> None:
    bars = _future({1: (100, 102, 94, 96)})
    series = WatchSeries(interval="1h", candles=bars[:50] + bars[51:] if case == "gap" else bars)

    with pytest.raises(ContextContractError, match="missing mature 168h path"):
        mark_path(_plan(), series, END if case == "gap" else END - MS)


def test_entry_geometry_uses_true_range_and_wilder_smoothing() -> None:
    row = mark_path(
        _plan(), WatchSeries(interval="1h", candles=_future({1: (100, 102, 96, 98)})), END
    )
    four = tuple(
        WatchCandle(
            interval="4h",
            open_time=CUTOFF - (20 - i) * 4 * HOUR,
            close_time=CUTOFF - (19 - i) * 4 * HOUR - MS,
            open=Decimal(close),
            high=Decimal(high),
            low=Decimal(low),
            close=Decimal(close),
            volume=Decimal(1),
        )
        for i in range(20)
        for high, low, close in ((110, 105, 107) if i == 19 else (98, 90, 95),)
    )

    result = geometry(row, four)

    expected_ema = Decimal(95) + Decimal(24) / 21
    assert result.ema20_4h == expected_ema
    assert result.entry_vs_ema20 == (100 - expected_ema) / expected_ema
    assert result.atr14_4h == Decimal("8.5")
    assert result.stop_over_atr14 == Decimal(5) / Decimal("8.5")
    short = geometry(replace(row, direction="short", stop_level=Decimal(105)), four)
    assert short.entry_vs_ema20 == -result.entry_vs_ema20


@pytest.fixture
def replay_fixture() -> tuple[WatchSnapshot, FrozenSymbol]:
    series = []
    for interval in INTERVALS:
        bars = tuple(
            WatchCandle(
                interval=interval,
                open_time=EPOCH + row[0] * MS,
                close_time=EPOCH + row[6] * MS,
                open=Decimal(row[1]),
                high=Decimal(row[2]),
                low=Decimal(row[3]),
                close=Decimal(row[4]),
                volume=Decimal(row[5]),
            )
            for row in wire_rows(interval)
        )
        if interval == "1h":
            bars += (bars[-1].model_copy(update={"open_time": CUTOFF, "close_time": START - MS}),)
            prices = dict.fromkeys(range(1, 169), (250, 251, 249, 250))
            prices.update({167: (250, 251, 1, 250), 168: (252, 253, 251, 252)})
            bars += _future(prices)
        series.append(WatchSeries(interval=interval, candles=bars))
    archive = WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        as_of=END,
        cutoff=END,
        observable_at=END,
        server_time=None,
        series=tuple(series),
    )
    frozen: FrozenSymbol = json.loads(
        json.dumps(benchmark(archive, Window(CUTOFF, END)), default=_json_value)
    )
    return archive, frozen


def test_replay_preserves_locked_cohorts_and_rejects_parity_drift(
    replay_fixture: tuple[WatchSnapshot, FrozenSymbol],
) -> None:
    archive, frozen = replay_fixture

    result = replay_symbol(archive, Window(CUTOFF, END), frozen)

    (row,) = result.rows
    assert (row["stamp"], row["start"], row["entry"], row["cohorts"]) == (
        STAMP,
        START,
        Decimal(250),
        ("combined", "long"),
    )
    assert not result.cohorts["short"].selected_stamps
    assert result.cohorts["long"].fixed[4].zero.expectancy == 0
    assert result.cohorts["combined"].stop_or_horizon[120].proxy.expectancy == Decimal("-0.0035")
    combined = result.cohorts["combined"]
    assert combined.post_stop_evaluable_count == 1
    assert combined.post_stop_entry_touched_count == 0
    assert combined.post_stop_recovered_beyond_entry_count == 1
    assert combined.post_stop_gap_over_entry_count == 1
    assert combined.post_stop_recovered_count == 1
    frozen["baseline"]["horizons"]["168"]["fixed"]["net"]["expectancy"] = "0.5"
    with pytest.raises(ContextContractError, match="parity mismatch: BTCUSDT/combined 168h fixed"):
        replay_symbol(archive, Window(CUTOFF, END), frozen)


def test_cli_rejects_missing_evidence_without_partial_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["p43", "--archive-root", str(tmp_path), "--baseline-json", str(tmp_path / "missing.json")],
    )

    with pytest.raises(SystemExit) as exc:
        main()

    assert exc.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert "evidence rejected" in output.err and "missing.json" in output.err


@pytest.mark.parametrize("filename", ["p4-baseline.json", "p4-apr-nov-2026.json"])
def test_cli_matches_local_frozen_p41_when_supplied(
    filename: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    directory = os.environ.get("WATCH_P4_ARCHIVE_ROOT")
    if directory is None:
        pytest.skip("set WATCH_P4_ARCHIVE_ROOT to the local P4 archive and frozen JSON directory")
    frozen_path = Path(directory) / filename
    monkeypatch.setattr(
        sys, "argv", ["p43", "--archive-root", directory, "--baseline-json", str(frozen_path)]
    )

    main()

    actual = json.loads(capsys.readouterr().out)
    frozen = json.loads(frozen_path.read_bytes())
    for symbol, reference in zip(actual["symbols"], frozen["symbols"], strict=True):
        assert symbol["symbol"] == reference["symbol"]
        for name, cohort in symbol["cohorts"].items():
            original = (
                reference["baseline"] if name == "combined" else reference["baseline_by_side"][name]
            )
            assert cohort["selected_stamps"] == original["horizons"]["168"]["selected_stamps"]
            assert (
                cohort["stop_or_horizon"]["168"]["proxy"]
                == original["horizons"]["168"]["stop_or_expiry"]["net"]
            )
