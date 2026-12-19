from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Final

import pytest

from tradingagents.dataflows.crypto_watch_models import WatchCandle, WatchSeries, WatchSnapshot
from tradingagents.dataflows.crypto_watch_range_replay import replay_range_reversal
from tradingagents.dataflows.crypto_watch_scenario_models import WatchCosts

BASE: Final = datetime(2026, 1, 1, tzinfo=UTC)
HOUR: Final = timedelta(hours=1)
MS: Final = timedelta(milliseconds=1)


def _bar(hour: int, ohlc: tuple[int, int, int, int] = (100, 110, 90, 100)) -> WatchCandle:
    opened = BASE + hour * HOUR
    op, high, low, close = map(Decimal, ohlc)
    return WatchCandle(
        interval="1h",
        open_time=opened,
        close_time=opened + HOUR - MS,
        open=op,
        high=high,
        low=low,
        close=close,
        volume=Decimal(1),
    )


def _archive(bars: tuple[WatchCandle, ...]) -> WatchSnapshot:
    cutoff = bars[-1].open_time + HOUR
    return WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        cutoff=cutoff,
        as_of=cutoff,
        observable_at=cutoff,
        server_time=None,
        series=(
            WatchSeries(interval="1d"),
            WatchSeries(interval="4h"),
            WatchSeries(interval="1h", candles=bars),
        ),
    )


@pytest.mark.parametrize("delay,signal_hour,entry_hour", [(0, -2, 0), (8999, -2, 1), (9000, -1, 1)])
def test_strict_signal_finality_and_entry_ceiling(
    delay: int, signal_hour: int, entry_hour: int
) -> None:
    bars = (
        *(_bar(i) for i in range(-22, -2)),
        _bar(-2, (100, 109, 90, 100)),
        _bar(-1, (100, 109, 89, 100)),
        *(_bar(i, (100, 109, 95, 101)) for i in range(169)),
    )
    stamp = BASE + delay * MS

    result = replay_range_reversal(_archive(bars), (stamp,))

    (row,) = result.long.selected
    assert (row.observable_at, row.signal_open, row.entry_open, row.maturity_at) == (
        stamp,
        BASE + signal_hour * HOUR,
        BASE + entry_hour * HOUR,
        BASE + (entry_hour + 168) * HOUR,
    )
    assert (row.closed_holding_bars, row.exit_price) == (168, Decimal(101))
    assert row.net_return == Decimal(".0059")


@pytest.mark.parametrize(
    "signal,missing,expected",
    [
        ((100, 111, 89, 100), None, (1, 0, 0)),
        ((100, 109, 89, 89), None, (0, 0, 1)),
        ((100, 109, 89, 100), -1, (0, 1, 0)),
        ((100, 109, 89, 100), -10, (0, 1, 0)),
    ],
)
def test_signal_requires_exact_contiguous_history_and_strict_reentry(
    signal: tuple[int, int, int, int], missing: int | None, expected: tuple[int, int, int]
) -> None:
    older_long_signal = (100, 109, 89, 100)
    bars = tuple(
        _bar(i, signal if i == -1 else older_long_signal if i == -2 else (100, 110, 90, 100))
        for i in range(-24, 2)
        if i != missing
    )

    result = replay_range_reversal(_archive(bars), (BASE + timedelta(seconds=9),))

    assert (
        result.long.ambiguous_count,
        result.insufficient_history_count,
        result.no_signal_count,
    ) == expected
    assert result.long.ambiguous_count == result.short.ambiguous_count
    assert result.long.candidate_count == result.short.candidate_count == 0


@pytest.mark.parametrize(
    "entry_open,missing,last,expected",
    [
        (90, None, 169, (1, 0, 0)),
        (110, None, 169, (1, 0, 0)),
        (100, 1, 169, (0, 1, 0)),
        (100, 5, 169, (0, 1, 0)),
        (100, None, 167, (0, 1, 0)),
        (100, None, 168, (0, 0, 1)),
    ],
)
def test_exact_entry_and_full_maturity_required_even_after_early_stop(
    entry_open: int, missing: int | None, last: int, expected: tuple[int, int, int]
) -> None:
    bars = (
        *(_bar(i) for i in range(-21, -1)),
        _bar(-1, (100, 109, 88, 100)),
        *(
            _bar(i, (entry_open, 110, 88, 100) if i == 1 else (100, 109, 95, 101))
            for i in range(last + 1)
            if i != missing
        ),
    )

    side = replay_range_reversal(_archive(bars), (BASE + timedelta(seconds=9),)).long

    assert side.candidate_count == 1
    assert (side.invalid_count, side.pending_count, side.completed_count) == expected
    assert side.completed_metrics.stop_count == expected[2]


def test_selection_uses_full_end_across_sides_and_costs_follow_actual_exit() -> None:
    overrides = {
        -1: (100, 109, 88, 100),
        2: (85, 109, 84, 100),
        29: (100, 112, 91, 100),
        167: (100, 112, 91, 100),
        336: (100, 109, 92, 95),
    }
    bars = tuple(_bar(i, overrides.get(i, (100, 110, 90, 100))) for i in range(-21, 337))
    early, overlap, adjacent = (BASE + i * HOUR + timedelta(seconds=9) for i in (0, 30, 168))
    costs = WatchCosts(
        round_trip_fee=Decimal(".002"),
        slippage_per_side=Decimal(".001"),
        funding_debit_per_8h=Decimal(".0002"),
    )

    result = replay_range_reversal(_archive(bars), (early, overlap, adjacent), costs)

    (long,) = result.long.selected
    (short,) = result.short.selected
    assert (long.observable_at, short.observable_at) == (early, adjacent)
    assert (result.long.completed_count, result.short.completed_count) == (1, 2)
    assert (long.exit_price, long.closed_holding_bars, long.net_return) == (
        Decimal(85),
        2,
        Decimal("-.15405"),
    )
    assert (short.exit_price, short.closed_holding_bars, short.net_return) == (
        Decimal(95),
        168,
        Decimal(".0418"),
    )
    metrics = result.short.selected_metrics
    assert (metrics.count, metrics.stop_rate, metrics.win_rate, metrics.mean_net_return) == (
        1,
        Decimal(0),
        Decimal(1),
        Decimal(".0418"),
    )
