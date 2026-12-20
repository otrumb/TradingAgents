from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Final, TypeAlias

import pytest

from tradingagents.dataflows.crypto_watch_models import WatchCandle, WatchSeries, WatchSnapshot
from tradingagents.dataflows.crypto_watch_range_replay import (
    replay_range_retest,
    replay_range_reversal,
)

BASE: Final = datetime(2026, 1, 1, tzinfo=UTC)
HOUR: Final = timedelta(hours=1)
MS: Final = timedelta(milliseconds=1)
OHLC: TypeAlias = tuple[int, int, int, int]
QUIET: Final[OHLC] = (100, 108, 94, 99)


def _stamp(hour: int, delay_ms: int = 9000) -> datetime:
    return BASE + (hour + 1) * HOUR + delay_ms * MS


def _archive(
    overrides: dict[int, OHLC], *, last: int = 172, mirror: bool = False, missing: int | None = None
) -> WatchSnapshot:
    bars = []
    for hour in range(-20, last + 1):
        if hour == missing:
            continue
        op, high, low, close = overrides.get(hour, (100, 110, 90, 100) if hour < 0 else QUIET)
        if mirror:
            op, high, low, close = 200 - op, 200 - low, 200 - high, 200 - close
        opened = BASE + hour * HOUR
        bars.append(
            WatchCandle(
                interval="1h",
                open_time=opened,
                close_time=opened + HOUR - MS,
                open=Decimal(op),
                high=Decimal(high),
                low=Decimal(low),
                close=Decimal(close),
                volume=Decimal(1),
            )
        )
    cutoff = BASE + (last + 1) * HOUR
    return WatchSnapshot(
        asset="ETH" if mirror else "BTC",
        symbol="ETHUSDT" if mirror else "BTCUSDT",
        cutoff=cutoff,
        as_of=cutoff,
        observable_at=cutoff,
        server_time=None,
        series=(
            WatchSeries(interval="1d"),
            WatchSeries(interval="4h"),
            WatchSeries(interval="1h", candles=tuple(bars)),
        ),
    )


@pytest.mark.parametrize("mirror", [False, True])
def test_frozen_level_confirms_earliest_retest_and_enters_after_observation(mirror: bool) -> None:
    archive = _archive(
        {0: (100, 112, 95, 100), 2: (100, 110, 95, 100), 3: (104, 111, 95, 100)},
        mirror=mirror,
    )
    stamps = tuple(_stamp(hour) for hour in range(4))

    result = replay_range_retest(archive, stamps)

    side = result.long if mirror else result.short
    assert (side.reaction_count, side.confirmed_count, side.selected_count) == (1, 1, 1)
    (row,) = side.selected
    assert (row.signal_open, row.observable_at, row.entry_open) == (
        BASE,
        _stamp(2),
        BASE + 4 * HOUR,
    )
    assert (row.lower, row.upper, row.stop) == (
        Decimal(90),
        Decimal(110),
        Decimal(88 if mirror else 112),
    )
    assert (row.entry_price, row.closed_holding_bars, row.net_return) == (
        Decimal(100),
        168,
        Decimal(".0059"),
    )


@pytest.mark.parametrize(
    "hours,missing,expected",
    [
        ((0,), None, (1, 0)),
        ((0, 1, 2), None, (1, 0)),
        ((0, 1, 2, 3, 4), None, (0, 1)),
        ((0, 2, 3), None, (1, 0)),
        ((0, 1, 2, 3), 1, (1, 0)),
    ],
)
def test_retest_window_expires_only_after_three_consecutive_observed_bars(
    hours: tuple[int, ...], missing: int | None, expected: tuple[int, int]
) -> None:
    overrides = {0: (100, 112, 95, 100), 4: (100, 110, 95, 100)}
    if missing is not None or 1 not in hours:
        overrides[2] = (100, 110, 95, 100)
    archive = _archive(overrides, missing=missing)

    side = replay_range_retest(archive, tuple(map(_stamp, hours))).short

    assert (side.retest_pending_count, side.expired_count) == expected
    assert (side.reaction_count, side.confirmed_count) == (1, 0)


@pytest.mark.parametrize(
    "bar,expected",
    [
        ((100, 110, 95, 110), (1, 0, 0, 0)),
        ((100, 110, 90, 90), (1, 1, 0, 0)),
        ((100, 113, 95, 100), (1, 0, 1, 0)),
        ((100, 110, 90, 100), (1, 1, 0, 0)),
        ((110, 110, 95, 100), (0, 0, 1, 0)),
        ((100, 112, 95, 100), (0, 0, 1, 1)),
        ((100, 108, 90, 90), (1, 0, 0, 0)),
    ],
)
def test_invalidation_precedes_retest_and_stop_equality_is_allowed(
    bar: OHLC, expected: tuple[int, int, int, int]
) -> None:
    archive = _archive({0: (100, 112, 95, 100), 1: bar})

    side = replay_range_retest(archive, (_stamp(0), _stamp(1))).short

    assert (
        side.invalidated_count,
        side.ambiguous_retest_count,
        side.retest_pending_count,
        side.confirmed_count,
    ) == expected


def test_early_confirmation_stamp_cannot_use_archived_candle() -> None:
    archive = _archive({0: (100, 112, 95, 100), 1: (100, 110, 95, 100)})

    side = replay_range_retest(archive, (_stamp(0), _stamp(1, 8999))).short

    assert (side.reaction_count, side.retest_pending_count, side.confirmed_count) == (1, 1, 0)


def test_third_observed_hour_can_confirm() -> None:
    archive = _archive({0: (100, 112, 95, 100), 3: (100, 110, 95, 100)})

    side = replay_range_retest(archive, tuple(map(_stamp, range(4)))).short

    (row,) = side.selected
    assert (side.expired_count, row.observable_at, row.entry_open) == (
        0,
        _stamp(3),
        BASE + 5 * HOUR,
    )


def test_retest_selection_reserves_full_window_even_after_early_stop() -> None:
    archive = _archive(
        {
            0: (100, 112, 95, 100),
            1: (100, 110, 95, 100),
            3: (100, 112, 95, 100),
            30: (100, 107, 93, 100),
            31: (100, 107, 94, 100),
        },
        last=200,
    )

    result = replay_range_retest(archive, tuple(map(_stamp, (0, 1, 30, 31))))

    (short,) = result.short.selected
    (long,) = result.long.completed
    assert (short.closed_holding_bars, short.maturity_at) == (1, BASE + 171 * HOUR)
    assert (long.entry_open, result.long.selected) == (BASE + 33 * HOUR, ())


@pytest.mark.parametrize("last,missing", [(2, None), (172, 3), (172, 9)])
def test_confirmation_requires_exact_entry_and_full_maturity(
    last: int, missing: int | None
) -> None:
    archive = _archive({0: (100, 112, 95, 100), 1: (100, 110, 95, 100)}, last=last, missing=missing)

    side = replay_range_retest(archive, (_stamp(0), _stamp(1))).short

    assert (side.retest_pending_count, side.confirmed_count, side.pending_count) == (0, 1, 1)
    assert side.completed == side.selected == ()


def test_duplicate_observations_and_shared_confirmation_do_not_duplicate_trades() -> None:
    archive = _archive({0: (100, 112, 95, 100), 1: (110, 112, 95, 100), 2: (100, 112, 95, 100)})

    side = replay_range_retest(archive, (_stamp(0), _stamp(0, 9001), _stamp(1), _stamp(2))).short

    assert (side.reaction_count, side.duplicate_confirmation_count, side.confirmed_count) == (
        3,
        1,
        1,
    )
    (row,) = side.completed
    assert (row.signal_open, row.observable_at) == (BASE, _stamp(2))


def test_ambiguous_reaction_is_never_a_candidate() -> None:
    archive = _archive({0: (100, 112, 88, 100), 1: (100, 110, 95, 100)})

    result = replay_range_retest(archive, (_stamp(0), _stamp(0, 9001), _stamp(1)))

    for side in (result.long, result.short):
        assert (side.ambiguous_count, side.reaction_count, side.confirmed_count) == (1, 0, 0)


def test_baseline_enters_after_reaction_without_observed_retest() -> None:
    archive = _archive({0: (100, 112, 95, 100)})

    side = replay_range_reversal(archive, (_stamp(0),)).short

    (row,) = side.selected
    assert (row.observable_at, row.entry_open, row.net_return) == (
        _stamp(0),
        BASE + 2 * HOUR,
        Decimal(".0059"),
    )
