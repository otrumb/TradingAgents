from datetime import UTC, datetime, timedelta
from decimal import Decimal

from tradingagents.dataflows.crypto_double_turn import DoubleTurnInput
from tradingagents.dataflows.crypto_watch_models import DURATIONS, Interval, WatchCandle

Row = tuple[str, str, str, str]
FLAT: Row = ("95", "96", "94", "95")
TOP: tuple[Row, ...] = (
    ("95", "96", "94", "95"),
    ("96", "98", "94", "96"),
    ("98", "100", "97", "98"),
    ("96", "98", "94", "96"),
    ("95", "96", "93", "95"),
    ("93", "95", "90", "93"),
    ("95", "96", "93", "95"),
    ("95", "97", "94", "95"),
    ("96", "98", "94", "96"),
    ("97", "99", "95", "97"),
    ("98", "100", "97", "98"),
    ("96", "98", "94", "96"),
    ("95", "96", "94", "95"),
)


def reflect(rows: tuple[Row, ...]) -> tuple[Row, ...]:
    return tuple(
        (
            str(200 - Decimal(o)),
            str(200 - Decimal(low)),
            str(200 - Decimal(high)),
            str(200 - Decimal(close)),
        )
        for o, high, low, close in rows
    )


def inputs(rows: tuple[Row, ...], interval: Interval = "1d") -> DoubleTurnInput:
    start = datetime(2024, 1, 1, tzinfo=UTC)
    duration = DURATIONS[interval]
    bars = tuple(
        WatchCandle(
            interval=interval,
            open_time=start + index * duration,
            close_time=start + (index + 1) * duration - timedelta(milliseconds=1),
            open=Decimal(o),
            high=Decimal(high),
            low=Decimal(low),
            close=Decimal(close),
            volume=Decimal(1),
        )
        for index, (o, high, low, close) in enumerate(rows)
    )
    return DoubleTurnInput(interval, bars, start + len(rows) * duration)
