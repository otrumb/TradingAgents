from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from tradingagents.dataflows.crypto_models import SourceFailure
from tradingagents.dataflows.crypto_watch_models import (
    WATCH_SAFETY_LAG,
    WatchCandle,
    WatchSeries,
    WatchSnapshot,
)
from tradingagents.report_language import ReportLanguage
from tradingagents.report_timing import render_candle_freshness


@pytest.fixture
def frozen_watch() -> WatchSnapshot:
    cutoff = datetime(2026, 12, 29, 8, 52, tzinfo=UTC)
    candle = WatchCandle(
        interval="1h",
        open_time=datetime(2026, 12, 29, 7, tzinfo=UTC),
        close_time=datetime(2026, 12, 29, 7, 59, 59, 999000, tzinfo=UTC),
        open=Decimal(100),
        high=Decimal(105),
        low=Decimal(95),
        close=Decimal(101),
        volume=Decimal(1),
    )
    return WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        cutoff=cutoff,
        observable_at=cutoff + WATCH_SAFETY_LAG,
        server_time=cutoff + WATCH_SAFETY_LAG,
        as_of=None,
        series=(
            WatchSeries(interval="1d"),
            WatchSeries(interval="4h"),
            WatchSeries(interval="1h", candles=(candle,)),
        ),
    )


@pytest.mark.parametrize(
    ("created_at", "language", "due_display"),
    [
        (datetime(2026, 12, 29, 9, tzinfo=UTC), "en", "2026-12-29 09:00 UTC"),
        (datetime(2026, 12, 29, 9, 17, tzinfo=UTC), "vi", "2026-12-29 16:00 ICT"),
    ],
)
def test_warns_at_elapsed_hour_boundary_in_report_language(
    frozen_watch: WatchSnapshot, created_at: datetime, language: ReportLanguage, due_display: str
) -> None:
    assert due_display in render_candle_freshness(frozen_watch, created_at, language)


@pytest.mark.parametrize(
    "created_at",
    [datetime(2026, 12, 29, 8, 59, 59, 999999, tzinfo=UTC), None, datetime(2026, 12, 29, 9, 17)],
)
def test_no_warning_before_boundary_or_without_an_aware_creation_time(
    frozen_watch: WatchSnapshot, created_at: datetime | None
) -> None:
    assert render_candle_freshness(frozen_watch, created_at, "en") == ""


def test_does_not_count_a_boundary_that_preceded_the_cutoff(frozen_watch: WatchSnapshot) -> None:
    cutoff = datetime(2026, 12, 29, 9, 10, tzinfo=UTC)
    server_time = cutoff + WATCH_SAFETY_LAG
    watch = frozen_watch.model_copy(
        update={"cutoff": cutoff, "server_time": server_time, "observable_at": server_time}
    )

    assert render_candle_freshness(watch, datetime(2026, 12, 29, 9, 17, tzinfo=UTC), "en") == ""


@pytest.mark.parametrize(
    "case", ["absent", "historical", "missing_clock", "missing_hour", "future"]
)
def test_no_warning_when_frozen_watch_cannot_establish_a_live_gap(
    frozen_watch: WatchSnapshot, case: str
) -> None:
    created_at = datetime(2026, 12, 29, 9, 17, tzinfo=UTC)
    daily, four_hour, _ = frozen_watch.series
    empty_series = daily, four_hour, WatchSeries(interval="1h")
    snapshots = {
        "absent": None,
        "historical": frozen_watch.model_copy(
            update={"as_of": frozen_watch.cutoff, "server_time": None}
        ),
        "missing_clock": frozen_watch.model_copy(
            update={
                "cutoff": None,
                "server_time": None,
                "observable_at": None,
                "series": empty_series,
                "clock_failure": SourceFailure(kind="unavailable", detail="No exchange clock"),
            }
        ),
        "missing_hour": frozen_watch.model_copy(update={"series": empty_series}),
        "future": frozen_watch.model_copy(
            update={"observable_at": created_at + timedelta(seconds=1)}
        ),
    }

    assert render_candle_freshness(snapshots[case], created_at, "en") == ""
