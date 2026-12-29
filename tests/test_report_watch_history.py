from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

import pytest

from tests.test_report_futures_mark import _state
from tradingagents.dataflows.crypto_models import Asset
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import (
    DURATIONS,
    Interval,
    WatchCandle,
    WatchSeries,
    WatchSnapshot,
)
from tradingagents.forecast_journal import run_facts
from tradingagents.memory import TradingMemoryLog
from tradingagents.report_measurements import report_context
from tradingagents.report_runs import ReportRunMetadata
from tradingagents.report_watch_history import observe_watch_history, render_watch_history

MIDNIGHT = datetime(2026, 12, 29, tzinfo=UTC)
HOUR = DURATIONS["1h"]
TICK = timedelta(milliseconds=1)


def _bar(
    interval: Interval, end: datetime, prices: tuple[Decimal, Decimal, Decimal]
) -> WatchCandle:
    close, low, high = prices
    return WatchCandle(
        interval=interval,
        open_time=end - DURATIONS[interval],
        close_time=end - TICK,
        open=close,
        high=high,
        low=low,
        close=close,
        volume=Decimal(1),
    )


def _series(interval: Interval, end: datetime, closes: tuple[Decimal, ...]) -> WatchSeries:
    return WatchSeries(
        interval=interval,
        candles=tuple(
            _bar(interval, end - (len(closes) - 1 - index) * DURATIONS[interval], (v, v - 1, v + 1))
            for index, v in enumerate(closes)
        ),
    )


def _snapshot(asset: Asset, cutoff: datetime, series: tuple[WatchSeries, ...]) -> WatchSnapshot:
    return WatchSnapshot(
        asset=asset,
        symbol=f"{asset}USDT",
        as_of=cutoff,
        cutoff=cutoff,
        observable_at=cutoff,
        server_time=None,
        series=tuple(
            s.model_copy(update={"candles": tuple(c for c in s.candles if c.close_time < cutoff)})
            for s in series
        ),
    )


def _breakout_series(
    level: Decimal, direction: Literal["long", "short"], latest: Decimal
) -> tuple[WatchSeries, ...]:
    daily = _series("1d", MIDNIGHT, (Decimal(100),) * 60)
    four = _series("4h", MIDNIGHT, (Decimal(100),) * 60)
    sign = 1 if direction == "long" else -1
    hour = _series("1h", MIDNIGHT - HOUR, (level - sign,) * 22)
    fired = _bar(
        "1h",
        MIDNIGHT,
        (level + 2 * sign, level - 1, level + 3)
        if sign == 1
        else (level - 2, level - 3, level + 1),
    )
    following = _bar("1h", MIDNIGHT + HOUR, (latest, latest, latest))
    return daily, four, WatchSeries(interval="1h", candles=(*hour.candles, fired, following))


@pytest.mark.parametrize(
    ("asset", "direction", "threshold", "latest", "status"),
    [
        ("BTC", "long", "48960", "48917.90", "lost"),
        ("ETH", "long", "1566.83", "1568.62", "held"),
        ("ETH", "short", "1566.83", "1565", "held"),
        ("ETH", "short", "1566.83", "1567.83", "lost"),
        ("ETH", "short", "1566.83", "1566.83", "equal"),
    ],
)
def test_frozen_breakout_level_uses_only_subsequent_close_and_observed_range(
    asset: Asset,
    direction: Literal["long", "short"],
    threshold: str,
    latest: str,
    status: str,
) -> None:
    level, close = Decimal(threshold), Decimal(latest)
    series = _breakout_series(level, direction, close)
    if asset == "BTC":
        hour = series[2]
        prior_range = tuple(
            bar.model_copy(update={"low": Decimal("48900")}) for bar in hour.candles[:-2]
        )
        series = (
            *series[:2],
            WatchSeries(interval="1h", candles=(*prior_range, *hour.candles[-2:])),
        )
    prior = _snapshot(asset, MIDNIGHT - HOUR, series)
    current = _snapshot(asset, MIDNIGHT + HOUR, series)

    lifecycle = observe_watch_history(prior, current).breakout

    assert lifecycle is not None
    assert (lifecycle.direction, lifecycle.condition.threshold, lifecycle.status) == (
        direction,
        level,
        status,
    )
    assert lifecycle.condition.as_of == MIDNIGHT - TICK
    assert (lifecycle.latest_close_time, lifecycle.latest_close) == (MIDNIGHT + HOUR - TICK, close)
    assert lifecycle.first_later_range_touch == (MIDNIGHT + HOUR - TICK if close == level else None)


@pytest.mark.parametrize(
    ("cutoff", "expected"),
    [
        (MIDNIGHT - TICK, None),
        (MIDNIGHT - TICK + timedelta.resolution, "untested"),
    ],
)
def test_candle_at_cutoff_is_not_finalized_and_new_trigger_is_untested(
    cutoff: datetime,
    expected: str | None,
) -> None:
    series = _breakout_series(Decimal(100), "long", Decimal(101))
    prior = _snapshot("BTC", MIDNIGHT - HOUR, series)

    result = observe_watch_history(prior, _snapshot("BTC", cutoff, series))

    assert result.status == "available"
    assert (result.breakout.status if result.breakout else None) == expected
    if result.breakout is not None:
        assert (
            result.breakout.latest_close is None and result.breakout.first_later_range_touch is None
        )


def _timeline_series() -> tuple[WatchSeries, ...]:
    daily = _series("1d", MIDNIGHT, tuple(map(Decimal, [100] * 60 + [130])))
    four = _series("4h", MIDNIGHT, tuple(map(Decimal, [100] * 60 + [90, 95, 110])))
    return daily, four, _series("1h", MIDNIGHT + HOUR, (Decimal(100),) * 60)


@pytest.mark.parametrize("rolling", [False, True])
def test_replay_preserves_the_daily_window_at_each_close(rolling: bool) -> None:
    daily = _series("1d", MIDNIGHT, (Decimal(90),) * 10 + (Decimal(100),) * 57)
    series = (daily, *_timeline_series()[1:2], _series("1h", MIDNIGHT, (Decimal(100),) * 100))
    prior_daily = daily.model_copy(update={"decision_window_start": daily.candles[10].open_time})
    current_daily = daily.model_copy(
        update={"decision_window_start": daily.candles[12 if rolling else 10].open_time}
    )
    prior = _snapshot("BTC", MIDNIGHT - timedelta(days=2), (prior_daily, *series[1:]))
    current = _snapshot("BTC", MIDNIGHT, (current_daily, *series[1:]))
    decision = evaluate_watch(current)
    unbounded = evaluate_watch(_snapshot("BTC", MIDNIGHT, series))
    assert decision.statuses == unbounded.statuses == ("ok",) * 3
    assert (decision.bias, unbounded.bias) == ("neutral", "long")

    result = observe_watch_history(prior, current)

    assert result.status == "available"
    assert [(s.direction, s.observed_hours) for s in result.bias] == [("neutral", 48)]


@pytest.mark.parametrize("explicit_current_window", [False, True])
def test_replay_with_unverifiable_daily_window_fails_closed(explicit_current_window: bool) -> None:
    daily = _series("1d", MIDNIGHT, (Decimal(90),) * 10 + (Decimal(100),) * 55)
    series = (daily, *_timeline_series()[1:])
    current_daily = WatchSeries(
        interval="1d",
        candles=daily.candles[-55:],
        decision_window_start=daily.candles[-55].open_time if explicit_current_window else None,
    )
    prior = _snapshot("BTC", MIDNIGHT - HOUR, series)
    current = _snapshot("BTC", MIDNIGHT, (current_daily, *series[1:]))
    assert evaluate_watch(current).statuses == ("ok",) * 3
    assert evaluate_watch(current).bias == "neutral"

    result = observe_watch_history(prior, current)

    assert result.status == "incomplete_coverage"
    assert not result.bias and not result.setup and result.breakout is None


def test_report_context_anchors_prior_and_replays_both_higher_timeframes_at_their_close(
    tmp_path: Path,
) -> None:
    series = _timeline_series()
    start = MIDNIGHT - 8 * HOUR
    prior = _snapshot("BTC", start + timedelta(minutes=17), series)
    current = _snapshot("BTC", MIDNIGHT + HOUR + timedelta(minutes=50), series)
    prior_state, state = _state(prior, None), _state(current, None)
    prior_state["trade_date"], state["trade_date"] = "2026-12-28", "2026-12-29"
    saved = ReportRunMetadata(
        schema_version=1,
        ticker="BTC-USD",
        trade_date=start.date(),
        created_at=start + HOUR,
        snapshot=run_facts(prior_state)[0],
        completed_at=start + HOUR,
    )
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})

    context = report_context(journal, state, saved_run=saved, prior_watch=prior)

    assert context is not None
    result = context.watch_history
    assert [(s.direction, s.first_close + TICK, s.observed_hours) for s in result.setup] == [
        ("short", start, 4),
        ("neutral", start + 4 * HOUR, 4),
        ("long", MIDNIGHT, 1),
    ]
    assert [(s.direction, s.first_close + TICK) for s in result.bias] == [
        ("neutral", start),
        ("long", MIDNIGHT),
    ]
    assert result.wall_elapsed == timedelta(hours=9, minutes=33)
    assert result.breakout is None
    assert "2026-12-28T16:00+00:00" in render_watch_history(result, "en")
    assert "2026-12-28T23:00+07:00" in render_watch_history(result, "vi")


@pytest.mark.parametrize("untrusted", ["prior", "current"])
def test_report_context_needs_authenticated_watch_on_both_ends(
    tmp_path: Path, untrusted: str
) -> None:
    series = _breakout_series(Decimal(100), "long", Decimal(101))
    prior = _snapshot("BTC", MIDNIGHT - HOUR, series)
    current = _snapshot("BTC", MIDNIGHT + HOUR, series)
    prior_state, state = _state(prior, None), _state(current, None)
    prior_state["trade_date"], state["trade_date"] = "2026-12-28", "2026-12-29"
    snapshot, _ = run_facts(prior_state)
    if untrusted == "prior":
        snapshot = snapshot.model_copy(update={"watch_details": None})
    else:
        del state["crypto_futures_watch_data"]
    saved = ReportRunMetadata(
        schema_version=1,
        ticker="BTC-USD",
        trade_date=snapshot.trade_date,
        created_at=MIDNIGHT - HOUR,
        snapshot=snapshot,
    )
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})

    context = report_context(journal, state, saved_run=saved, prior_watch=prior)

    assert context is not None
    assert context.watch_history.status == "missing_authenticated_watch"
    assert context.watch_history.breakout is None


@pytest.mark.parametrize("gap", ["missing", "contract", "1h", "4h", "1d"])
def test_missing_evidence_does_not_report_transitions_or_breakout(gap: str) -> None:
    series = _timeline_series()
    prior = _snapshot("BTC", MIDNIGHT - 8 * HOUR, series)
    current = _snapshot(
        "ETH" if gap == "contract" else "BTC",
        MIDNIGHT + HOUR,
        tuple(
            s.model_copy(update={"candles": s.candles[:-2] + s.candles[-1:]})
            if s.interval == gap
            else s
            for s in series
        ),
    )

    result = observe_watch_history(None if gap == "missing" else prior, current)

    assert result.status == {
        "missing": "missing_authenticated_watch",
        "contract": "contract_mismatch",
    }.get(gap, "incomplete_coverage")
    assert not result.bias and not result.setup and result.breakout is None
