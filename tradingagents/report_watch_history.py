"""Report-only replay between authenticated Watch snapshots."""

from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from itertools import pairwise
from typing import Final, Literal

from tradingagents.dataflows.crypto_models import FrozenModel
from tradingagents.dataflows.crypto_watch_backtest import _watch_prefixes
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import (
    DURATIONS,
    EPOCH,
    HISTORICAL_OBSERVATION_LATENCY,
    WATCH_SAFETY_LAG,
    Direction,
    Interval,
    WatchCandle,
    WatchCondition,
    WatchDecision,
    WatchSeries,
    WatchSnapshot,
)
from tradingagents.report_language import ReportLanguage, label

_HOUR: Final = DURATIONS["1h"]
_TICK: Final = timedelta(milliseconds=1)
_ICT: Final = timezone(timedelta(hours=7))


class ObservedState(FrozenModel):
    direction: Direction
    first_close: datetime
    observed_hours: int


class BreakoutLifecycle(FrozenModel):
    direction: Literal["long", "short"]
    condition: WatchCondition
    status: Literal["untested", "held", "lost", "equal"]
    latest_close_time: datetime | None = None
    latest_close: Decimal | None = None
    first_later_range_touch: datetime | None = None


class WatchHistory(FrozenModel):
    status: Literal[
        "available", "missing_authenticated_watch", "contract_mismatch", "incomplete_coverage"
    ]
    wall_elapsed: timedelta | None = None
    through_close: datetime | None = None
    bias: tuple[ObservedState, ...] = ()
    setup: tuple[ObservedState, ...] = ()
    breakout: BreakoutLifecycle | None = None


def _last_finalized(cutoff: datetime, duration: timedelta) -> datetime:
    elapsed = cutoff - EPOCH + _TICK - timedelta.resolution
    return EPOCH + (elapsed // duration) * duration - _TICK


def _covered(decision: WatchDecision) -> bool:
    cutoff = decision.cutoff
    if cutoff is None or decision.statuses != ("ok",) * 3:
        return False
    expected = tuple(_last_finalized(cutoff, DURATIONS[axis]) for axis in ("1d", "4h", "1h"))
    return decision.latest_close_times == expected


def _state_runs(stamps: tuple[datetime, ...], states: list[Direction]) -> tuple[ObservedState, ...]:
    starts = [0, *(i for i in range(1, len(states)) if states[i] != states[i - 1])]
    return tuple(
        ObservedState(
            direction=states[start], first_close=stamps[start], observed_hours=end - start
        )
        for start, end in zip(starts, (*starts[1:], len(states) - 1), strict=True)
    )


def _breakout(condition: WatchCondition, later: tuple[WatchCandle, ...]) -> BreakoutLifecycle:
    direction = "long" if condition.comparison == ">" else "short"
    if not later:
        return BreakoutLifecycle(direction=direction, condition=condition, status="untested")
    latest = later[-1]
    level = condition.threshold
    favorable = latest.close > level if direction == "long" else latest.close < level
    return BreakoutLifecycle(
        direction=direction,
        condition=condition,
        status="equal" if latest.close == level else "held" if favorable else "lost",
        latest_close_time=latest.close_time,
        latest_close=latest.close,
        first_later_range_touch=next(
            (bar.close_time for bar in later if bar.low <= level <= bar.high), None
        ),
    )


def _restore_windows(
    prefix: WatchSnapshot, prior: WatchSnapshot, rolling: set[Interval]
) -> WatchSnapshot:
    series = []
    for window, old in zip(prefix.series, prior.series, strict=True):
        start = old.decision_window_start
        if start is not None and old.interval in rolling:
            start += window.candles[-1].open_time - old.candles[-1].open_time
        series.append(window.model_copy(update={"decision_window_start": start}))
    return prefix.model_copy(update={"series": tuple(series)})


def observe_watch_history(
    prior: WatchSnapshot | None, current: WatchSnapshot | None
) -> WatchHistory:
    """Use only authenticated saved inputs; omit both projections if replay coverage fails."""
    if prior is None or current is None:
        return WatchHistory(status="missing_authenticated_watch")
    if (prior.symbol, prior.source, prior.market, prior.endpoint) != (
        current.symbol,
        current.source,
        current.market,
        current.endpoint,
    ):
        return WatchHistory(status="contract_mismatch")
    incomplete = WatchHistory(status="incomplete_coverage")
    if (
        prior.cutoff is None
        or current.cutoff is None
        or prior.cutoff >= current.cutoff
        or prior.observable_at is None
        or current.observable_at is None
        or prior.observable_at >= current.observable_at
    ):
        return incomplete
    anchor, endpoint = evaluate_watch(prior), evaluate_watch(current)
    if not _covered(anchor) or not _covered(endpoint):
        return incomplete

    series: list[WatchSeries] = []
    rolling: set[Interval] = set()
    for old, new in zip(prior.series, current.series, strict=True):
        start, end = old.decision_window_start, new.decision_window_start
        if start != end:
            # An advancing bound is verifiable only when it tracks finalized candles.
            advance = new.candles[-1].open_time - old.candles[-1].open_time
            if start is None or end is None or end - start != advance:
                return incomplete
            rolling.add(old.interval)
        saved = {bar.open_time: bar for bar in old.candles}
        if new.failure is not None or any(
            bar.open_time in saved and saved[bar.open_time] != bar for bar in new.candles
        ):
            return incomplete
        appended = tuple(bar for bar in new.candles if bar.close_time >= prior.cutoff)
        series.append(WatchSeries(interval=old.interval, candles=old.candles + appended))

    reference = prior.series[2].candles[-1]
    following = series[2].candles[len(prior.series[2].candles) :]
    hours = (reference, *following)
    stamps = tuple(bar.close_time for bar in hours)
    if (
        current.series[2].candles[-1:] != hours[-1:]
        or stamps[-1] != _last_finalized(current.cutoff, _HOUR)
        or any(right - left != _HOUR for left, right in pairwise(stamps))
    ):
        return incomplete

    times = tuple(
        bar.close_time + timedelta.resolution + HISTORICAL_OBSERVATION_LATENCY + WATCH_SAFETY_LAG
        for bar in following
    )
    # Prefix timestamps are synthetic clocks for finality, not claims about collection time.
    archive_end = max(current.cutoff, *times) if times else current.cutoff
    archive = WatchSnapshot(
        asset=current.asset,
        symbol=current.symbol,
        as_of=archive_end,
        cutoff=archive_end,
        observable_at=archive_end,
        server_time=None,
        series=tuple(series),
    )
    decisions = (
        anchor,
        *(
            evaluate_watch(_restore_windows(prefix, prior, rolling))
            for prefix in _watch_prefixes(archive, times)
        ),
    )
    final = decisions[-1]
    if (
        (final.bias, final.setup, final.trigger)
        != (endpoint.bias, endpoint.setup, endpoint.trigger)
        or final.latest_close_times != endpoint.latest_close_times
        or final.conditions != endpoint.conditions
    ):
        return incomplete
    breakout = None
    for index, (stamp, decision) in enumerate(zip(stamps, decisions, strict=True)):
        if not _covered(decision) or decision.latest_close_times[2] != stamp:
            return incomplete
        for c in decision.conditions:
            if c.interval == "1h" and c.met and c.as_of == stamp and c.comparison in (">", "<"):
                breakout = (c, index)
    return WatchHistory(
        status="available",
        wall_elapsed=current.observable_at - prior.observable_at,
        through_close=stamps[-1],
        bias=_state_runs(stamps, [decision.bias for decision in decisions]),
        setup=_state_runs(stamps, [decision.setup for decision in decisions]),
        breakout=_breakout(breakout[0], hours[breakout[1] + 1 :]) if breakout is not None else None,
    )


def _close_stamp(stamp: datetime, language: ReportLanguage) -> str:
    zone = _ICT if language == "vi" else UTC
    return (stamp + _TICK).astimezone(zone).isoformat(timespec="minutes")


def render_watch_history(history: WatchHistory, language: ReportLanguage) -> str:
    """Render localized Markdown bullets; close labels show the end of each candle."""
    timeline = label(language, "Watch state timeline", "Diễn biến trạng thái Watch")
    heading = label(language, "Latest historical 1h breakout", "Phá biên 1h gần nhất trong lịch sử")
    if history.through_close is None or history.wall_elapsed is None:
        reason = {
            "missing_authenticated_watch": (
                "missing authenticated Watch snapshots",
                "thiếu dữ liệu Watch đã xác thực",
            ),
            "contract_mismatch": ("different contracts", "khác hợp đồng"),
            "incomplete_coverage": (
                "missing contiguous finalized history",
                "thiếu lịch sử nến đã đóng liên tục",
            ),
        }.get(history.status, ("unavailable", "không có dữ liệu"))
        missing = label(language, *reason)
        return f"- {timeline}: {missing}.\n- {heading}: {missing}."
    through = _close_stamp(history.through_close, language)
    hours, minutes = divmod(history.wall_elapsed // timedelta(minutes=1), 60)
    scope = label(
        language,
        f"saved anchor through {through}; wall time between snapshots: {hours}h {minutes}m.",
        f"từ mốc đã lưu đến {through}; hai bản ghi cách nhau {hours} giờ {minutes} phút.",
    )
    lines = [f"- {timeline}: {scope}"]
    directions = {"long": "tăng", "short": "giảm", "neutral": "trung tính"}
    unit = label(language, "h observed", "giờ quan sát")
    for en, vi, states in (
        ("1d bias", "Thiên hướng 1d", history.bias),
        ("4h setup", "Thiết lập 4h", history.setup),
    ):
        entries = [
            f"{_close_stamp(s.first_close, language)}: "
            f"{label(language, s.direction, directions[s.direction])} "
            f"({s.observed_hours} {unit})"
            for s in states
        ]
        lines.append(f"  - {label(language, en, vi)}: {'; '.join(entries)}.")
    breakout = history.breakout
    if breakout is None:
        none = label(language, "none in observed window.", "không ghi nhận trong khoảng quan sát.")
        return "\n".join((*lines, f"- {heading}: {none}"))
    condition = breakout.condition
    stamp = _close_stamp(condition.as_of, language)
    side = label(language, *(("up", "lên") if breakout.direction == "long" else ("down", "xuống")))
    outcome = label(
        language,
        *{
            "held": ("held", "giữ mốc"),
            "lost": ("lost", "mất mốc"),
            "equal": ("equal", "bằng mốc"),
            "untested": ("untested", "chưa có nến sau để kiểm chứng"),
        }[breakout.status],
    )
    lines.append(
        f"- {heading}: {stamp}, {side} {condition.threshold:f} USDT; "
        + label(
            language,
            f"trigger close {condition.observed:f} USDT; frozen level {outcome}.",
            f"giá đóng khi phá biên {condition.observed:f} USDT; mốc cố định: {outcome}.",
        )
    )
    if breakout.latest_close_time is not None and breakout.latest_close is not None:
        latest = _close_stamp(breakout.latest_close_time, language)
        latest_label = label(language, "Latest subsequent close", "Giá đóng nến sau mới nhất")
        lines.append(f"  - {latest_label}: {breakout.latest_close:f} USDT ({latest}).")
        touch = breakout.first_later_range_touch
        reaction = label(language, "Later candle range touch", "Biên nến sau chạm mốc")
        value = (
            _close_stamp(touch, language)
            if touch
            else label(language, "none observed", "không ghi nhận")
        )
        lines.append(f"  - {reaction}: {value}.")
    disclaimer = label(language, "Not an executable signal.", "Không phải tín hiệu vào lệnh.")
    return "\n".join((*lines, f"  - {disclaimer}"))
