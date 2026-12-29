from datetime import UTC, datetime
from decimal import Decimal
from typing import Literal, assert_never

from pydantic import AwareDatetime

from tradingagents.dataflows.crypto_models import FrozenModel, Metric
from tradingagents.dataflows.crypto_watch_models import DURATIONS, WatchCandle, WatchSnapshot
from tradingagents.report_futures_mark import price_distance, price_side, render_mark_comparison
from tradingagents.report_language import ReportLanguage, label


class OldBoundaryEvidence(FrozenModel):
    side: Literal["support", "resistance"]
    level: Decimal
    status: Literal["not_touched", "touched", "touched_returned", "two_boundaries_ambiguous"]
    touch_time: AwareDatetime | None = None
    touch_extreme: Decimal | None = None
    touch_close: Decimal | None = None
    return_time: AwareDatetime | None = None
    return_close: Decimal | None = None


class PriorLevelObservation(FrozenModel):
    status: Literal["available", "unavailable"]
    reason: Literal[
        "available",
        "missing_authenticated_watch",
        "missing_1h_history",
        "non_contiguous_1h_history",
        "contract_mismatch",
        "cutoff_not_strictly_earlier",
    ]
    source_cutoff: AwareDatetime | None = None
    source_window_start: AwareDatetime | None = None
    source_window_end: AwareDatetime | None = None
    observation_start: AwareDatetime | None = None
    observation_end: AwareDatetime | None = None
    support: OldBoundaryEvidence | None = None
    resistance: OldBoundaryEvidence | None = None
    retest_lifecycle: Literal["not_assessed"] = "not_assessed"


def observe_prior_levels(
    prior: WatchSnapshot | None, current: WatchSnapshot | None
) -> PriorLevelObservation:
    if prior is None or current is None:
        return PriorLevelObservation(status="unavailable", reason="missing_authenticated_watch")
    if (
        prior.symbol != current.symbol
        or prior.market != current.market
        or prior.source != current.source
    ):
        return PriorLevelObservation(status="unavailable", reason="contract_mismatch")
    if prior.cutoff is None or current.cutoff is None or prior.cutoff >= current.cutoff:
        return PriorLevelObservation(status="unavailable", reason="cutoff_not_strictly_earlier")
    prior_hourly = prior.series[2].candles
    current_hourly = current.series[2].candles
    if len(prior_hourly) < 21 or not current_hourly:
        return PriorLevelObservation(status="unavailable", reason="missing_1h_history")
    source = prior_hourly[-21:-1]
    reference = prior_hourly[-1]
    observations = tuple(c for c in current_hourly if c.open_time > reference.open_time)
    expected_start = reference.open_time + DURATIONS["1h"]
    hour = DURATIONS["1h"]
    if (
        not _contiguous_from((*source, reference), source[0].open_time)
        or reference.close_time + hour < prior.cutoff
        or not _contiguous_from(observations, expected_start)
        or observations[-1].close_time + hour < current.cutoff
    ):
        return PriorLevelObservation(
            status="unavailable",
            reason="non_contiguous_1h_history",
            source_cutoff=prior.cutoff,
            source_window_start=source[0].open_time,
            source_window_end=source[-1].close_time,
        )
    lower = min(c.low for c in source)
    upper = max(c.high for c in source)
    return PriorLevelObservation(
        status="available",
        reason="available",
        source_cutoff=prior.cutoff,
        source_window_start=source[0].open_time,
        source_window_end=source[-1].close_time,
        observation_start=observations[0].open_time,
        observation_end=observations[-1].close_time,
        support=_boundary("support", lower, lower, upper, observations),
        resistance=_boundary("resistance", upper, lower, upper, observations),
    )


def _contiguous_from(bars: tuple[WatchCandle, ...], start: datetime) -> bool:
    return bool(bars) and all(
        bar.interval == "1h" and bar.open_time == start + index * DURATIONS["1h"]
        for index, bar in enumerate(bars)
    )


def _boundary(
    side: Literal["support", "resistance"],
    level: Decimal,
    lower: Decimal,
    upper: Decimal,
    observations: tuple[WatchCandle, ...],
) -> OldBoundaryEvidence:
    touched = next(
        (
            candle
            for candle in observations
            if (candle.low <= level if side == "support" else candle.high >= level)
        ),
        None,
    )
    if touched is None:
        return OldBoundaryEvidence(side=side, level=level, status="not_touched")
    if touched.low <= lower and touched.high >= upper:
        return OldBoundaryEvidence(
            side=side,
            level=level,
            status="two_boundaries_ambiguous",
            touch_time=touched.close_time.astimezone(UTC),
            touch_extreme=touched.low if side == "support" else touched.high,
            touch_close=touched.close,
        )
    returned = next(
        (
            candle
            for candle in observations
            if candle.open_time >= touched.open_time and lower < candle.close < upper
        ),
        None,
    )
    return OldBoundaryEvidence(
        side=side,
        level=level,
        status="touched_returned" if returned is not None else "touched",
        touch_time=touched.close_time.astimezone(UTC),
        touch_extreme=touched.low if side == "support" else touched.high,
        touch_close=touched.close,
        return_time=returned.close_time.astimezone(UTC) if returned is not None else None,
        return_close=returned.close if returned is not None else None,
    )


def _render_close_history(
    boundary: OldBoundaryEvidence, bars: tuple[WatchCandle, ...], language: ReportLanguage
) -> str:
    level = boundary.level
    match boundary.side:
        case "resistance":
            direction = 1
            sequence = label(language, "Closed above, latest below", "Đã đóng trên, mới nhất dưới")
            count = label(language, "strict closes above", "số nến đóng trên")
            extreme_label = label(
                language,
                "highest high after first such close",
                "đỉnh cao nhất sau lần đóng trên đầu tiên",
            )
        case "support":
            direction = -1
            sequence = label(language, "Closed below, latest above", "Đã đóng dưới, mới nhất trên")
            count = label(language, "strict closes below", "số nến đóng dưới")
            extreme_label = label(
                language,
                "lowest low after first such close",
                "đáy thấp nhất sau lần đóng dưới đầu tiên",
            )
        case unreachable:
            assert_never(unreachable)
    qualifying = [index for index, bar in enumerate(bars) if bar.close.compare(level) == direction]
    later = bars[qualifying[0] + 1 :] if qualifying else ()
    extreme = (
        max((bar.high for bar in later), default=None)
        if direction == 1
        else min((bar.low for bar in later), default=None)
    )
    answer = (
        label(language, "yes", "có")
        if qualifying and bars[-1].close.compare(level) == -direction
        else label(language, "no", "không")
    )
    value = f"{extreme:f} USDT" if extreme is not None else label(language, "n/a", "không áp dụng")
    return f"{sequence}: {answer}; {count}: {len(qualifying)}; {extreme_label}: {value}."


def render_prior_levels(
    observation: PriorLevelObservation | None,
    language: ReportLanguage,
    candles: tuple[WatchCandle, ...],
    *,
    mark: Metric | None = None,
) -> str:
    heading = label(language, "Earlier saved 1h levels", "Mốc 1h từ báo cáo đã lưu trước")
    unavailable = label(language, "unavailable", "chưa có dữ liệu")
    disclaimer = label(
        language,
        "Retest lifecycle: not assessed; no order, entry, fill, stop, target, or signal inferred.",
        "Chưa đánh giá retest; không suy ra lệnh, điểm vào, khớp lệnh, dừng lỗ, mục tiêu hay tín hiệu.",
    )
    if observation is None:
        return f"- {heading}: {unavailable}. {disclaimer}"
    if observation.status == "unavailable":
        return f"- {heading}: {unavailable} ({observation.reason}). {disclaimer}"
    assert observation.source_cutoff is not None
    assert observation.source_window_start is not None
    assert observation.source_window_end is not None
    assert observation.observation_start is not None
    assert observation.observation_end is not None
    assert observation.support is not None and observation.resistance is not None
    frozen = label(language, "fixed 20h window", "cửa sổ 20h cố định")
    intervening = label(language, "intervening finalized 1h bars", "nến 1h đã đóng giữa hai mốc")
    cutoff = label(language, "source cutoff", "mốc chốt dữ liệu nguồn")
    latest_heading = label(language, "Latest finalized 1h close", "Giá đóng cửa 1h mới nhất")
    lines = [
        f"- {heading}: {cutoff}={observation.source_cutoff.astimezone(UTC).isoformat()} (UTC); "
        f"{frozen}={observation.source_window_start.astimezone(UTC).isoformat()}.."
        f"{observation.source_window_end.astimezone(UTC).isoformat()}; "
        f"{intervening}={observation.observation_start.astimezone(UTC).isoformat()}.."
        f"{observation.observation_end.astimezone(UTC).isoformat()}.",
        "  - "
        + label(
            language,
            "Frozen, not rolling; nearest to finalized close first. Counts use validated intervening bars only. "
            "Equality neither qualifies nor extends a strict streak. Extremes exclude the first qualifying candle.",
            "Mốc cố định, không cuốn chiếu; mốc gần giá đóng cửa trước. Chỉ đếm nến giữa hai mốc đã xác thực. "
            "Đóng bằng mốc không được tính và ngắt chuỗi cùng phía. Cực trị không tính nến đóng vượt mốc đầu tiên.",
        ),
    ]
    bars = tuple(bar for bar in candles if bar.open_time >= observation.observation_start)
    latest = (
        bars[-1]
        if _contiguous_from(bars, observation.observation_start)
        and bars[-1].close_time == observation.observation_end
        else None
    )
    lines.append(
        f"  - {latest_heading}: {latest.close:f} USDT ({latest.close_time.astimezone(UTC).isoformat()})."
        if latest is not None
        else f"  - {latest_heading}: {unavailable}."
    )
    boundaries = [observation.support, observation.resistance]
    if latest is not None:
        current_close = latest.close
        boundaries.sort(key=lambda boundary: abs(current_close - boundary.level))
    nearest_heading = label(
        language,
        "Nearest old 1h level (by finalized close; observation only)",
        "Mốc 1h cũ gần nhất (theo giá đóng nến; chỉ quan sát)",
    )
    if latest is None:
        lines.insert(0, f"- {nearest_heading}: {unavailable}.")
    lines.extend(
        "  " + line
        for line in render_mark_comparison(
            mark if latest is not None else None,
            (observation.support.level, observation.resistance.level),
            language,
            frozen_levels=True,
        )
    )
    for boundary in boundaries:
        reference = (
            label(language, "Old 1h support", "Hỗ trợ 1h cũ")
            if boundary.side == "support"
            else label(language, "Old 1h resistance", "Kháng cự 1h cũ")
        )
        evidence = f"{label(language, 'historical status', 'trạng thái lịch sử')}={boundary.status}"
        details = ""
        if boundary.touch_time is not None:
            details = (
                f"{label(language, 'first touch close time', 'giờ đóng nến chạm đầu tiên')}="
                f"{boundary.touch_time.astimezone(UTC).isoformat()}"
                f"; {label(language, 'extreme', 'cực trị')}={boundary.touch_extreme}"
                f"; {label(language, 'close', 'giá đóng')}={boundary.touch_close}"
            )
        if boundary.return_time is not None:
            details += (
                f"; {label(language, 'first inside close time', 'giờ đóng nến đầu tiên trở vào biên')}="
                f"{boundary.return_time.astimezone(UTC).isoformat()}"
                f"; {label(language, 'close', 'giá đóng')}={boundary.return_close}"
            )
        side_label = label(
            language, "latest close vs this level", "giá đóng mới nhất so với mốc này"
        )
        streak_label = label(
            language, "consecutive closes on latest strict side", "số nến đóng liên tiếp cùng phía"
        )
        if latest is None:
            current = f"{side_label}: {unavailable}; {streak_label}: {unavailable}"
        else:
            level = boundary.level
            side = price_side(latest.close, level, language)
            comparison = latest.close.compare(level)
            streak = 0
            for bar in reversed(bars):
                if comparison == 0 or bar.close.compare(level) != comparison:
                    break
                streak += 1
            current = f"{side_label}: {side}; {streak_label}: {streak}"
        if latest is not None and boundary is boundaries[0]:
            gap = unavailable
            if mark is not None and mark.value is not None and mark.observed_at is not None:
                distance = Decimal(price_distance(mark.value, boundary.level))
                rounded = f"{distance:.2f}"
                approximation = "≈" if Decimal(rounded) != distance else ""
                gap = (
                    "<0.01 USDT"
                    if distance and rounded == "0.00"
                    else f"{approximation}{rounded} USDT"
                )
            lines.insert(
                0,
                f"- {nearest_heading}: {reference} {boundary.level:f}; {current}; "
                f"{label(language, 'later mark gap (premiumIndex)', 'khoảng cách mark sau nến đóng (premiumIndex)')}: {gap}.",
            )
            current = ""
        if latest is None:
            assessment = unavailable
        elif boundary.side == "support" and (
            latest.close < boundary.level
            or (mark is not None and mark.value is not None and mark.value < boundary.level)
        ):
            assessment = label(
                language,
                "if price approaches from below, watch for a possible reclaim/rejection; compare the next 1h close with this level",
                "nếu giá tiếp cận từ dưới, quan sát khả năng lấy lại mốc hoặc bị từ chối; đối chiếu nến 1h đóng tiếp theo với mốc",
            )
        else:
            assessment = label(
                language,
                "if price approaches this level again, observe a later 1h close relative to it",
                "nếu giá lại tiếp cận mốc này, quan sát giá đóng cửa 1h sau đó so với mốc",
            )
        lines.append(
            f"  - {reference} {boundary.level:f}: {evidence}"
            + (f"; {current}" if current else "")
            + ". "
            f"{label(language, 'Next assessment', 'Đánh giá tiếp theo')}: {assessment}."
        )
        if details:
            lines.append(f"    - {details}.")
        history = (
            _render_close_history(boundary, bars, language)
            if latest is not None
            else f"{label(language, 'Strict close history', 'Lịch sử đóng nến vượt mốc')}: {unavailable}."
        )
        lines.append(f"    - {history}")
    lines.append(f"  - {disclaimer}")
    return "\n".join(lines)
