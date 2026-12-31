import json
from collections.abc import Iterable, Iterator
from datetime import datetime
from decimal import Decimal
from typing import Literal

from tradingagents.dataflows.crypto_forecast_models import FuturesForecast
from tradingagents.dataflows.crypto_models import FrozenModel
from tradingagents.dataflows.crypto_watch_models import DURATIONS, WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import (
    FuturesReferenceOutlook,
    Leaning,
    ReviewPoint,
)
from tradingagents.memory.journal_records import Entry
from tradingagents.report_delta import (
    ReportDelta,
    ReportSnapshot,
    WatchDetails,
    WatchDetailsDelta,
    WatchTimeframe,
    WatchTimeframeDelta,
    compare_prior_report,
    compare_report,
)
from tradingagents.report_futures_display import safe_futures_lead
from tradingagents.report_futures_outlook import vietnamese_review_point
from tradingagents.report_language import ReportLanguage, label
from tradingagents.report_prior_levels import PriorLevelObservation
from tradingagents.report_runs import ReportRunMetadata
from tradingagents.report_watch_history import BreakoutLifecycle, WatchHistory


class PriorDateComparison(FrozenModel):
    source: Literal["journal", "saved_report"]
    delta: ReportDelta


def _journal_comparable_snapshots(
    rows: Iterable[tuple[Entry, ReportSnapshot]], current_watch: WatchSnapshot | None
) -> Iterator[ReportSnapshot]:
    for entry, snapshot in rows:
        if "futures_forecast" in entry and current_watch is not None:
            decision = FuturesForecast.model_validate_json(
                json.dumps(entry["futures_forecast"])
            ).decision
            if (
                decision.observable_at is not None
                and current_watch.observable_at is not None
                and decision.observable_at >= current_watch.observable_at
            ):
                continue
            if (
                decision.symbol == current_watch.symbol
                and decision.cutoff is not None
                and current_watch.cutoff is not None
                and decision.cutoff < current_watch.cutoff
                and decision.observable_at is not None
                and current_watch.observable_at is not None
                and decision.action == snapshot.watch_action
                and snapshot.watch_reasons in (None, decision.reasons)
                and WatchDetails.from_decision(decision) == snapshot.watch_details
            ):
                yield snapshot
                continue
        yield snapshot.model_copy(
            update={
                "outlook_leaning": None,
                "watch_action": None,
                "watch_details": None,
                "watch_reasons": None,
            }
        )


def prior_date_delta(
    current: ReportSnapshot,
    journal_delta: ReportDelta | None,
    saved_previous: ReportSnapshot | None,
) -> PriorDateComparison | None:
    if (
        saved_previous is not None
        and saved_previous.trade_date < current.trade_date
        and (journal_delta is None or saved_previous.trade_date > journal_delta.previous_date)
    ):
        return PriorDateComparison(
            source="saved_report", delta=compare_report(current, saved_previous)
        )
    if journal_delta is not None:
        return PriorDateComparison(source="journal", delta=journal_delta)
    return None


def verified_journal_prior_delta(
    current: ReportSnapshot,
    rows: Iterable[tuple[Entry, ReportSnapshot]],
    current_watch: WatchSnapshot | None,
) -> ReportDelta | None:
    eligible = (
        (entry, snapshot)
        for entry, snapshot in rows
        if snapshot.ticker == current.ticker and snapshot.trade_date < current.trade_date
    )
    return compare_prior_report(current, _journal_comparable_snapshots(eligible, current_watch))


def _frame_changes(delta: WatchDetailsDelta) -> tuple[WatchTimeframeDelta, ...]:
    return tuple(
        frame
        for frame in delta.timeframes
        if (before := frame.previous) is not None
        and (after := frame.current) is not None
        and before.status == after.status == "ok"
        and before.signal != after.signal
    )


def _render_frames(frames: tuple[WatchTimeframeDelta, ...], language: ReportLanguage) -> str:
    stages = {
        "1d": label(language, "bias", "xu hướng"),
        "4h": label(language, "setup", "thiết lập"),
        "1h": label(language, "trigger", "kích hoạt"),
    }
    return ", ".join(
        f"{frame.interval} {stages[frame.interval]} {frame.previous.signal} → {frame.current.signal}"
        for frame in frames
        if frame.previous is not None and frame.current is not None
    )


def render_prior_date_comparison(
    comparison: PriorDateComparison | None, language: ReportLanguage
) -> str:
    if comparison is None:
        return ""
    delta = comparison.delta
    source = (
        label(language, "journal", "nhật ký")
        if comparison.source == "journal"
        else label(language, "saved report", "báo cáo đã lưu")
    )
    changes = []
    for name, field in (
        (label(language, "Spot rating", "Đánh giá Spot"), delta.rating),
        ("Spot Action", delta.spot_action),
    ):
        if field.changed and field.previous is not None and field.current is not None:
            changes.append(f"{name} {field.previous} → {field.current}")
    previous, current = delta.outlook_leaning.previous, delta.outlook_leaning.current
    if previous not in (None, "unavailable") and current not in (None, "unavailable", previous):
        names = {
            "long_leaning": label(language, "long-leaning", "nghiêng tăng"),
            "short_leaning": label(language, "short-leaning", "nghiêng giảm"),
            "balanced": label(language, "balanced", "cân bằng"),
        }
        heading = label(language, "Futures outlook", "Triển vọng Futures")
        changes.append(f"{heading} {names[previous]} → {names[current]}")
    if delta.watch_details is not None:
        stages = _render_frames(_frame_changes(delta.watch_details), language)
        if stages:
            changes.append("Futures Watch " + stages)
    heading = label(language, "Previous analysis date", "Ngày phân tích trước")
    detail = "; ".join(changes) or label(
        language, "no verified changes", "không ghi nhận thay đổi đã xác thực"
    )
    return f"- {heading}: {delta.previous_date} ({source}); {detail}."


class PriceObservation(FrozenModel):
    start: datetime
    end: datetime
    first_open: Decimal
    latest_close: Decimal
    low: Decimal
    high: Decimal


class PriorCallReview(FrozenModel):
    symbol: str
    created_at: datetime
    completed_at: datetime | None
    previous: Literal["long_leaning", "short_leaning", "balanced"]
    current: Leaning | None
    review_point: ReviewPoint | None
    prices: PriceObservation | None
    watch_changes: tuple[WatchTimeframeDelta, ...] | None = None
    breakout: BreakoutLifecycle | None = None
    previous_rationale: str | None = None
    current_rationale: str | None = None


def _rationale(
    outlook: FuturesReferenceOutlook | None, frames: Iterable[WatchTimeframe | None]
) -> str | None:
    if outlook is None or outlook.status != "available":
        return None
    closes = {
        frame.interval: frame.latest_close_time
        for frame in frames
        if frame is not None and frame.status == "ok" and frame.latest_close_time is not None
    }
    return safe_futures_lead(outlook.rationale, closes=closes) or None


def review_prior_call(
    saved: ReportRunMetadata | None,
    current: ReportSnapshot,
    evidence: WatchSnapshot | None,
    *,
    history: WatchHistory,
    levels: PriorLevelObservation | None,
    watch_delta: WatchDetailsDelta | None = None,
    previous_outlook: FuturesReferenceOutlook | None = None,
    current_outlook: FuturesReferenceOutlook | None = None,
) -> PriorCallReview | None:
    if saved is None or evidence is None or history.status != "available":
        return None
    previous = saved.snapshot.outlook_leaning
    completed = saved.completed_at
    if previous in (None, "unavailable") or (
        completed is not None
        and (evidence.observable_at is None or completed >= evidence.observable_at)
    ):
        return None
    prices = None
    if completed is not None and levels is not None and levels.status == "available":
        bars = (
            tuple(
                bar
                for bar in evidence.series[2].candles
                if bar.open_time >= completed and bar.close_time <= history.through_close
            )
            if history.through_close is not None
            else ()
        )
        if (
            bars
            and bars[0].open_time - completed < DURATIONS["1h"]
            and bars[-1].close_time == levels.observation_end == history.through_close
        ):
            prices = PriceObservation(
                start=bars[0].open_time,
                end=bars[-1].close_time,
                first_open=bars[0].open,
                latest_close=bars[-1].close,
                low=min(bar.low for bar in bars),
                high=max(bar.high for bar in bars),
            )
    frames = watch_delta.timeframes if watch_delta is not None else ()
    return PriorCallReview(
        symbol=evidence.symbol,
        created_at=saved.created_at,
        completed_at=completed,
        previous=previous,
        current=current.outlook_leaning,
        review_point=previous_outlook.review_point if previous_outlook is not None else None,
        prices=prices,
        watch_changes=_frame_changes(watch_delta) if watch_delta is not None else None,
        breakout=history.breakout,
        previous_rationale=_rationale(previous_outlook, (frame.previous for frame in frames)),
        current_rationale=_rationale(current_outlook, (frame.current for frame in frames)),
    )


def _render_coincident_evidence(review: PriorCallReview, language: ReportLanguage) -> str:
    missing = label(language, "unavailable", "chưa có dữ liệu")
    frames = review.watch_changes
    changes = (
        missing
        if frames is None
        else _render_frames(frames, language)
        or label(language, "no verified signal changes", "không có thay đổi tín hiệu đã xác thực")
    )
    breakout = review.breakout
    level = missing
    if breakout is not None:
        status = {
            "held": label(language, "held", "giữ được"),
            "lost": label(language, "lost", "đã mất"),
            "equal": label(language, "closed at level", "đóng đúng mốc"),
            "untested": label(language, "no later closed bar", "chưa có nến đóng sau đó"),
        }[breakout.status]
        level = f"{breakout.condition.threshold} USDT ({breakout.direction}): {status}"
        if breakout.latest_close is not None:
            level += (
                f" ({label(language, 'latest close', 'giá đóng mới nhất')} {breakout.latest_close})"
            )
    heading = label(
        language,
        "Evidence observed alongside the calls; causation not established",
        "Bằng chứng quan sát cùng kỳ; chưa xác lập quan hệ nhân quả",
    )
    return (
        f"- {heading}: "
        f"{label(language, 'Watch signal changes', 'Thay đổi tín hiệu Watch')}: {changes}; "
        f"{label(language, 'Latest historical frozen 1h breakout level', 'Mốc phá biên 1h cố định gần nhất trong lịch sử')}: {level}."
    )


def render_prior_call_review(
    review: PriorCallReview | None,
    language: ReportLanguage,
    *,
    displayed_current_rationale: str = "",
) -> str:
    heading = label(language, "Previous AI leaning", "Thiên hướng AI lần trước")
    missing = label(language, "unavailable", "chưa có dữ liệu")
    if review is None:
        return f"- {heading}: {missing}."
    names = {
        "long_leaning": label(language, "long-leaning", "nghiêng tăng"),
        "short_leaning": label(language, "short-leaning", "nghiêng giảm"),
        "balanced": label(language, "balanced", "cân bằng"),
    }
    point = review.review_point
    when = (
        missing
        if point in (None, "unavailable")
        else (vietnamese_review_point(point) if language == "vi" else point.replace("_", " "))
    )
    now = names[review.current] if review.current not in (None, "unavailable") else missing
    change = (
        missing
        if review.current in (None, "unavailable")
        else label(language, "unchanged", "không đổi")
        if review.current == review.previous
        else label(language, "changed", "đã đổi")
    )
    completion = review.completed_at.isoformat() if review.completed_at else missing
    lines = [
        f"- {heading} ({review.symbol}, {label(language, 'created', 'tạo lúc')} {review.created_at.isoformat()}, "
        f"{label(language, 'completed', 'hoàn tất lúc')} {completion}): {names[review.previous]}; "
        f"{label(language, 'planned review', 'mốc xem lại dự kiến')}: {when}; "
        f"{label(language, 'current AI leaning', 'thiên hướng AI hiện tại')}: {now}; "
        f"{label(language, 'comparison', 'so sánh')}: {change}.",
    ]
    bars = review.prices
    observed = label(
        language,
        "Full finalized 1h bars since completion",
        "Nến 1h trọn vẹn đã đóng sau khi hoàn tất",
    )
    value = (
        missing
        if bars is None
        else (
            f"{bars.start.isoformat()} – {bars.end.isoformat()}; "
            f"{label(language, 'first open', 'giá mở đầu')} {bars.first_open:f}, "
            f"{label(language, 'latest close', 'giá đóng mới nhất')} {bars.latest_close:f}, "
            f"{label(language, 'range', 'biên độ')} {bars.low:f}–{bars.high:f} USDT"
        )
    )
    lines.append(
        f"- {observed}: {value}. "
        + label(
            language,
            "Price observation only, not a forecast verdict. Watch WAIT is not a directional forecast.",
            "Chỉ quan sát giá, không chấm đúng sai. Watch WAIT không dự báo hướng giá.",
        )
    )
    lines.append(_render_coincident_evidence(review, language))
    attribution = label(
        language,
        "same-run Outlook, not a verified cause",
        "Outlook cùng lần chạy, không phải nguyên nhân đã xác thực",
    )
    rationales = [
        (
            label(language, "Prior AI rationale", "Lý do AI nêu lần trước"),
            review.previous_rationale,
        ),
    ]
    current_rationale = review.current_rationale
    if not displayed_current_rationale or (
        current_rationale
        and current_rationale != displayed_current_rationale
        and not displayed_current_rationale.startswith(current_rationale + " ")
    ):
        rationales.append(
            (
                label(language, "Current AI rationale", "Lý do AI nêu hiện tại"),
                current_rationale,
            )
        )
    for name, rationale in rationales:
        quote = f"“{rationale}”" if rationale else missing
        lines.append(f"- {name} ({attribution}): {quote}")
    return "\n".join(lines)
