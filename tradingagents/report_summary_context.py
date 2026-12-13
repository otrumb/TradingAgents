"""Localized explanations of typed watch and comparison facts."""

from datetime import UTC

from tradingagents.dataflows.crypto_watch_models import WatchDecision
from tradingagents.report_language import ReportLanguage, label
from tradingagents.report_measurements import ReportContext


def conflict_explanation(watch: WatchDecision, language: ReportLanguage) -> list[str]:
    """Explain conflict without turning observation cadence into eligibility."""
    if "timeframe_conflict" not in watch.reasons:
        return []
    signals = f"1d {watch.bias}; 4h {watch.setup}; 1h {watch.trigger}"
    return [
        label(
            language,
            f"- WAIT: {signals}; timeframes are not aligned (timeframe_conflict). "
            "Eligible for directional consideration only when 1d/4h/1h align "
            "with sufficient, fresh data; next candle close is observation cadence only.",
            f"- WAIT: {signals}; các khung chưa đồng thuận (timeframe_conflict). "
            "Chỉ đủ điều kiện xem xét hướng khi 1d/4h/1h đồng thuận và dữ liệu đầy đủ, "
            "còn mới; nến đóng tiếp theo chỉ là nhịp quan sát.",
        )
    ]


def baseline_summary(context: ReportContext | None, language: ReportLanguage) -> str:
    """Expose selected baseline without selecting or inferring another source."""
    heading = label(language, "Comparison baseline", "Mốc so sánh")
    if context is None or context.delta is None:
        return f"- {heading}: " + label(language, "unavailable", "chưa có dữ liệu (unavailable)")
    delta = context.delta
    stamp = context.prior_run_created_at
    source = (
        label(language, "saved report", "báo cáo đã lưu")
        if stamp is not None
        else label(language, "journal", "nhật ký")
    )
    timing = (
        stamp.astimezone(UTC).isoformat() + " (UTC)"
        if stamp is not None
        else label(language, "no run time recorded", "không có giờ chạy được ghi nhận")
    )
    lines = [
        f"- {heading}: {source}; "
        + label(language, "analysis date", "ngày phân tích")
        + f"={delta.previous_date}; {timing}"
    ]
    changes = []
    if delta.rating.changed:
        changes.append(f"Market Bias: {delta.rating.previous} -> {delta.rating.current}")
    if delta.watch_details is not None:
        for frame in delta.watch_details.timeframes:
            if (
                frame.previous is not None
                and frame.current is not None
                and frame.previous.signal != frame.current.signal
            ):
                changes.append(
                    f"{frame.interval}: {frame.previous.signal} -> {frame.current.signal}"
                )
    if changes:
        lines.append(
            "- "
            + label(language, "Changes vs baseline", "Thay đổi so với mốc")
            + ": "
            + "; ".join(changes)
        )
    return "\n".join(lines)
