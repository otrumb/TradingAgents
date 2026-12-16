"""Localized explanations of typed watch and comparison facts."""

from datetime import UTC

from tradingagents.agents.schemas import PortfolioRating
from tradingagents.dataflows.crypto_watch_models import WatchDecision
from tradingagents.report_language import ReportLanguage, label
from tradingagents.report_measurements import ReportContext
from tradingagents.spot_decision import SpotAction, SpotDecision


def flat_sell_explanation(action: SpotDecision | None, language: ReportLanguage) -> list[str]:
    """Explain only a known flat Sell; unavailable holdings remain unknown."""
    if (
        action is None
        or action.market_bias != PortfolioRating.SELL
        or action.action != SpotAction.NO_TRADE
        or action.allocation.held_quantity != 0
    ):
        return []
    return [
        label(
            language,
            "- Sell NO TRADE reason: Spot holding is zero; nothing to sell.",
            "- Lý do Sell NO TRADE: vị thế Spot bằng 0; không có gì để bán.",
        )
    ]


def missing_setup_explanation(watch: WatchDecision, language: ReportLanguage) -> list[str]:
    """Summarize failed typed 4h tests on the daily bias side, independent of AI."""
    if "missing_setup" not in watch.reasons:
        return []
    descriptions = {
        "close_above_ema20": ("close above EMA20", "giá đóng cửa trên EMA20"),
        "close_below_ema20": ("close below EMA20", "giá đóng cửa dưới EMA20"),
        "close_above_previous_high": (
            "close above previous candle high",
            "giá đóng cửa trên đỉnh nến trước",
        ),
        "close_below_previous_low": (
            "close below previous candle low",
            "giá đóng cửa dưới đáy nến trước",
        ),
        "min_pullback_low_minus_own_ema20": (
            "at least one of the previous three 4h candles has low <= its own EMA20",
            "ít nhất một trong 3 nến 4h trước có đáy <= EMA20 của chính nến đó",
        ),
        "max_pullback_high_minus_own_ema20": (
            "at least one of the previous three 4h candles has high >= its own EMA20",
            "ít nhất một trong 3 nến 4h trước có đỉnh >= EMA20 của chính nến đó",
        ),
    }
    failed = []
    for condition in watch.conditions:
        if (
            condition.interval == "4h"
            and condition.name.startswith(f"{watch.bias}:")
            and not condition.met
        ):
            en, vi = descriptions[condition.name.split(":", 1)[1]]
            failed.append(
                f"{label(language, en, vi)} [{condition.name}]: "
                f"{label(language, 'observed', 'quan sát')}={condition.observed}; "
                f"{label(language, 'required threshold', 'ngưỡng yêu cầu')} "
                f"{condition.comparison} {condition.threshold}; "
                + label(language, "failed", "chưa đạt")
            )
    heading = label(language, "Missing setup", "Thiết lập còn thiếu")
    return [f"- {heading}: 4h {watch.bias} (missing_setup); " + "; ".join(failed) + "."]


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
