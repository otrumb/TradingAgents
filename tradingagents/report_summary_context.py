"""Localized explanations of typed watch and comparison facts."""

from datetime import UTC
from decimal import ROUND_HALF_UP, Decimal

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
    }
    pullbacks = {
        "long:min_pullback_low_minus_own_ema20": (
            "closest low above its own EMA20",
            "đáy gần nhất còn trên EMA20 của chính nến đó",
        ),
        "short:max_pullback_high_minus_own_ema20": (
            "closest high below its own EMA20",
            "đỉnh gần nhất còn dưới EMA20 của chính nến đó",
        ),
    }
    failed = []
    for condition in watch.conditions:
        if (
            condition.interval == "4h"
            and condition.name.startswith(f"{watch.bias}:")
            and not condition.met
        ):
            if condition.name in pullbacks:
                en, vi = pullbacks[condition.name]
                gap = abs(condition.observed)
                rounded = gap.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                distance = "<0.01" if gap and rounded == 0 else f"{rounded:.2f}"
                failed.append(
                    f"{label(language, en, vi)} {distance} USDT "
                    + label(language, "(previous three 4h candles)", "(3 nến 4h trước)")
                    + f" [{condition.name}]; "
                    + label(language, "failed", "chưa đạt")
                )
                continue
            en, vi = descriptions[condition.name.split(":", 1)[1]]
            if condition.name in {"short:close_below_ema20", "long:close_above_ema20"}:
                gap = condition.observed - condition.threshold
                relation = (
                    label(language, "above", "trên")
                    if gap > 0
                    else label(language, "below", "dưới")
                    if gap < 0
                    else label(language, "equal to", "bằng")
                )
                rounded = abs(gap).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                distance = "<0.01" if gap and rounded == 0 else f"{rounded:.2f}"
                failed.append(
                    f"[{condition.name}]: "
                    f"{label(language, 'close', 'giá đóng cửa')} {condition.observed:.2f} "
                    f"{relation} EMA20 {condition.threshold:.2f}; "
                    f"{label(language, 'gap', 'chênh lệch')} {distance} USDT; "
                    + label(
                        language, "prices rounded to 2 decimals", "giá làm tròn 2 chữ số thập phân"
                    )
                    + f"; {label(language, 'required', 'yêu cầu')} close {condition.comparison} EMA20; "
                    + label(language, "failed", "chưa đạt")
                )
                continue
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
    if (
        delta.watch_action.previous == delta.watch_action.current == "wait"
        and delta.watch_reasons is not None
        and delta.watch_reasons.changed
    ):
        changes.append(
            label(language, "WAIT reason", "Lý do WAIT")
            + f": {', '.join(delta.watch_reasons.previous)} -> "
            + ", ".join(delta.watch_reasons.current)
        )
    elif (
        delta.watch_action.previous == delta.watch_action.current == "wait"
        and delta.watch_reasons is None
        and context.snapshot.watch_reasons is not None
    ):
        changes.append(
            label(
                language,
                "WAIT reason: previous=unavailable; current=",
                "Lý do WAIT: trước đó=unavailable; hiện tại=",
            )
            + ", ".join(context.snapshot.watch_reasons)
        )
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


def saved_comparison_summary(context: ReportContext | None, language: ReportLanguage) -> str:
    heading = label(language, "Latest saved comparison", "So sánh báo cáo đã lưu gần nhất")
    if context is None or context.saved_delta is None or context.saved_run_created_at is None:
        return f"- {heading}: " + label(language, "unavailable", "chưa có dữ liệu")
    delta = context.saved_delta
    stamp = context.saved_run_created_at.astimezone(UTC).isoformat()
    watch_previous = delta.watch_action.previous or "unavailable"
    watch_current = delta.watch_action.current or "unavailable"
    watch_status = context.saved_watch_delta_status
    summary = (
        f"- {heading}: analysis date={delta.previous_date}; created at={stamp} (UTC); "
        f"Market Bias {delta.rating.previous} -> {delta.rating.current}; "
        f"Spot Action {delta.spot_action.previous or 'unavailable'} -> "
        f"{delta.spot_action.current or 'unavailable'}; "
        f"Futures Watch {watch_previous} -> {watch_current} ({watch_status})."
    )
    transitions = []
    if delta.watch_details is not None:
        transitions.extend(
            f"{frame.interval} {frame.previous.signal} -> {frame.current.signal}"
            for frame in delta.watch_details.timeframes
            if frame.previous is not None
            and frame.current is not None
            and frame.previous.signal != frame.current.signal
        )
    if delta.watch_reasons is not None and delta.watch_reasons.changed:
        transitions.append(
            label(language, "WAIT reason", "Lý do WAIT")
            + f" {', '.join(delta.watch_reasons.previous)} -> "
            + ", ".join(delta.watch_reasons.current)
        )
    if transitions:
        summary += (
            "\n  - "
            + label(language, "Saved Watch changes", "Thay đổi Watch đã lưu")
            + ": "
            + "; ".join(transitions)
            + "."
        )
    return summary


def prior_level_summary(context: ReportContext | None, language: ReportLanguage) -> str:
    heading = label(language, "Earlier saved 1h levels", "Mốc 1h từ báo cáo đã lưu trước")
    if context is None or context.prior_level_observation is None:
        return f"- {heading}: " + label(language, "unavailable", "chưa có dữ liệu")
    observation = context.prior_level_observation
    if observation.status == "unavailable":
        return f"- {heading}: unavailable ({observation.reason}); retest lifecycle: not assessed."
    assert observation.source_cutoff is not None
    assert observation.source_window_start is not None
    assert observation.source_window_end is not None
    assert observation.observation_start is not None
    assert observation.observation_end is not None
    lines = [
        f"- {heading}: source cutoff={observation.source_cutoff.astimezone(UTC).isoformat()} (UTC); "
        f"fixed 20h window={observation.source_window_start.astimezone(UTC).isoformat()}.."
        f"{observation.source_window_end.astimezone(UTC).isoformat()}; "
        f"intervening finalized 1h bars={observation.observation_start.astimezone(UTC).isoformat()}.."
        f"{observation.observation_end.astimezone(UTC).isoformat()}."
    ]
    for boundary in (observation.support, observation.resistance):
        assert boundary is not None
        evidence = f"status={boundary.status}"
        if boundary.touch_time is not None:
            evidence += (
                f"; first touch close time={boundary.touch_time.astimezone(UTC).isoformat()}"
                f"; extreme={boundary.touch_extreme}; close={boundary.touch_close}"
            )
        if boundary.return_time is not None:
            evidence += (
                f"; first inside close time={boundary.return_time.astimezone(UTC).isoformat()}"
                f"; close={boundary.return_close}"
            )
        lines.append(f"  - Old 1h {boundary.side} {boundary.level}: {evidence}.")
    lines.append(
        "  - Retest lifecycle: not assessed; no order, entry, fill, stop, target, or signal inferred."
    )
    return "\n".join(lines)
