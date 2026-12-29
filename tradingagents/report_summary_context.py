"""Localized explanations of typed watch and comparison facts."""

from datetime import UTC, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Final

from tradingagents.agents.schemas import PortfolioRating
from tradingagents.dataflows.crypto_watch_models import WatchDecision
from tradingagents.dataflows.crypto_watch_report import render_watch_details, render_watch_timing
from tradingagents.report_delta import WatchDetailsDelta
from tradingagents.report_futures_observation import render_4h_progress
from tradingagents.report_language import ReportLanguage, label
from tradingagents.report_measurements import ReportContext
from tradingagents.spot_decision import SpotAction, SpotDecision

_ICT: Final = timezone(timedelta(hours=7))


def render_watch_hierarchy(watch: WatchDecision, language: ReportLanguage) -> list[str]:
    verdict = f"- Futures Watch: {watch.action}"
    if watch.action == "wait":
        verdict += label(
            language,
            "; no validated entry signal; directional outcome unscored",
            "; chưa có tín hiệu vào lệnh được xác nhận; không chấm điểm theo hướng (unscored)",
        )
    if watch.cutoff is not None:
        zone, zone_name = (_ICT, "ICT") if language == "vi" else (UTC, "UTC")
        stamp = watch.cutoff.astimezone(zone)
        verdict += (
            f"; {label(language, 'data cutoff', 'chốt dữ liệu')} {stamp:%Y-%m-%d %H:%M} {zone_name}"
        )
    return [
        verdict + ".",
        f"- {label(language, '1d trend', 'Xu hướng 1d')}: {watch.bias}",
        f"- {label(language, '4h setup/rebound', 'Thiết lập/nhịp hồi 4h')}: {watch.setup}",
        f"- {label(language, '1h trigger', 'Kích hoạt 1h')}: {watch.trigger}",
        *render_4h_progress(watch, language),
    ]


def render_watch_evidence(watch: WatchDecision, language: ReportLanguage) -> list[str]:
    lines = [
        "",
        label(language, "#### Watch evidence", "#### Bằng chứng Watch"),
        render_watch_timing(watch, language),
    ]
    if language == "en":
        lines.append(render_watch_details(watch))
    return lines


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


def _watch_changes(
    details: WatchDetailsDelta, language: ReportLanguage, separator: str
) -> list[str]:
    changes = []
    for frame in details.timeframes:
        previous, current = frame.previous, frame.current
        if previous is None or current is None:
            continue
        threshold_changed = False
        time_changed = previous.latest_close_time != current.latest_close_time
        for condition in details.conditions:
            before, after = condition.previous, condition.current
            if condition.interval == frame.interval and before is not None and after is not None:
                threshold_changed |= before.threshold != after.threshold
                time_changed |= before.as_of != after.as_of
        evidence = [
            label(language, en, vi)
            for changed, en, vi in (
                (
                    previous.latest_close != current.latest_close,
                    "close price changed",
                    "giá đóng thay đổi",
                ),
                (threshold_changed, "threshold changed", "ngưỡng thay đổi"),
                (time_changed, "evidence time updated", "thời điểm bằng chứng cập nhật"),
                (
                    previous.status != current.status,
                    "data status changed",
                    "trạng thái dữ liệu thay đổi",
                ),
            )
            if changed
        ]
        if previous.signal != current.signal:
            signal = f"{previous.signal} -> {current.signal}"
        elif evidence:
            signal = (
                label(language, "signal unchanged", "tín hiệu không đổi") + f" ({current.signal})"
            )
        else:
            continue
        changes.append(f"{frame.interval}{separator} " + ", ".join((signal, *evidence)))
    return changes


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
        changes.extend(_watch_changes(delta.watch_details, language, ":"))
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
        transitions.extend(_watch_changes(delta.watch_details, language, ""))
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
