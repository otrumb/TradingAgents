from tradingagents.dataflows.crypto_watch_models import WatchDecision
from tradingagents.report_futures_mark import compact_price
from tradingagents.report_language import ReportLanguage, label
from tradingagents.report_summary_facts import FuturesSummaryFacts


def render_advisor_watch(watch: WatchDecision, language: ReportLanguage) -> list[str]:
    stage = f"1d {watch.bias} / 4h {watch.setup} / 1h {watch.trigger}"
    lines = [
        label(
            language,
            f"- Futures Watch: {watch.action.upper()} · {stage}.",
            f"- Theo dõi Futures: {watch.action.upper()} · {stage}.",
        )
    ]
    if watch.action == "wait":
        lines.append(
            label(
                language,
                "- WAIT means rules have not confirmed an aligned setup, not that AI found no opportunity.",
                "- WAIT nghĩa là quy tắc chưa xác nhận thiết lập đồng thuận, không có nghĩa AI không thấy cơ hội.",
            )
        )
    if any(status != "ok" for status in watch.statuses):
        lines.append(
            label(
                language,
                "- Evidence limits: incomplete or stale closed-bar coverage.",
                "- Giới hạn bằng chứng: nến đóng chưa đủ hoặc đã cũ.",
            )
        )
        return lines
    limits = {
        "timeframe_conflict": (
            "timeframes point in different directions",
            "các khung chỉ hướng khác nhau",
        ),
        "neutral_bias": ("the daily trend is neutral", "xu hướng ngày trung tính"),
        "missing_setup": ("the 4h setup is unconfirmed", "thiết lập 4h chưa xác nhận"),
        "missing_trigger": ("the 1h trigger is unconfirmed", "tín hiệu 1h chưa xác nhận"),
    }
    limit = next((limits[reason] for reason in watch.reasons if reason in limits), None)
    evidence = label(
        language, "Finalized candles support the checks", "Nến đã đóng hỗ trợ đối chiếu"
    )
    qualifier = (
        label(language, *limit) if limit else label(language, "not a forecast", "không phải dự báo")
    )
    lines.append(f"- {label(language, 'Evidence', 'Bằng chứng')}: {evidence}; {qualifier}.")
    if FuturesSummaryFacts(watch, None).watch_setup_review_point == "next_4h_close":
        lines.append(
            label(
                language,
                "- Technical next check: reassess setup at the next 4h close.",
                "- Kiểm tra kỹ thuật tiếp theo: đánh giá lại thiết lập khi nến 4h kế tiếp đóng.",
            )
        )
    close = watch.latest_closes[2]
    close_display = compact_price(close, language) if close is not None else str(close)
    lines.append(
        label(
            language,
            f"- Latest finalized 1h close: {close_display} USDT.",
            f"- Giá đóng nến 1h mới nhất: {close_display} USDT.",
        )
    )
    directions = {
        "short:close_below_prior_20_low": ("below", "dưới"),
        "long:close_above_prior_20_high": ("above", "trên"),
    }
    for condition in watch.conditions:
        if condition.interval != "1h" or condition.name not in directions:
            continue
        direction = label(language, *directions[condition.name])
        threshold = compact_price(condition.threshold, language)
        result = (
            label(language, "met", "đạt")
            if condition.met
            else label(language, "not met", "chưa đạt")
        )
        lines.append(
            label(
                language,
                f"- Verified 1h check: close {direction} {threshold} USDT ({result}).",
                f"- Mốc 1h đã kiểm chứng: đóng {direction} {threshold} USDT ({result}).",
            )
        )
    return lines
