from datetime import UTC
from decimal import Decimal, localcontext

from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.report_language import ReportLanguage, label


def _distance(first: Decimal, second: Decimal) -> str:
    with localcontext() as context:
        context.prec = max(len(first.as_tuple().digits), len(second.as_tuple().digits)) + abs(
            first.adjusted() - second.adjusted()
        )
        return format((first - second).copy_abs(), "f")


def render_wait_scenarios(
    snapshot: WatchSnapshot, watch: WatchDecision, language: ReportLanguage
) -> list[str]:
    """Render both sides after report validation has matched Watch to its snapshot."""
    lines = [
        "",
        label(
            language,
            "#### Long / Short price scenarios — reference only",
            "#### Kịch bản giá Long / Short — chỉ tham khảo",
        ),
    ]
    unavailable = label(language, "unavailable", "chưa có dữ liệu")
    cutoff = watch.cutoff.astimezone(UTC).isoformat() if watch.cutoff is not None else unavailable
    lines.append(
        f"- {snapshot.symbol} · Binance {snapshot.market} ({snapshot.source}); "
        + label(language, f"Watch cutoff: {cutoff}.", f"Mốc chốt dữ liệu Watch: {cutoff}.")
    )
    lines.append(
        "- "
        + label(
            language,
            "Futures Watch remains WAIT. See 1d bias and 4h setup above.",
            "Futures Watch vẫn là WAIT. Xem thiên hướng 1d và thiết lập 4h ở trên.",
        )
    )
    if watch.statuses[2] != "ok":
        lines.append(
            "- "
            + label(
                language, "Long / Short prices and 1h triggers", "Giá và tín hiệu 1h Long / Short"
            )
            + f": {unavailable} (1h: {watch.statuses[2]})."
        )
        return lines

    # An ok status guarantees >=21 bars in Watch's trimmed suffix. Snapshot
    # validation already requires every finalized close to be strictly before cutoff.
    prior = snapshot.series[2].candles[-21:-1]
    latest = snapshot.series[2].candles[-1]
    upper = max(c.high for c in prior)
    lower = min(c.low for c in prior)
    four = snapshot.series[1].candles[-20:] if watch.statuses[1] == "ok" else ()
    distance_label = label(language, "distance from close", "khoảng cách từ giá đóng cửa")
    room_label = label(language, "room from breakout level", "khoảng giá từ mức phá vỡ")
    label_4h = label(language, "4h reference", "Mốc tham chiếu 4h")
    lines.append(
        "- "
        + label(language, "Reference 1h close", "Giá đóng cửa 1h tham chiếu")
        + f": {latest.close:f} ({latest.close_time.astimezone(UTC).isoformat()})."
    )
    lines.append(
        "- "
        + label(
            language,
            "Breakout prices are the exact rolling high/low of the prior 20 finalized 1h candles, "
            "excluding the reference candle. They are conditional planning prices, not next opens. "
            "A gap or touch does not imply a fill; no entry execution, stop, 2R target, or leverage.",
            "Mức phá vỡ lấy đúng đỉnh/đáy cuốn chiếu của 20 nến 1h đã đóng trước nến tham chiếu. "
            "Đây là giá lập kịch bản có điều kiện, không phải giá mở cửa kế tiếp. "
            "Nhảy giá hoặc chạm mức không đồng nghĩa với khớp lệnh; không vào lệnh, không đặt dừng lỗ, "
            "không có mục tiêu 2R hay đòn bẩy.",
        )
    )
    if not watch.conditions:
        lines.append(
            "- "
            + label(
                language,
                "Watch did not evaluate its trigger; the statuses below are 1h price checks only.",
                "Watch chưa đánh giá tín hiệu; trạng thái bên dưới chỉ đối chiếu giá 1h.",
            )
        )
    else:
        lines.append(
            "- "
            + label(
                language,
                "Current 1h Watch trigger status by side:",
                "Trạng thái tín hiệu Watch 1h từng chiều:",
            )
        )
    for side, level, cross, back in (
        ("Long", upper, ">", "<="),
        ("Short", lower, "<", ">="),
    ):
        condition = next(
            (
                c
                for c in watch.conditions
                if c.interval == "1h" and c.name.startswith(side.lower() + ":")
            ),
            None,
        )
        if condition is not None:
            level, cross, met = condition.threshold, condition.comparison, condition.met
        else:
            met = latest.close > level if side == "Long" else latest.close < level
        status = label(language, "met", "đã đạt") if met else label(language, "not met", "chưa đạt")
        lines.append(
            f"- {side} — "
            + label(language, "1h close", "giá đóng cửa 1h")
            + f" {cross} {level:f} ({status}); {distance_label}: {_distance(latest.close, level)}; "
            + label(
                language,
                "failed-breakout reference: later 1h close",
                "mốc phá vỡ thất bại: giá đóng cửa 1h sau đó",
            )
            + f" {back} {level:f}."
        )
        if side == "Long":
            target = min(
                (c for c in reversed(four) if c.high > level), key=lambda c: c.high, default=None
            )
        else:
            target = max(
                (c for c in reversed(four) if c.low < level), key=lambda c: c.low, default=None
            )
        if target is not None:
            price = target.high if side == "Long" else target.low
            extreme = (
                label(language, "nearest higher 4h high", "đỉnh 4h cao hơn gần nhất")
                if side == "Long"
                else label(language, "nearest lower 4h low", "đáy 4h thấp hơn gần nhất")
            )
            closed = label(language, "closed", "đóng lúc")
            lines.append(
                f"  - {label_4h}: {price:f} ({extreme}; {closed} "
                f"{target.close_time.astimezone(UTC).isoformat()}); "
                f"{distance_label}: {_distance(latest.close, price)}; "
                f"{room_label}: {_distance(price, level)}."
            )
        else:
            reason = (
                label(
                    language, "no strictly favorable extreme", "không có đỉnh/đáy vượt mức phá vỡ"
                )
                if watch.statuses[1] == "ok"
                else f"4h: {watch.statuses[1]}"
            )
            lines.append(f"  - {label_4h}: {unavailable}; {room_label}: {unavailable} ({reason}).")
    lines.append(
        "- "
        + label(
            language,
            "Failed-breakout references apply only after a breakout, using the same frozen level "
            "shown here. This is a hypothetical check, not an observed failure, Watch rule, or stop. "
            "A 4h reference is shown only when the last 20 finalized 4h candles in healthy Watch data "
            "contain an extreme strictly beyond that side's breakout price.",
            "Chỉ xét phá vỡ thất bại sau khi đã phá vỡ, giữ nguyên mức giá ghi ở đây. "
            "Đây là kiểm tra giả định, không phải sự kiện đã quan sát, quy tắc Watch hay mức dừng lỗ. "
            "Chỉ hiển thị mốc 4h nếu 20 nến 4h đã đóng gần nhất trong dữ liệu Watch đủ chuẩn "
            "có đỉnh hoặc đáy vượt hẳn mức phá vỡ của chiều đó.",
        )
    )
    if lower < latest.close < upper:
        lines.append(
            "- "
            + label(
                language,
                "Range/retest observations — research only, separate from breakout scenarios. "
                "Close is inside the prior range. These are hypothetical areas to observe, "
                "not signals or entry fills; no bounce or rejection has been established, "
                "and no new Watch rule is implied.",
                "Quan sát biên vùng giá/kiểm tra lại — chỉ nghiên cứu, tách biệt kịch bản phá vỡ. "
                "Giá đóng cửa nằm trong vùng trước đó. Đây là vùng giả định để quan sát, "
                "không phải tín hiệu hay giá khớp lệnh; chưa xác nhận bật lại hoặc bị từ chối giá, "
                "không bổ sung quy tắc Watch.",
            )
        )
        for side, direction, level, observation in (
            (
                "Long",
                "long",
                lower,
                label(language, "Pullback observation", "Quan sát nhịp hồi về đáy"),
            ),
            (
                "Short",
                "short",
                upper,
                label(language, "Rebound observation", "Quan sát nhịp hồi lên đỉnh"),
            ),
        ):
            countertrend = (
                "; " + label(language, "countertrend vs 1d", "ngược chiều 1d")
                if watch.bias != "neutral" and watch.bias != direction
                else ""
            )
            lines.append(
                f"  - {side}: {observation} {level:f}; "
                f"{distance_label}: {_distance(latest.close, level)}{countertrend}."
            )
    return lines
