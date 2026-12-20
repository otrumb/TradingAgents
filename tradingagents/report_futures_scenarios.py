from datetime import UTC
from decimal import localcontext

from tradingagents.dataflows.crypto_models import Metric
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.report_futures_mark import price_distance as _distance, render_mark_comparison
from tradingagents.report_language import ReportLanguage, label


def render_wait_scenarios(
    snapshot: WatchSnapshot,
    watch: WatchDecision,
    language: ReportLanguage,
    *,
    mark: Metric | None = None,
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
    lines.extend(render_mark_comparison(mark, (lower, upper), language))
    inside = lower < latest.close < upper
    both = latest.high >= upper and latest.low <= lower
    observations = {}
    for short, level, anchor in ((True, upper, latest.high), (False, lower, latest.low)):
        touched = anchor >= level if short else anchor <= level
        extreme = (
            label(language, "candle high", "đỉnh nến")
            if short
            else label(language, "candle low", "đáy nến")
        )
        if both:
            check = label(language, "both touched — ambiguous", "chạm cả hai biên — mơ hồ")
        elif touched:
            check = (
                label(
                    language,
                    "touched this side and closed back inside",
                    "chạm biên này và đóng lại bên trong",
                )
                if inside
                else label(
                    language,
                    "touched this side; close has not returned inside",
                    "đã chạm biên này; giá đóng cửa chưa trở lại bên trong",
                )
            )
        else:
            check = (
                label(language, "resistance not touched", "Chưa chạm cản")
                if short
                else label(language, "support not touched", "Chưa chạm hỗ trợ")
            )
        check += f" — {extreme} {anchor:f}"
        if not touched:
            gap = (
                label(language, "gap from high", "còn cách")
                if short
                else label(language, "gap from low", "còn cách")
            )
            check += f"; {gap} {_distance(anchor, level)}"
        check += f"; {label(language, 'close', 'đóng cửa')} {latest.close:f}"
        observations[short] = check
        if not inside:
            reference = (
                label(language, "resistance", "kháng cự")
                if short
                else label(language, "support", "hỗ trợ")
            )
            lines.append(f"  - 1h {reference} {level:f}: {check}.")
    if inside:
        lines.append(
            "- "
            + label(
                language,
                "Range reactions — research only; nearest reference first (not a fixed order). "
                "Lower support is not a Short entry; upper resistance is not a Long entry. "
                "Only the latest finalized 1h candle is checked; earlier reactions and retests "
                "are not tracked. No validated signal or assumed fill.",
                "Phản ứng tại biên — chỉ nghiên cứu; mốc gần nhất trước (không phải thứ tự lệnh). "
                "Hỗ trợ dưới không phải điểm vào Short; kháng cự trên không phải điểm vào Long. "
                "Chỉ kiểm tra nến 1h đã đóng mới nhất; không theo dõi phản ứng trước hay retest. "
                "Không phải tín hiệu đã kiểm chứng, không giả định khớp lệnh.",
            )
        )
        for side, direction, level in sorted(
            (("Short", "short", upper), ("Long", "long", lower)),
            key=lambda item: abs(item[2] - latest.close),
        ):
            short = direction == "short"
            touched = latest.high >= level if short else latest.low <= level
            anchor = latest.high if short else latest.low
            favorable = anchor > level if short else anchor < level
            reference = (
                label(language, "resistance", "kháng cự")
                if short
                else label(language, "support", "hỗ trợ")
            )
            with localcontext() as context:
                context.prec = max(
                    28, len(latest.close.as_tuple().digits) + len(level.as_tuple().digits)
                )
                percent = abs(level - latest.close) / latest.close * 100
            lines.append(
                f"  - {side} reaction / {reference}: {level:f}; {distance_label}: "
                f"{_distance(latest.close, level)} (≈{percent:.4f}%); "
                f"1d {watch.bias} ({watch.statuses[0]}), 4h {watch.setup} ({watch.statuses[1]})."
            )
            backdrop = (
                label(language, "aligned", "cùng chiều")
                if watch.bias == watch.setup == direction
                and all(s == "ok" for s in watch.statuses[:2])
                else label(
                    language,
                    "1d/4h not both aligned with this side",
                    "1d/4h chưa cùng xác nhận chiều này",
                )
            )
            lines.append(
                f"    - {backdrop}; {label(language, 'Latest finalized 1h check', 'Kiểm tra nến 1h đã đóng mới nhất')}: {observations[short]}."
            )
            if touched and not both and favorable:
                extreme = (
                    label(language, "rejection candle high", "đỉnh nến từ chối")
                    if short
                    else label(language, "bounce candle low", "đáy nến bật lại")
                )
                risk = f"{anchor:f} ({extreme})"
            else:
                risk = label(
                    language,
                    "no distinct extreme beyond this level",
                    "chưa có cực trị riêng ngoài biên này",
                )
            lines.append(
                "    - "
                + label(language, "Hypothetical risk anchor", "Mốc rủi ro giả định")
                + f": {risk}; "
                + label(
                    language,
                    "not a stop or actual entry.",
                    "không phải dừng lỗ hay điểm vào thực tế.",
                )
            )
            relation = ">" if short else "<"
            lines.append(
                "    - "
                + label(
                    language,
                    f"Only after an unambiguous reaction: watch a retest near {level:f} "
                    "from inside the range; the reaction must hold. Skip if price runs away. "
                    f"Drop this scenario if 1h closes {relation} {level:f} and a retest holds outside.",
                    f"Sau phản ứng rõ ràng, theo dõi giá kiểm tra lại gần {level:f} từ trong biên; "
                    "chỉ cân nhắc nếu vùng vẫn giữ. Không đuổi giá nếu không quay lại. "
                    f"Bỏ kịch bản nếu nến 1h đóng {relation} {level:f} rồi giữ được phía ngoài khi kiểm tra lại.",
                )
            )
    lines.append(
        "- "
        + label(
            language,
            "Structural breakout checks, not entries. Breakout prices are the exact rolling high/low of the prior 20 finalized 1h candles, "
            "excluding the reference candle. They are conditional planning prices, not next opens. "
            "A gap or touch does not imply a fill; no entry execution, stop, 2R target, or leverage.",
            "Kiểm tra cấu trúc phá vỡ, không phải điểm vào. Mức phá vỡ lấy đúng đỉnh/đáy cuốn chiếu của 20 nến 1h đã đóng trước nến tham chiếu. "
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
    return lines
