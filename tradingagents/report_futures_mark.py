"""Report-only comparison of a later same-contract mark with frozen 1h boundaries."""

from datetime import UTC, date
from decimal import Decimal, localcontext

from tradingagents.dataflows.crypto_live_models import LiveCryptoContext
from tradingagents.dataflows.crypto_models import Metric
from tradingagents.dataflows.crypto_watch_models import WatchSnapshot
from tradingagents.dataflows.futures_live_mark import premium_index_evidence
from tradingagents.report_language import ReportLanguage, label


def current_mark(
    context: LiveCryptoContext, snapshot: WatchSnapshot, run_date: date
) -> Metric | None:
    """Accept only recorded current-run premiumIndex evidence, not a Watch input."""
    premium = premium_index_evidence(context, snapshot, run_date)
    return premium.mark.metric if premium is not None and premium.mark is not None else None


def price_distance(first: Decimal, second: Decimal) -> str:
    with localcontext() as context:
        context.prec = max(len(first.as_tuple().digits), len(second.as_tuple().digits)) + abs(
            first.adjusted() - second.adjusted()
        )
        return format((first - second).copy_abs(), "f")


def price_side(price: Decimal, level: Decimal, language: ReportLanguage) -> str:
    if price < level:
        return label(language, "below", "dưới")
    if price > level:
        return label(language, "above", "trên")
    return label(language, "equal to", "bằng")


def mark_display_price(value: Decimal) -> Decimal:
    whole, _, fraction = format(value, "f").partition(".")
    return Decimal(f"{whole}.{fraction.rstrip('0').ljust(2, '0')}")


def compact_price(value: Decimal, language: ReportLanguage) -> str:
    """Localize a display value without rounding a nonzero amount to zero."""
    text = f"{value:,.2f}"
    if value and text in {"0.00", "-0.00"}:
        text = f"{mark_display_price(value):f}"
    return label(language, text, text.translate(str.maketrans(",.", ".,")))


def render_mark_comparison(
    mark: Metric | None,
    boundaries: tuple[Decimal, Decimal],
    language: ReportLanguage,
    *,
    frozen_levels: bool = False,
) -> list[str]:
    heading = (
        label(language, "Later mark vs old levels", "Mark sau nến đóng so với mốc cũ")
        if frozen_levels
        else label(language, "Later mark", "Mark sau nến đóng")
    )
    if mark is None or mark.value is None or mark.observed_at is None:
        return [f"- {heading}: {label(language, 'unavailable', 'chưa có dữ liệu')}."]
    price = mark_display_price(mark.value)
    timestamp = mark.observed_at.astimezone(UTC).isoformat()
    comparisons = []
    for level, reference in zip(
        boundaries,
        (label(language, "support", "hỗ trợ"), label(language, "resistance", "kháng cự")),
        strict=True,
    ):
        relation = price_side(price, level, language)
        high, low = max(price, level), min(price, level)
        comparisons.append(
            f"{relation} {reference} {level:f} ({high:f} − {low:f} = {price_distance(price, level)} USDT)"
        )
    return [
        f"- {heading}: {price:f} USDT (Binance USD-M {mark.coverage}, /fapi/v1/premiumIndex; {timestamp} UTC); "
        + "; ".join(comparisons)
        + ". "
        + label(
            language,
            "Mark price, not last trade price; no candle confirmation or retest/entry verdict.",
            "Giá mark, không phải giá khớp lệnh gần nhất; chưa có xác nhận bằng nến đóng hay kết luận retest/vào lệnh.",
        )
    ]
