"""Report-only comparison of a later same-contract mark with frozen 1h boundaries."""

from datetime import UTC, date
from decimal import Decimal, localcontext

from tradingagents.dataflows.crypto_context import endpoints
from tradingagents.dataflows.crypto_models import CryptoContext, Metric
from tradingagents.dataflows.crypto_watch_models import WatchSnapshot
from tradingagents.report_language import ReportLanguage, label


def current_mark(context: CryptoContext, snapshot: WatchSnapshot, run_date: date) -> Metric | None:
    """Accept only recorded current-run premiumIndex evidence, not a Watch input."""
    if (
        context.asset != snapshot.asset
        or snapshot.as_of is not None
        or snapshot.server_time is None
        or snapshot.server_time.astimezone(UTC).date() != run_date
        or not snapshot.series[2].candles
    ):
        return None
    latest = snapshot.series[2].candles[-1]
    endpoint = f"{snapshot.source}/fapi/v1/premiumIndex?symbol={snapshot.symbol}"
    matches = [row for row in context.snapshots if row.endpoint == endpoint]
    if len(matches) != 1:
        return None
    row = matches[0]
    if (
        row.source != "binance"
        or row.venue != "Binance USD-M Futures"
        or row.coverage != snapshot.symbol
        or row.failure is not None
        or row.fetched_at.astimezone(UTC).date() != run_date
    ):
        return None
    marks = [metric for metric in row.metrics if metric.name == "mark_price"]
    if len(marks) != 1:
        return None
    mark = marks[0]
    policy = next(
        (spec for spec in endpoints(context.asset, row.fetched_at) if spec.url == endpoint), None
    )
    if (
        policy is None
        or mark.coverage != snapshot.symbol
        or mark.unit != "USDT"
        or mark.value is None
        or mark.value <= 0
        or mark.observed_at is None
        or mark.observed_at.astimezone(UTC).date() != run_date
        or mark.observed_at <= latest.close_time
        or mark.freshness(row.fetched_at, policy.max_age) != "fresh"
    ):
        return None
    return mark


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
