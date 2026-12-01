"""ETHBTC seven-day baseline from finalized daily evidence only."""

from datetime import timedelta
from decimal import Decimal, localcontext

from .crypto_relative_models import (
    RelativeBaseline,
    RelativeBaselineSignal,
    RelativePriceContext,
    RelativePriceRequest,
)
from .crypto_spot import collect_spot_prices


def collect_relative_prices(request: RelativePriceRequest) -> RelativePriceContext:
    return collect_spot_prices(request)


def calculate_relative_baseline(evidence: RelativePriceContext) -> RelativeBaseline:
    candles = evidence.daily_candles
    if len(candles) < 50:
        return RelativeBaseline(
            signal=RelativeBaselineSignal.UNAVAILABLE,
            evidence=evidence,
            unavailable_reason="insufficient_history",
        )
    if any(
        right.open_time - left.open_time != timedelta(days=1)
        for left, right in zip(candles, candles[1:], strict=False)
    ):
        return RelativeBaseline(
            signal=RelativeBaselineSignal.UNAVAILABLE,
            evidence=evidence,
            unavailable_reason="noncontiguous_history",
        )
    with localcontext() as context:
        context.prec = 28
        closes = tuple(c.close for c in candles)
        ema20 = _ema(closes, 20)
        ema50 = _ema(closes, 50)
        momentum = closes[-1] / closes[-8] - Decimal(1)
    signal = RelativeBaselineSignal.NEUTRAL
    if ema20 > ema50 and momentum > 0:
        signal = RelativeBaselineSignal.ETH_OUTPERFORM
    if ema20 < ema50 and momentum < 0:
        signal = RelativeBaselineSignal.BTC_OUTPERFORM
    return RelativeBaseline(
        signal=signal, evidence=evidence, ema20=ema20, ema50=ema50, momentum_7d=momentum
    )


def _ema(closes: tuple[Decimal, ...], period: int) -> Decimal:
    value = sum(closes[:period], Decimal(0)) / Decimal(period)
    alpha = Decimal(2) / Decimal(period + 1)
    for close in closes[period:]:
        value += alpha * (close - value)
    return value
