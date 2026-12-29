from dataclasses import dataclass
from datetime import datetime
from decimal import Context, Decimal, localcontext
from itertools import pairwise
from typing import Literal

from .crypto_watch_diagnostics import ema
from .crypto_watch_models import DURATIONS, FRESHNESS, WatchCandle

Trend = Literal["uptrend", "pullback", "downtrend", "recovery", "range", "unavailable"]
Volatility = Literal["low", "normal", "high", "unavailable"]


@dataclass(frozen=True, slots=True)
class Regime:
    trend: Trend = "unavailable"
    volatility: Volatility = "unavailable"

    def groups(self) -> tuple[str, ...]:
        return (
            "all",
            f"joint:{self.trend}/{self.volatility}",
            f"trend:{self.trend}",
            f"volatility:{self.volatility}",
        )


def _trend(close: Decimal, fast: Decimal, slow: Decimal) -> Trend:
    if abs(fast - slow) <= Decimal("0.01") * slow:
        return "range"
    if fast > slow:
        return "uptrend" if close > fast else "pullback"
    return "downtrend" if close < fast else "recovery"


def _volatility(prior: list[Decimal], current: Decimal) -> Volatility:
    if current in prior:
        return "normal"
    below = sum(value < current for value in prior)
    return "low" if below <= 20 else "high" if below >= 40 else "normal"


def _classify(daily: tuple[WatchCandle, ...]) -> Regime:
    if len(daily) < 50 or any(
        b.open_time - a.open_time != DURATIONS["1d"] for a, b in pairwise(daily)
    ):
        return Regime()
    with localcontext(Context(prec=28)):
        closes = tuple(bar.close for bar in daily)
        trend = _trend(closes[-1], ema(closes, 20)[-1], ema(closes, 50)[-1])
        if len(daily) < 75:
            return Regime(trend)
        ranges = tuple(
            max(b.high - b.low, abs(b.high - a.close), abs(b.low - a.close))
            for a, b in pairwise(daily)
        )
        atr = sum(ranges[:14]) / Decimal(14)
        normalized = [atr / closes[14]]
        for true_range, close in zip(ranges[14:], closes[15:], strict=True):
            atr = (13 * atr + true_range) / 14
            normalized.append(atr / close)
        return Regime(trend, _volatility(normalized[-61:-1], normalized[-1]))


def classify_hour(
    daily: tuple[WatchCandle, ...], cutoff: datetime, cache: dict[datetime, Regime]
) -> Regime:
    """Within one immutable archive, each finalized daily end identifies one Watch prefix."""
    if not daily or cutoff - daily[-1].close_time > FRESHNESS["1d"]:
        return Regime()
    end = daily[-1].close_time
    if end not in cache:
        cache[end] = _classify(daily)
    return cache[end]
