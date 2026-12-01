"""Frozen Binance ETHBTC evidence, independent of USDT asset mapping."""

from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Literal, Self

from pydantic import Field, StrictStr, model_validator

from .crypto_models import ContextContractError, FrozenModel, SourceFailure
from .crypto_spot_models import BinanceSpotObservation, FinalizedDailyCandle, PositivePrice


class RelativePriceRequest(FrozenModel):
    symbol: Literal["ETHBTC"] = "ETHBTC"
    analysis_date: date | None = None
    timeout_seconds: float = Field(default=10, gt=0, le=60)


class RelativeDailyCandle(FinalizedDailyCandle):
    asset: Literal["ETH"] = "ETH"
    symbol: Literal["ETHBTC"] = "ETHBTC"
    quote_currency: Literal["BTC"] = "BTC"


class RelativeIntradayPrice(BinanceSpotObservation):
    asset: Literal["ETH"] = "ETH"
    symbol: Literal["ETHBTC"] = "ETHBTC"
    quote_currency: Literal["BTC"] = "BTC"
    endpoint: Literal["/api/v3/ticker/price"] = "/api/v3/ticker/price"
    data_source: Literal["Memory"] = "Memory"
    finality: Literal["intraday_not_daily_close"] = "intraday_not_daily_close"
    price: PositivePrice
    observed_at: None = None


class RelativeTickerPrice(FrozenModel):
    symbol: Literal["ETHBTC"]
    price: StrictStr


class RelativePriceContext(FrozenModel):
    symbol: Literal["ETHBTC"] = "ETHBTC"
    semantics: Literal["current_run_only", "historical_finalized"] = "current_run_only"
    analysis_date: date | None = None
    daily_candles: tuple[RelativeDailyCandle, ...] = ()
    intraday: RelativeIntradayPrice | None = None
    daily_failure: SourceFailure | None = None
    intraday_failure: SourceFailure | None = None

    @model_validator(mode="after")
    def consistent_evidence(self) -> Self:
        expected = "current_run_only" if self.analysis_date is None else "historical_finalized"
        if self.semantics != expected:
            raise ContextContractError(field="relative analysis scope")
        if self.analysis_date is not None and (
            self.intraday is not None or self.intraday_failure is not None
        ):
            raise ContextContractError(field="historical intraday evidence")
        if any(c.analysis_date != self.analysis_date for c in self.daily_candles):
            raise ContextContractError(field="relative daily analysis scope")
        if self.daily_failure is not None and self.daily_candles:
            raise ContextContractError(field="daily failure with evidence")
        if self.intraday_failure is not None and self.intraday is not None:
            raise ContextContractError(field="intraday failure with evidence")
        if not self.daily_candles and self.daily_failure is None:
            raise ContextContractError(field="missing daily failure")
        if self.analysis_date is None and self.intraday is None and self.intraday_failure is None:
            raise ContextContractError(field="missing intraday failure")
        times = tuple(c.open_time for c in self.daily_candles)
        if times != tuple(sorted(set(times))):
            raise ContextContractError(field="daily chronological unique history")
        if len({(c.cutoff, c.server_time) for c in self.daily_candles}) > 1:
            raise ContextContractError(field="mixed daily cutoff")
        if (
            self.daily_candles
            and self.intraday is not None
            and self.intraday.server_time != self.daily_candles[-1].server_time
        ):
            raise ContextContractError(field="mixed server clock")
        return self


class RelativeBaselineSignal(StrEnum):
    ETH_OUTPERFORM = "ETH_OUTPERFORM"
    BTC_OUTPERFORM = "BTC_OUTPERFORM"
    NEUTRAL = "NEUTRAL"
    UNAVAILABLE = "UNAVAILABLE"


class RelativeBaseline(FrozenModel):
    symbol: Literal["ETHBTC"] = "ETHBTC"
    horizon_days: Literal[7] = 7
    signal: RelativeBaselineSignal
    evidence: RelativePriceContext
    ema20: PositivePrice | None = None
    ema50: PositivePrice | None = None
    momentum_7d: Decimal | None = None
    unavailable_reason: Literal["insufficient_history", "noncontiguous_history"] | None = None
