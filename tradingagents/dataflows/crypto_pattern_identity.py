from typing import Literal, Self

from pydantic import model_validator

from .crypto_models import Asset, ContextContractError, FrozenModel


class PatternStreamKey(FrozenModel):
    asset: Asset
    market: Literal["spot", "perpetual"]
    timeframe: Literal["1d", "4h", "1h"]

    @model_validator(mode="after")
    def supported_stream(self) -> Self:
        if (self.market, self.timeframe) not in {
            ("spot", "1d"),
            ("perpetual", "1d"),
            ("perpetual", "4h"),
            ("perpetual", "1h"),
        }:
            raise ContextContractError(field="pattern market/timeframe")
        return self
