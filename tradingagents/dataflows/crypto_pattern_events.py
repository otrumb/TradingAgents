"""Schema-v4 event identity and reviewed TA-Lib semantics."""

from typing import Annotated, Literal, Self, assert_never

from pydantic import Field, StrictInt, ValidationInfo, model_validator

from .crypto_chart_models import ChartPatternEvent
from .crypto_derivatives_models import Timestamp
from .crypto_models import ContextContractError
from .crypto_pattern_coverage import ScannerId
from .crypto_pattern_identity import PatternStreamKey
from .crypto_pattern_semantics import DirectionalSemantics, OutputEncoding, load_pattern_semantics


class PatternEvent(PatternStreamKey):
    """Exact TA-Lib output; only reviewed directional semantics interpret sign."""

    event_type: Literal["talib"] = "talib"
    pattern_id: ScannerId
    status: Literal["confirmed"] = "confirmed"
    output_encoding: OutputEncoding
    directional_semantics: DirectionalSemantics
    direction: Literal["bullish", "bearish"] | None
    raw_signal: StrictInt
    confirmation_at: Timestamp
    signal_at: Timestamp
    observable_at: Timestamp

    @property
    def dedupe_key(self) -> tuple:
        return self.asset, self.market, self.timeframe, self.pattern_id, self.signal_at

    @model_validator(mode="after")
    def consistent_event(self, info: ValidationInfo) -> Self:
        registry = load_pattern_semantics()
        semantics = registry.by_function.get(self.pattern_id.removeprefix("candles."))
        if semantics is None:
            raise ContextContractError(field="pattern scanner ID")
        if (self.output_encoding, self.directional_semantics) != (
            semantics.output_encoding,
            semantics.directional_semantics,
        ):
            raise ContextContractError(field="pattern reviewed semantics")
        if self.raw_signal == 0:
            raise ContextContractError(field="pattern signed raw signal/direction")
        match self.directional_semantics:
            case "directional":
                if self.direction != ("bullish" if self.raw_signal > 0 else "bearish"):
                    raise ContextContractError(field="pattern signed raw signal/direction")
            case "non_directional" | "context_dependent":
                if self.direction is not None:
                    raise ContextContractError(field="pattern non-directional direction")
            case unreachable:
                assert_never(unreachable)
        if self.confirmation_at != self.signal_at:
            raise ContextContractError(field="pattern confirmation order")
        if self.signal_at > self.observable_at:
            raise ContextContractError(field="pattern observable before signal")
        if (
            info.context is not None
            and "scanner_ids" in info.context
            and (self.pattern_id not in info.context["scanner_ids"])
        ):
            raise ContextContractError(field="pattern scanner ID")
        return self


PatternEvidenceEvent = Annotated[
    PatternEvent | ChartPatternEvent, Field(discriminator="event_type")
]
