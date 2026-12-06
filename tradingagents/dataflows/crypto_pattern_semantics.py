"""Reviewed TA-Lib sign semantics; no raw output conversion or detector execution.

Only bull_bear_sign permits directional interpretation. Color and presence signs
do not establish direction; context-dependent patterns need separate evidence.
Raw integers (including confirmation magnitudes) remain detector-owned.
"""

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from .crypto_pattern_catalog_v2 import load_pattern_catalog_v2

OutputEncoding = Literal["bull_bear_sign", "color_sign", "boolean_presence"]
DirectionalSemantics = Literal["directional", "non_directional", "context_dependent"]
SemanticsRow = tuple[str, OutputEncoding, DirectionalSemantics]
SEMANTICS_VERSION: Final = "talib-candlestick-semantics-v1"
SEMANTICS_ROWS: Final[tuple[SemanticsRow, ...]] = (
    ("CDL2CROWS", "bull_bear_sign", "directional"),
    ("CDL3BLACKCROWS", "bull_bear_sign", "directional"),
    ("CDL3INSIDE", "bull_bear_sign", "directional"),
    ("CDL3LINESTRIKE", "bull_bear_sign", "directional"),
    ("CDL3OUTSIDE", "bull_bear_sign", "directional"),
    ("CDL3STARSINSOUTH", "bull_bear_sign", "directional"),
    ("CDL3WHITESOLDIERS", "bull_bear_sign", "directional"),
    ("CDLABANDONEDBABY", "bull_bear_sign", "directional"),
    ("CDLADVANCEBLOCK", "bull_bear_sign", "directional"),
    ("CDLBELTHOLD", "bull_bear_sign", "directional"),
    ("CDLBREAKAWAY", "bull_bear_sign", "directional"),
    ("CDLCLOSINGMARUBOZU", "bull_bear_sign", "directional"),
    ("CDLCONCEALBABYSWALL", "bull_bear_sign", "directional"),
    ("CDLCOUNTERATTACK", "bull_bear_sign", "directional"),
    ("CDLDARKCLOUDCOVER", "bull_bear_sign", "directional"),
    ("CDLDOJI", "boolean_presence", "non_directional"),
    ("CDLDOJISTAR", "bull_bear_sign", "directional"),
    ("CDLDRAGONFLYDOJI", "boolean_presence", "context_dependent"),
    ("CDLENGULFING", "bull_bear_sign", "directional"),
    ("CDLEVENINGDOJISTAR", "bull_bear_sign", "directional"),
    ("CDLEVENINGSTAR", "bull_bear_sign", "directional"),
    ("CDLGAPSIDESIDEWHITE", "bull_bear_sign", "directional"),
    ("CDLGRAVESTONEDOJI", "boolean_presence", "context_dependent"),
    ("CDLHAMMER", "bull_bear_sign", "directional"),
    ("CDLHANGINGMAN", "bull_bear_sign", "directional"),
    ("CDLHARAMI", "bull_bear_sign", "directional"),
    ("CDLHARAMICROSS", "bull_bear_sign", "directional"),
    ("CDLHIGHWAVE", "color_sign", "non_directional"),
    ("CDLHIKKAKE", "bull_bear_sign", "directional"),
    ("CDLHIKKAKEMOD", "bull_bear_sign", "directional"),
    ("CDLHOMINGPIGEON", "bull_bear_sign", "directional"),
    ("CDLIDENTICAL3CROWS", "bull_bear_sign", "directional"),
    ("CDLINNECK", "bull_bear_sign", "directional"),
    ("CDLINVERTEDHAMMER", "bull_bear_sign", "directional"),
    ("CDLKICKING", "bull_bear_sign", "directional"),
    ("CDLKICKINGBYLENGTH", "bull_bear_sign", "directional"),
    ("CDLLADDERBOTTOM", "bull_bear_sign", "directional"),
    ("CDLLONGLEGGEDDOJI", "boolean_presence", "non_directional"),
    ("CDLLONGLINE", "bull_bear_sign", "directional"),
    ("CDLMARUBOZU", "bull_bear_sign", "directional"),
    ("CDLMATCHINGLOW", "bull_bear_sign", "directional"),
    ("CDLMATHOLD", "bull_bear_sign", "directional"),
    ("CDLMORNINGDOJISTAR", "bull_bear_sign", "directional"),
    ("CDLMORNINGSTAR", "bull_bear_sign", "directional"),
    ("CDLONNECK", "bull_bear_sign", "directional"),
    ("CDLPIERCING", "bull_bear_sign", "directional"),
    ("CDLRICKSHAWMAN", "boolean_presence", "non_directional"),
    ("CDLRISEFALL3METHODS", "bull_bear_sign", "directional"),
    ("CDLSEPARATINGLINES", "bull_bear_sign", "directional"),
    ("CDLSHOOTINGSTAR", "bull_bear_sign", "directional"),
    ("CDLSHORTLINE", "color_sign", "non_directional"),
    ("CDLSPINNINGTOP", "color_sign", "non_directional"),
    ("CDLSTALLEDPATTERN", "bull_bear_sign", "directional"),
    ("CDLSTICKSANDWICH", "bull_bear_sign", "directional"),
    ("CDLTAKURI", "boolean_presence", "context_dependent"),
    ("CDLTASUKIGAP", "bull_bear_sign", "directional"),
    ("CDLTHRUSTING", "bull_bear_sign", "directional"),
    ("CDLTRISTAR", "bull_bear_sign", "directional"),
    ("CDLUNIQUE3RIVER", "bull_bear_sign", "directional"),
    ("CDLUPSIDEGAP2CROWS", "bull_bear_sign", "directional"),
    ("CDLXSIDEGAP3METHODS", "bull_bear_sign", "directional"),
)


class PatternSemanticsError(ValueError):
    def __init__(self, field: str) -> None:
        self.field = field
        super().__init__(f"Invalid TA-Lib candlestick semantics: {field}")


class PatternSemantics(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    id: str
    function_name: str
    output_encoding: OutputEncoding
    directional_semantics: DirectionalSemantics

    @model_validator(mode="after")
    def validate_semantics(self) -> Self:
        """Reject identity drift and unsafe encoding/direction combinations."""
        if self.id != f"candles.{self.function_name}":
            raise PatternSemanticsError("entry identity")
        if (self.output_encoding, self.directional_semantics) not in (
            ("bull_bear_sign", "directional"),
            ("color_sign", "non_directional"),
            ("boolean_presence", "non_directional"),
            ("boolean_presence", "context_dependent"),
        ):
            raise PatternSemanticsError("encoding/direction combination")
        return self


class PatternSemanticsRegistry(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    version: Literal["talib-candlestick-semantics-v1"] = SEMANTICS_VERSION
    package_version: Literal["0.8.4"] = "0.8.4"
    entries: tuple[PatternSemantics, ...]

    @model_validator(mode="after")
    def validate_coverage(self) -> Self:
        """Fail closed against installed package and current executable catalog."""
        catalog = load_pattern_catalog_v2()
        functions = {row.function_name for row in self.entries}
        if len(self.entries) != 61 or len(functions) != 61:
            raise PatternSemanticsError("61 unique functions required")
        if {(row.id, row.function_name) for row in self.entries} != {
            (row.id, row.function_name) for row in catalog.entries if row.implementation == "talib"
        }:
            raise PatternSemanticsError("executable catalog coverage")
        if Counter((row.output_encoding, row.directional_semantics) for row in self.entries) != {
            ("bull_bear_sign", "directional"): 52,
            ("color_sign", "non_directional"): 3,
            ("boolean_presence", "non_directional"): 3,
            ("boolean_presence", "context_dependent"): 3,
        }:
            raise PatternSemanticsError("classification counts")
        return self

    @property
    def by_function(self) -> Mapping[str, PatternSemantics]:
        """Read-only exact lookup; unknown functions raise KeyError."""
        return MappingProxyType({row.function_name: row for row in self.entries})

    @property
    def digest(self) -> str:
        """SHA-256 of versioned canonical JSON, independent of input row order."""
        payload = self.model_dump()
        payload["entries"] = [
            row.model_dump() for row in sorted(self.entries, key=lambda row: row.function_name)
        ]
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


def load_pattern_semantics() -> PatternSemanticsRegistry:
    """Load every reviewed row; never infer semantics from names or raw signs."""
    return PatternSemanticsRegistry(
        entries=tuple(
            PatternSemantics(
                id=f"candles.{name}",
                function_name=name,
                output_encoding=encoding,
                directional_semantics=direction,
            )
            for name, encoding, direction in SEMANTICS_ROWS
        )
    )
