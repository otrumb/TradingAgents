"""Capability and scanner partition contracts validated against the runtime catalog."""

from typing import Annotated, Literal, Self

from pydantic import Field, StrictInt, model_validator

from .crypto_models import ContextContractError, FrozenModel

ScannerId = Annotated[str, Field(pattern=r"^candles\.[A-Za-z][A-Za-z0-9_]*$")]
Identifier = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z][A-Za-z0-9_]*$")]


class PatternScanError(FrozenModel):
    pattern_id: ScannerId
    error_type: Identifier


class PatternCatalogEvidence(FrozenModel):
    catalog_version: Literal["classic-crypto-v2"] = "classic-crypto-v2"
    total_count: Annotated[StrictInt, Field(ge=136, le=136)] = 136
    scannable_count: Annotated[StrictInt, Field(ge=61, le=61)] = 61
    catalog_only_count: Annotated[StrictInt, Field(ge=75, le=75)] = 75


class PatternScanCoverage(FrozenModel):
    """Exact scan outcomes partition the authoritative 61 TA-Lib scanner IDs."""

    detected: tuple[ScannerId, ...] = ()
    scanned_absent: tuple[ScannerId, ...] = ()
    error: tuple[PatternScanError, ...] = ()

    @model_validator(mode="after")
    def exact_partition(self) -> Self:
        # Keep passive schema-v2 reporting independent of the detector dependency.
        from .crypto_pattern_catalog_v2 import load_pattern_catalog_v2

        groups = (self.detected, self.scanned_absent, tuple(row.pattern_id for row in self.error))
        ids = tuple(item for group in groups for item in group)
        if any(group != tuple(sorted(set(group))) for group in groups):
            raise ContextContractError(field="pattern coverage sorted unique IDs")
        if len(ids) != 61 or len(set(ids)) != 61:
            raise ContextContractError(field="pattern coverage disjoint partition of 61")
        expected = {
            entry.id
            for entry in load_pattern_catalog_v2().entries
            if entry.implementation == "talib"
        }
        if set(ids) != expected:
            raise ContextContractError(field="pattern coverage scanner IDs")
        return self
