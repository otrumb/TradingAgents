"""Immutable pattern evidence contracts; no detector or candle-history dependency."""

from datetime import date
from typing import Annotated, Final, Literal, Self, assert_never

from pydantic import Field, StrictInt, ValidationInfo, model_validator

from .crypto_derivatives_models import Timestamp
from .crypto_models import Asset, ContextContractError, FrozenModel, Source, SourceFailure
from .crypto_pattern_coverage import (
    PatternCatalogEvidence as PatternCatalogEvidence,
    PatternScanCoverage as PatternScanCoverage,
    PatternScanError as PatternScanError,
    ScannerId,
)

PATTERN_SCHEMA_VERSION: Final = "3"
PATTERN_CATALOG_VERSION: Final = "classic-crypto-v2"
BarState = Literal["historical_confirmed", "realtime_confirmed"]
StreamStatus = Literal[
    "ok", "unavailable", "insufficient_history", "missing_bars", "execution_error"
]
Count = Annotated[StrictInt, Field(ge=0)]
Identifier = Annotated[str, Field(min_length=1)]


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


class PatternEvent(PatternStreamKey):
    pattern_id: ScannerId
    status: Literal["confirmed"] = "confirmed"
    direction: Literal["bullish", "bearish"]
    raw_signal: StrictInt
    confirmation_at: Timestamp
    signal_at: Timestamp
    observable_at: Timestamp

    @property
    def dedupe_key(self) -> tuple:
        return (
            self.asset,
            self.market,
            self.timeframe,
            self.pattern_id,
            self.signal_at,
        )

    @model_validator(mode="after")
    def consistent_event(self, info: ValidationInfo) -> Self:
        if self.raw_signal == 0 or self.direction != (
            "bullish" if self.raw_signal > 0 else "bearish"
        ):
            raise ContextContractError(field="pattern signed raw signal/direction")
        if self.confirmation_at != self.signal_at:
            raise ContextContractError(field="pattern confirmation order")
        if self.signal_at > self.observable_at:
            raise ContextContractError(field="pattern observable before signal")
        if (
            info.context is not None
            and "scanner_ids" in info.context
            and self.pattern_id not in info.context["scanner_ids"]
        ):
            raise ContextContractError(field="pattern scanner ID")
        return self


class PatternProvenance(FrozenModel):
    source: Source = "binance"
    endpoint: Identifier
    retrieved_at: Timestamp
    runner_version: Identifier
    dependency_version: Identifier
    catalog_digest: Identifier


class PatternStreamEvidence(PatternStreamKey):
    status: StreamStatus
    bar_state: BarState
    provenance: PatternProvenance
    bar_count: Count
    required_bars: Annotated[StrictInt, Field(gt=0)]
    first_bar_at: Timestamp | None = None
    last_bar_at: Timestamp | None = None
    events: tuple[PatternEvent, ...] = ()
    failure: SourceFailure | None = None
    scan_coverage: PatternScanCoverage | None = None

    @model_validator(mode="after")
    def consistent_stream(self) -> Self:
        if self.bar_count == 0:
            if self.first_bar_at is not None or self.last_bar_at is not None:
                raise ContextContractError(field="empty pattern bar bounds")
        elif (
            self.first_bar_at is None
            or self.last_bar_at is None
            or not (self.first_bar_at <= self.last_bar_at <= self.provenance.retrieved_at)
        ):
            raise ContextContractError(field="pattern bar bounds")
        match self.status:
            case "ok":
                if self.bar_count < self.required_bars or self.failure is not None:
                    raise ContextContractError(field="pattern ok bars/failure")
                if self.scan_coverage is None or self.scan_coverage.error:
                    raise ContextContractError(field="pattern ok coverage")
            case "missing_bars" | "insufficient_history":
                if self.events or self.failure is not None:
                    raise ContextContractError(field="pattern missing bars")
                if self.status == "insufficient_history" and self.bar_count >= self.required_bars:
                    raise ContextContractError(field="pattern insufficient history")
            case "unavailable":
                if self.events:
                    raise ContextContractError(field="pattern failed evidence")
            case "execution_error":
                if self.scan_coverage is None or not self.scan_coverage.error:
                    raise ContextContractError(field="pattern detector errors")
            case unreachable:
                assert_never(unreachable)
        if self.status in {"unavailable", "missing_bars", "insufficient_history"} and (
            self.scan_coverage is not None
        ):
            raise ContextContractError(field="pattern unscanned coverage")
        if self.scan_coverage is not None and set(self.scan_coverage.detected) != {
            event.pattern_id for event in self.events
        }:
            raise ContextContractError(field="pattern detected events/coverage")
        if len({event.dedupe_key for event in self.events}) != len(self.events):
            raise ContextContractError(field="duplicate pattern event")
        for event in self.events:
            if (event.asset, event.market, event.timeframe) != (
                self.asset,
                self.market,
                self.timeframe,
            ):
                raise ContextContractError(field="pattern event stream")
            if (
                self.last_bar_at is None
                or self.first_bar_at is None
                or event.signal_at < self.first_bar_at
                or event.signal_at > self.last_bar_at
                or event.observable_at > self.provenance.retrieved_at
            ):
                raise ContextContractError(field="pattern event observation bounds")
        return self


class PatternStreamSummary(PatternStreamKey):
    status: StreamStatus
    bar_state: BarState
    provenance: PatternProvenance
    bar_count: Count
    required_bars: Annotated[StrictInt, Field(gt=0)]
    first_bar_at: Timestamp | None
    last_bar_at: Timestamp | None
    event_count: Count
    latest_events: tuple[PatternEvent, ...]
    failure: SourceFailure | None
    scan_coverage: PatternScanCoverage | None = None

    @model_validator(mode="after")
    def consistent_summary(self, info: ValidationInfo) -> Self:
        if self.event_count < len(self.latest_events):
            raise ContextContractError(field="pattern summary event count")
        PatternStreamEvidence.model_validate(
            self.model_dump(exclude={"event_count", "latest_events"})
            | {"events": self.latest_events},
            context=info.context,
        )
        return self


class PatternRunIdentity(FrozenModel):
    schema_version: Literal["3"] = PATTERN_SCHEMA_VERSION
    asset: Asset
    run_date: date = Field(strict=True)
    analysis_date: date | None = None

    @model_validator(mode="after")
    def consistent_run_date(self) -> Self:
        if self.analysis_date is not None and self.analysis_date != self.run_date:
            raise ContextContractError(field="pattern analysis/run date")
        return self

    def validate_run_streams(
        self, streams: tuple[PatternStreamEvidence | PatternStreamSummary, ...]
    ) -> None:
        keys = tuple((row.market, row.timeframe) for row in streams)
        if len(set(keys)) != len(keys):
            raise ContextContractError(field="duplicate pattern stream")
        if any(row.asset != self.asset for row in streams):
            raise ContextContractError(field="pattern evidence asset")
        if self.analysis_date is not None and any(
            row.last_bar_at is not None and row.last_bar_at.date() > self.analysis_date
            for row in streams
        ):
            raise ContextContractError(field="pattern analysis date")
        expected_state = (
            "realtime_confirmed" if self.analysis_date is None else "historical_confirmed"
        )
        if any(row.bar_state != expected_state for row in streams):
            raise ContextContractError(field="pattern run bar state")


class CryptoPatternSummary(PatternRunIdentity):
    catalog: PatternCatalogEvidence
    streams: tuple[PatternStreamSummary, ...]

    @model_validator(mode="after")
    def consistent_streams(self) -> Self:
        self.validate_run_streams(self.streams)
        return self


class CryptoPatternEvidence(PatternRunIdentity):
    catalog: PatternCatalogEvidence
    streams: tuple[PatternStreamEvidence, ...]

    @model_validator(mode="after")
    def consistent_streams(self) -> Self:
        self.validate_run_streams(self.streams)
        return self

    def summary(self) -> CryptoPatternSummary:
        """Keep latest event per pattern, plus counts and source provenance."""
        streams = []
        for row in self.streams:
            latest: dict[str, PatternEvent] = {}
            for event in sorted(
                row.events, key=lambda event: (event.signal_at, event.observable_at)
            ):
                latest[event.pattern_id] = event
            streams.append(
                PatternStreamSummary(
                    **row.model_dump(exclude={"events"}),
                    event_count=len(row.events),
                    latest_events=tuple(latest[key] for key in sorted(latest)),
                )
            )
        return CryptoPatternSummary(
            schema_version=self.schema_version,
            asset=self.asset,
            run_date=self.run_date,
            analysis_date=self.analysis_date,
            catalog=self.catalog,
            streams=tuple(streams),
        )
