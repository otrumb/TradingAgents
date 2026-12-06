"""Immutable pattern evidence contracts; no detector or candle-history dependency."""

from datetime import date
from typing import Annotated, Final, Literal, Self, assert_never

from pydantic import Field, StrictInt, ValidationInfo, model_validator

from .crypto_chart_models import ChartPatternEvent, ChartScanCoverage, validate_chart_lifecycles
from .crypto_derivatives_models import Timestamp
from .crypto_models import Asset, ContextContractError, FrozenModel, Source, SourceFailure
from .crypto_pattern_coverage import (
    PatternCatalogEvidence as PatternCatalogEvidence,
    PatternScanCoverage as PatternScanCoverage,
    PatternScanError as PatternScanError,
)
from .crypto_pattern_events import PatternEvent as PatternEvent, PatternEvidenceEvent
from .crypto_pattern_identity import PatternStreamKey as PatternStreamKey

PATTERN_SCHEMA_VERSION: Final = "4"
PATTERN_CATALOG_VERSION: Final = "classic-crypto-v2"
BarState = Literal["historical_confirmed", "realtime_confirmed"]
StreamStatus = Literal[
    "ok", "unavailable", "insufficient_history", "missing_bars", "execution_error"
]
Count = Annotated[StrictInt, Field(ge=0)]
Identifier = Annotated[str, Field(min_length=1)]


class PatternProvenance(FrozenModel):
    source: Source = "binance"
    endpoint: Identifier
    retrieved_at: Timestamp
    runner_version: Identifier
    dependency_version: Identifier
    catalog_digest: Identifier
    semantics_registry_version: Identifier
    semantics_registry_digest: Identifier
    chart_detector_version: Identifier


class PatternStreamEvidence(PatternStreamKey):
    status: StreamStatus
    bar_state: BarState
    provenance: PatternProvenance
    bar_count: Count
    required_bars: Annotated[StrictInt, Field(gt=0)]
    first_bar_at: Timestamp | None = None
    last_bar_at: Timestamp | None = None
    events: tuple[PatternEvidenceEvent, ...] = ()
    failure: SourceFailure | None = None
    scan_coverage: PatternScanCoverage | None = None
    chart_coverage: ChartScanCoverage | None = None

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
                if (
                    self.scan_coverage is None
                    or self.scan_coverage.error
                    or self.chart_coverage is None
                    or self.chart_coverage.error
                ):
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
                if (
                    self.scan_coverage is None
                    or self.chart_coverage is None
                    or not (self.scan_coverage.error or self.chart_coverage.error)
                ):
                    raise ContextContractError(field="pattern detector errors")
            case unreachable:
                assert_never(unreachable)
        if self.status in {"unavailable", "missing_bars", "insufficient_history"} and (
            self.scan_coverage is not None or self.chart_coverage is not None
        ):
            raise ContextContractError(field="pattern unscanned coverage")
        if self.scan_coverage is not None and set(self.scan_coverage.detected) != {
            event.pattern_id for event in self.events if event.event_type == "talib"
        }:
            raise ContextContractError(field="pattern detected events/coverage")
        if self.chart_coverage is not None and set(self.chart_coverage.detected) != {
            event.pattern_id for event in self.events if event.event_type == "chart"
        }:
            raise ContextContractError(field="chart detected events/coverage")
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
            if event.event_type == "chart" and (
                event.first_at < self.first_bar_at or event.second_index >= self.bar_count
            ):
                raise ContextContractError(field="chart anchor stream bounds")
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
    latest_events: tuple[PatternEvidenceEvent, ...]
    failure: SourceFailure | None
    scan_coverage: PatternScanCoverage | None = None
    chart_coverage: ChartScanCoverage | None = None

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
    schema_version: Literal["4"] = PATTERN_SCHEMA_VERSION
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
        for stream in self.streams:
            validate_chart_lifecycles(
                tuple(event for event in stream.events if event.event_type == "chart")
            )
        return self

    def summary(self) -> CryptoPatternSummary:
        """Keep latest event per pattern, plus counts and source provenance."""
        streams = []
        for row in self.streams:
            latest: dict[str, PatternEvidenceEvent] = {}
            candidates: dict[tuple, ChartPatternEvent] = {}
            for event in sorted(
                row.events, key=lambda event: (event.signal_at, event.observable_at)
            ):
                match event.event_type:
                    case "talib":
                        latest[event.pattern_id] = event
                    case "chart":
                        candidates[event.candidate_key] = event
                    case unreachable:
                        assert_never(unreachable)
            for event in sorted(
                candidates.values(),
                key=lambda event: (
                    event.formed_at,
                    event.second_at,
                    event.first_at,
                    event.pattern_id,
                ),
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
