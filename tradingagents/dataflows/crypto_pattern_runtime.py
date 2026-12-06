"""Classic evidence from already finalized public streams; no fetching or trading actions."""

import hashlib
import json
import re
from dataclasses import dataclass, replace
from datetime import date, datetime
from importlib.resources import files

import numpy as np

from .crypto_chart_models import CHART_DETECTOR_VERSION
from .crypto_chart_runtime import evaluate_charts
from .crypto_double_turn import DoubleTurnInput
from .crypto_models import Asset, ContextContractError, SourceFailure
from .crypto_pattern_catalog_v2 import load_pattern_catalog_v2
from .crypto_pattern_events import PatternEvidenceEvent
from .crypto_pattern_inputs import OHLCInputs, execute_talib
from .crypto_pattern_models import (
    BarState,
    CryptoPatternEvidence,
    PatternCatalogEvidence,
    PatternEvent,
    PatternProvenance,
    PatternScanCoverage,
    PatternScanError,
    PatternStreamEvidence,
    PatternStreamKey,
)
from .crypto_pattern_semantics import load_pattern_semantics
from .crypto_spot_models import CompletedDailyCandle, SpotPriceContext
from .crypto_watch_models import DURATIONS, WatchCandle, WatchSeries, WatchSnapshot


@dataclass(frozen=True, slots=True)
class ClosedPatternStream:
    key: PatternStreamKey
    candles: tuple[CompletedDailyCandle, ...] | tuple[WatchCandle, ...]
    observed_at: datetime
    endpoint: str
    failure: SourceFailure | None = None
    bar_state: BarState = "realtime_confirmed"


def evaluate_stream(stream: ClosedPatternStream) -> PatternStreamEvidence:
    """Isolate dependency failures per detector, retaining successful sibling evidence."""
    catalog = load_pattern_catalog_v2()
    entries = tuple(row for row in catalog.entries if row.implementation == "talib")
    semantics = load_pattern_semantics()
    by_function = semantics.by_function
    required = 160
    candles = stream.candles
    if any(stream.observed_at < candle.close_time for candle in candles):
        raise ContextContractError(field="pattern observation before close")
    canonical = json.dumps(
        json.loads(
            files(__package__)
            .joinpath("catalogs/classic-crypto-v2.json")
            .read_text(encoding="utf-8")
        ),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    provenance = PatternProvenance(
        endpoint=stream.endpoint,
        retrieved_at=stream.observed_at,
        runner_version="classic-finalized-v4",
        dependency_version=catalog.package_version,
        catalog_digest="sha256:" + hashlib.sha256(canonical).hexdigest(),
        semantics_registry_version=semantics.version,
        semantics_registry_digest="sha256:" + semantics.digest,
        chart_detector_version=CHART_DETECTOR_VERSION,
    )
    status = "ok"
    events: list[PatternEvidenceEvent] = []
    errors: list[PatternScanError] = []
    absent: list[str] = []
    coverage = None
    chart_coverage = None
    if stream.failure is not None or not candles:
        status = "unavailable"
    elif any(
        right.open_time - left.open_time != DURATIONS[stream.key.timeframe]
        for left, right in zip(candles[:-1], candles[1:], strict=True)
    ):
        status = "missing_bars"
    elif len(candles) < required:
        status = "insufficient_history"
    else:
        inputs = OHLCInputs(
            *(
                np.array([float(getattr(c, field)) for c in candles], dtype=np.float64)
                for field in ("open", "high", "low", "close")
            )
        )
        for entry in entries:
            try:
                raw = execute_talib(entry, inputs)
            except Exception as exc:
                # Only the dependency boundary is isolated; never retain exception messages.
                error_type = re.sub(r"[^A-Za-z0-9_]", "_", type(exc).__name__)[:128]
                if not error_type or not error_type[0].isascii() or not error_type[0].isalpha():
                    error_type = "DetectorError"
                errors.append(PatternScanError(pattern_id=entry.id, error_type=error_type))
                continue
            if raw == 0:
                absent.append(entry.id)
                continue
            signal = candles[-1].close_time
            reviewed = by_function[entry.function_name]
            events.append(
                PatternEvent(
                    **stream.key.model_dump(),
                    pattern_id=entry.id,
                    direction=("bullish" if raw > 0 else "bearish")
                    if reviewed.directional_semantics == "directional"
                    else None,
                    output_encoding=reviewed.output_encoding,
                    directional_semantics=reviewed.directional_semantics,
                    raw_signal=raw,
                    signal_at=signal,
                    confirmation_at=signal,
                    observable_at=stream.observed_at,
                )
            )
        coverage = PatternScanCoverage.model_validate(
            {
                "detected": tuple(event.pattern_id for event in events),
                "scanned_absent": tuple(absent),
                "error": tuple(errors),
            },
            context={"scanner_ids": tuple(entry.id for entry in entries)},
        )
        chart_events, chart_coverage = evaluate_charts(
            DoubleTurnInput(stream.key.timeframe, candles, candles[-1].close_time),
            stream.key,
            stream.observed_at,
        )
        events.extend(chart_events)
        if errors or chart_coverage.error:
            status = "execution_error"
    return PatternStreamEvidence(
        **stream.key.model_dump(),
        status=status,
        bar_state=stream.bar_state,
        provenance=provenance,
        bar_count=len(candles),
        required_bars=required,
        first_bar_at=candles[0].close_time if candles else None,
        last_bar_at=candles[-1].close_time if candles else None,
        events=tuple(events),
        failure=stream.failure,
        scan_coverage=coverage,
        chart_coverage=chart_coverage,
    )


def spot_stream(context: SpotPriceContext, observed_at: datetime) -> ClosedPatternStream:
    return ClosedPatternStream(
        PatternStreamKey(asset=context.asset, market="spot", timeframe="1d"),
        context.daily_candles,
        observed_at,
        "/api/v3/klines",
        context.daily_failure,
        "historical_confirmed" if context.analysis_date is not None else "realtime_confirmed",
    )


def watch_stream(asset: Asset, series: WatchSeries, observed_at: datetime) -> ClosedPatternStream:
    return ClosedPatternStream(
        PatternStreamKey(asset=asset, market="perpetual", timeframe=series.interval),
        series.candles,
        observed_at,
        "/fapi/v1/klines",
        series.failure,
    )


def classic_pattern_evidence(
    spot: SpotPriceContext,
    watch: WatchSnapshot | None,
    observed_at: datetime,
    *,
    run_date: date,
) -> CryptoPatternEvidence:
    """Use supplied retrieval time for Spot and snapshot observation time for perpetual."""
    streams = [spot_stream(spot, observed_at)]
    if watch is not None:
        if watch.asset != spot.asset:
            raise ContextContractError(field="pattern watch asset")
        streams.extend(
            watch_stream(watch.asset, series, watch.observable_at or observed_at)
            for series in watch.series
        )
    bar_state: BarState = (
        "historical_confirmed" if spot.analysis_date is not None else "realtime_confirmed"
    )
    return CryptoPatternEvidence(
        asset=spot.asset,
        run_date=run_date,
        analysis_date=spot.analysis_date,
        catalog=PatternCatalogEvidence(),
        streams=tuple(evaluate_stream(replace(stream, bar_state=bar_state)) for stream in streams),
    )
