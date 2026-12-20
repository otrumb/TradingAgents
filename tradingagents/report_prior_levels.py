from datetime import UTC
from decimal import Decimal
from typing import Literal

from pydantic import AwareDatetime

from tradingagents.dataflows.crypto_models import FrozenModel
from tradingagents.dataflows.crypto_watch_models import DURATIONS, WatchCandle, WatchSnapshot


class OldBoundaryEvidence(FrozenModel):
    side: Literal["support", "resistance"]
    level: Decimal
    status: Literal["not_touched", "touched", "touched_returned", "two_boundaries_ambiguous"]
    touch_time: AwareDatetime | None = None
    touch_extreme: Decimal | None = None
    touch_close: Decimal | None = None
    return_time: AwareDatetime | None = None
    return_close: Decimal | None = None


class PriorLevelObservation(FrozenModel):
    status: Literal["available", "unavailable"]
    reason: Literal[
        "available",
        "missing_authenticated_watch",
        "missing_1h_history",
        "non_contiguous_1h_history",
        "contract_mismatch",
        "cutoff_not_strictly_earlier",
    ]
    source_cutoff: AwareDatetime | None = None
    source_window_start: AwareDatetime | None = None
    source_window_end: AwareDatetime | None = None
    observation_start: AwareDatetime | None = None
    observation_end: AwareDatetime | None = None
    support: OldBoundaryEvidence | None = None
    resistance: OldBoundaryEvidence | None = None
    retest_lifecycle: Literal["not_assessed"] = "not_assessed"


def observe_prior_levels(
    prior: WatchSnapshot | None, current: WatchSnapshot | None
) -> PriorLevelObservation:
    if prior is None or current is None:
        return PriorLevelObservation(status="unavailable", reason="missing_authenticated_watch")
    if (
        prior.symbol != current.symbol
        or prior.market != current.market
        or prior.source != current.source
    ):
        return PriorLevelObservation(status="unavailable", reason="contract_mismatch")
    if prior.cutoff is None or current.cutoff is None or prior.cutoff >= current.cutoff:
        return PriorLevelObservation(status="unavailable", reason="cutoff_not_strictly_earlier")
    prior_hourly = prior.series[2].candles
    current_hourly = current.series[2].candles
    if len(prior_hourly) < 21 or not current_hourly:
        return PriorLevelObservation(status="unavailable", reason="missing_1h_history")
    source = prior_hourly[-21:-1]
    reference = prior_hourly[-1]
    observations = tuple(c for c in current_hourly if c.open_time > reference.open_time)
    expected_start = reference.open_time + DURATIONS["1h"]
    if (
        not observations
        or observations[0].open_time != expected_start
        or any(
            current_bar.open_time != previous.open_time + DURATIONS["1h"]
            for previous, current_bar in zip(observations, observations[1:], strict=False)
        )
    ):
        return PriorLevelObservation(
            status="unavailable",
            reason="non_contiguous_1h_history",
            source_cutoff=prior.cutoff,
            source_window_start=source[0].open_time,
            source_window_end=source[-1].close_time,
        )
    lower = min(c.low for c in source)
    upper = max(c.high for c in source)
    return PriorLevelObservation(
        status="available",
        reason="available",
        source_cutoff=prior.cutoff,
        source_window_start=source[0].open_time,
        source_window_end=source[-1].close_time,
        observation_start=observations[0].open_time,
        observation_end=observations[-1].close_time,
        support=_boundary("support", lower, lower, upper, observations),
        resistance=_boundary("resistance", upper, lower, upper, observations),
    )


def _boundary(
    side: Literal["support", "resistance"],
    level: Decimal,
    lower: Decimal,
    upper: Decimal,
    observations: tuple[WatchCandle, ...],
) -> OldBoundaryEvidence:
    touched = next(
        (
            candle
            for candle in observations
            if (candle.low <= level if side == "support" else candle.high >= level)
        ),
        None,
    )
    if touched is None:
        return OldBoundaryEvidence(side=side, level=level, status="not_touched")
    if touched.low <= lower and touched.high >= upper:
        return OldBoundaryEvidence(
            side=side,
            level=level,
            status="two_boundaries_ambiguous",
            touch_time=touched.close_time.astimezone(UTC),
            touch_extreme=touched.low if side == "support" else touched.high,
            touch_close=touched.close,
        )
    returned = next(
        (
            candle
            for candle in observations
            if candle.open_time >= touched.open_time and lower < candle.close < upper
        ),
        None,
    )
    return OldBoundaryEvidence(
        side=side,
        level=level,
        status="touched_returned" if returned is not None else "touched",
        touch_time=touched.close_time.astimezone(UTC),
        touch_extreme=touched.low if side == "support" else touched.high,
        touch_close=touched.close,
        return_time=returned.close_time.astimezone(UTC) if returned is not None else None,
        return_close=returned.close if returned is not None else None,
    )
