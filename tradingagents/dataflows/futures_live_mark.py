"""Shared, read-free eligibility for a later Binance USD-M mark."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Final

from .crypto_context import endpoints
from .crypto_live_models import (
    BINANCE_PREMIUM_INDEX,
    BinanceAdvisorContext,
    LiveCryptoContext,
    LiveSourceSnapshot,
)
from .crypto_models import Metric
from .crypto_watch_models import WatchSnapshot

_RUN_WINDOW: Final = timedelta(minutes=15)


@dataclass(frozen=True, slots=True)
class EligibleLiveMark:
    metric: Metric
    premium_index_server_time: datetime | None


@dataclass(frozen=True, slots=True)
class PremiumIndexEvidence:
    row: LiveSourceSnapshot
    mark: EligibleLiveMark | None


def live_reference(anchor: datetime | None, collected: datetime) -> datetime | None:
    """Align to Watch using raw host receipt time, never the premium exchange clock."""
    if anchor is None or abs(collected - anchor) > _RUN_WINDOW:
        return None
    return max(anchor, collected)


def premium_index_evidence(
    context: LiveCryptoContext | BinanceAdvisorContext,
    snapshot: WatchSnapshot,
    run_date: date | None,
) -> PremiumIndexEvidence | None:
    if context.asset != snapshot.asset:
        return None
    endpoint = f"{BINANCE_PREMIUM_INDEX}?symbol={snapshot.symbol}"
    matches = [row for row in context.snapshots if row.endpoint == endpoint]
    if len(matches) != 1:
        return None
    row = matches[0]
    if row.coverage != snapshot.symbol or not row.is_binance_premium_index:
        return None
    return PremiumIndexEvidence(row=row, mark=_eligible_live_mark(row, snapshot, run_date))


def _eligible_live_mark(
    row: LiveSourceSnapshot, snapshot: WatchSnapshot, run_date: date | None
) -> EligibleLiveMark | None:
    """Check mark from the unique, identified premium row for this Watch snapshot."""
    server_time = snapshot.server_time
    hourly = snapshot.series[2].candles
    reference = live_reference(snapshot.observable_at, row.fetched_at)
    if (
        snapshot.as_of is not None
        or server_time is None
        or server_time.astimezone(UTC).date() != run_date
        or row.fetched_at.astimezone(UTC).date() != run_date
        or not hourly
        or reference is None
    ):
        return None
    marks = [metric for metric in row.metrics if metric.name == "mark_price"]
    if len(marks) != 1:
        return None
    mark = marks[0]
    policy = next(
        (spec for spec in endpoints(snapshot.asset, row.fetched_at) if spec.url == row.endpoint),
        None,
    )
    collected_reference = row.freshness_reference(mark)
    if (
        policy is None
        or mark.coverage != snapshot.symbol
        or mark.unit != "USDT"
        or mark.value is None
        or mark.value <= 0
        or mark.observed_at is None
        or mark.observed_at.astimezone(UTC).date() != run_date
        or mark.observed_at <= hourly[-1].close_time
        or mark.freshness(collected_reference, policy.max_age) != "fresh"
        or mark.freshness(max(reference, collected_reference), policy.max_age) != "fresh"
    ):
        return None
    return EligibleLiveMark(
        metric=mark,
        premium_index_server_time=collected_reference
        if collected_reference != row.fetched_at
        else None,
    )
