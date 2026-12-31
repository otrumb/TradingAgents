"""Bounded projections of completed run evidence. No report prose or external reads."""

from collections.abc import Mapping
from datetime import UTC, date, timedelta
from decimal import Decimal, DecimalException
from typing import Final, Literal

from pydantic import AwareDatetime, Field, ValidationError

from .crypto_derivatives_features import FUNDING_MAX_AGE, OI_MAX_AGE, with_features
from .crypto_derivatives_models import DerivativesHistory
from .crypto_live_models import BINANCE_PREMIUM_INDEX, BinanceAdvisorContext, LiveCryptoContext
from .crypto_models import FrozenModel
from .crypto_relative_models import RelativePriceContext
from .crypto_watch_models import Interval, WatchDecision, WatchSnapshot
from .futures_live_mark import live_reference, premium_index_evidence


class ClosedBar(FrozenModel):
    interval: Interval
    close_time: AwareDatetime
    high: Decimal
    low: Decimal
    close: Decimal
    volume: Decimal
    change_from_previous_close_pct: Decimal
    range_over_close_pct: Decimal
    previous_volume: Decimal
    seven_bar_high: Decimal
    seven_bar_low: Decimal


class Observation(FrozenModel):
    name: str
    value: Decimal
    unit: str
    observed_at: AwareDatetime
    collected_at: AwareDatetime
    observed_start: AwareDatetime | None = None
    premium_index_server_time: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class PriceReference(FrozenModel):
    source: Literal["binance_usdm_mark", "binance_usdm_closed_bar"]
    value_usdt: Decimal
    observed_at: AwareDatetime
    premium_index_server_time: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class AdvisorEvidence(FrozenModel):
    closed_perpetual_bars: tuple[ClosedBar, ...] = ()
    binance_usdm_context: tuple[Observation, ...] = ()
    ethbtc_spot_context: tuple[Observation, ...] = ()
    price_reference: PriceReference | None = None


def _price_reference(
    bars: list[ClosedBar], observations: list[Observation]
) -> PriceReference | None:
    for row in observations:
        if row.name == "mark_price":
            return PriceReference(
                source="binance_usdm_mark",
                value_usdt=row.value,
                observed_at=row.observed_at,
                premium_index_server_time=row.premium_index_server_time,
            )
    latest = max(reversed(bars), key=lambda bar: bar.close_time, default=None)
    if latest is None:
        return None
    return PriceReference(
        source="binance_usdm_closed_bar", value_usdt=latest.close, observed_at=latest.close_time
    )


_METRICS: Final = {
    "index_price": ("USDT", 2, "/fapi/v1/premiumIndex"),
    "last_funding_rate": ("fraction per funding interval", 2, "/fapi/v1/premiumIndex"),
    "open_interest": ("base asset", 2, "/fapi/v1/openInterest"),
    "long_short_account_ratio": ("ratio", 15, "/futures/data/globalLongShortAccountRatio"),
}


def binance_advisor_context(context: LiveCryptoContext) -> BinanceAdvisorContext:
    """Project candidates without deciding eligibility or hiding duplicate premium rows."""
    symbol = f"{context.asset}USDT"
    endpoint = f"{BINANCE_PREMIUM_INDEX}?symbol={symbol}"
    rows = []
    for row in context.snapshots:
        exact_premium = row.endpoint == endpoint
        metrics = ()
        if row.source == "binance" and row.coverage == symbol:
            path = row.endpoint.split("?")[0]
            metrics = tuple(
                metric
                for metric in row.metrics
                if (exact_premium and metric.name == "mark_price")
                or (
                    (spec := _METRICS.get(metric.name)) is not None
                    and path == f"https://fapi.binance.com{spec[2]}"
                )
            )
        # Match count includes failed, wrong-source and wrong-coverage rows at this exact URL.
        if exact_premium or metrics:
            rows.append(row.model_copy(update={"metrics": metrics, "unknowns": ()}))
    return BinanceAdvisorContext(asset=context.asset, snapshots=tuple(rows))


def _positioning(
    context: LiveCryptoContext | BinanceAdvisorContext,
    snapshot: WatchSnapshot,
    trade_date: str | None,
) -> tuple[Observation, ...]:
    if context.asset != snapshot.asset:
        return ()
    server_time = snapshot.server_time
    run_date = server_time.astimezone(UTC).date() if server_time is not None else None
    if trade_date is not None:
        try:
            run_date = date.fromisoformat(trade_date)
        except ValueError:
            run_date = None
    premium = premium_index_evidence(context, snapshot, run_date)
    result: dict[str, Observation] = {}
    for row in context.snapshots:
        reference = live_reference(snapshot.observable_at, row.fetched_at)
        if row.source != "binance" or row.coverage != snapshot.symbol or reference is None:
            continue
        mark = premium.mark if premium is not None and row is premium.row else None
        is_premium = premium is not None and row is premium.row
        for metric in row.metrics:
            if metric.observed_at is None or metric.value is None or metric.name in result:
                continue
            if metric.name == "mark_price":
                if mark is None or metric is not mark.metric:
                    continue
                verified_clock = mark.premium_index_server_time
            else:
                spec = _METRICS.get(metric.name)
                if spec is None:
                    continue
                unit, minutes, path = spec
                age = timedelta(minutes=minutes)
                collected_reference = row.freshness_reference(metric)
                if (
                    row.endpoint.split("?")[0] != f"https://fapi.binance.com{path}"
                    or (path == "/fapi/v1/premiumIndex" and not is_premium)
                    or metric.coverage != snapshot.symbol
                    or metric.unit != unit
                    or metric.freshness(collected_reference, age) != "fresh"
                    or metric.freshness(max(reference, collected_reference), age) != "fresh"
                    or (metric.name != "last_funding_rate" and metric.value < 0)
                    or (metric.name == "index_price" and not metric.value)
                ):
                    continue
                verified_clock = (
                    collected_reference if collected_reference != row.fetched_at else None
                )
            result[metric.name] = Observation(
                name=metric.name,
                value=metric.value,
                unit=metric.unit,
                observed_at=metric.observed_at,
                collected_at=row.fetched_at,
                premium_index_server_time=verified_clock,
            )
        if mark is not None:
            mark_observation = result["mark_price"]
            index = result.get("index_price")
            if index is not None and mark_observation.observed_at == index.observed_at:
                result["mark_index_basis_pct"] = Observation(
                    name="mark_index_basis_pct",
                    unit="percent",
                    value=(mark_observation.value / index.value - 1) * 100,
                    observed_at=mark_observation.observed_at,
                    collected_at=row.fetched_at,
                    premium_index_server_time=mark_observation.premium_index_server_time,
                )
    return tuple(result.values())


def _history(raw: str, watch: WatchDecision) -> tuple[Observation, ...]:
    history = DerivativesHistory.model_validate_json(raw)
    reference = live_reference(watch.observable_at, history.retrieved_at)
    if history.symbol != watch.symbol or reference is None:
        return ()
    result = []
    for feature in with_features(history).features:
        if (
            feature.status != "ok"
            or feature.value is None
            or len(feature.windows) != 1
            or feature.unit == "contracts"
        ):
            continue
        window = feature.windows[0]
        age = FUNDING_MAX_AGE if feature.unit == "rate" else OI_MAX_AGE
        if window.observed_end is not None and reference - window.observed_end <= age:
            result.append(
                Observation(
                    name=feature.name,
                    value=feature.value,
                    unit=feature.unit,
                    observed_start=window.observed_start,
                    observed_at=window.observed_end,
                    collected_at=history.retrieved_at,
                )
            )
    return tuple(result)


def _relative(raw: str, snapshot: WatchSnapshot, watch: WatchDecision) -> tuple[Observation, ...]:
    relative = RelativePriceContext.model_validate_json(raw)
    cutoff = watch.cutoff
    if (
        watch.asset not in {"ETH", "BTC"}
        or cutoff is None
        or not relative.daily_candles
        or (snapshot.as_of is None) != (relative.analysis_date is None)
    ):
        return ()
    latest = relative.daily_candles[-1]
    reference = (
        live_reference(watch.observable_at, latest.retrieved_at)
        if snapshot.as_of is None
        else cutoff
    )
    if (
        reference is None
        or not timedelta(0) < cutoff - latest.close_time <= timedelta(days=1)
        or not latest.close_time < latest.cutoff <= reference
        or not latest.close_time < latest.retrieved_at <= reference
        or (latest.server_time is not None and latest.server_time > reference)
    ):
        return ()
    return (
        Observation(
            name="ETHBTC_daily_change_pct",
            unit="percent",
            value=(latest.close / latest.open - 1) * 100,
            observed_start=latest.open_time,
            observed_at=latest.close_time,
            collected_at=latest.retrieved_at,
        ),
    )


def advisor_evidence(
    snapshot: WatchSnapshot, watch: WatchDecision, channels: Mapping[str, str]
) -> AdvisorEvidence:
    """Only live runs may use current snapshots. Bad sidecars fail independently."""
    bars = []
    for series, status in zip(snapshot.series, watch.statuses, strict=True):
        if status != "ok":
            continue
        recent = series.candles[-7:]
        previous, latest = recent[-2:]
        bars.append(
            ClosedBar(
                interval=series.interval,
                close_time=latest.close_time,
                high=latest.high,
                low=latest.low,
                close=latest.close,
                volume=latest.volume,
                previous_volume=previous.volume,
                seven_bar_high=max(candle.high for candle in recent),
                seven_bar_low=min(candle.low for candle in recent),
                change_from_previous_close_pct=(latest.close / previous.close - 1) * 100,
                range_over_close_pct=(latest.high - latest.low) / latest.close * 100,
            )
        )
    observations: list[Observation] = []
    relative: tuple[Observation, ...] = ()
    positioning_key = (
        "crypto_futures_advisor_context"
        if "crypto_futures_advisor_context" in channels
        else "crypto_context_data"
    )
    for key in (positioning_key, "crypto_derivatives_data"):
        raw = channels.get(key)
        if (
            snapshot.as_of is not None
            or not isinstance(raw, str)
            or not raw
            or len(raw) > 1_000_000
        ):
            continue
        try:
            if key == "crypto_derivatives_data":
                values = _history(raw, watch)
            elif snapshot.observable_at != watch.observable_at:
                continue
            else:
                context = (
                    BinanceAdvisorContext.model_validate_json(raw)
                    if key == "crypto_futures_advisor_context"
                    else LiveCryptoContext.model_validate_json(raw)
                )
                values = _positioning(context, snapshot, channels.get("trade_date"))
        except (ValidationError, DecimalException, OverflowError, TypeError):
            continue
        observations.extend(values)
    raw_relative = channels.get("crypto_relative_evidence", "")
    if raw_relative and len(raw_relative) <= 1_000_000:
        try:
            relative = _relative(raw_relative, snapshot, watch)
        except (ValidationError, DecimalException, OverflowError, TypeError):
            relative = ()
    return AdvisorEvidence(
        closed_perpetual_bars=tuple(bars),
        binance_usdm_context=tuple(observations),
        ethbtc_spot_context=relative,
        price_reference=_price_reference(bars, observations),
    )
