"""Live-only clock provenance; frozen replay models retain host-time semantics."""

from datetime import timedelta
from typing import Final

from pydantic import AwareDatetime, ConfigDict, Field

from .crypto_models import (
    Asset,
    CryptoContext,
    CryptoContextSummary,
    FrozenModel,
    Metric,
    SourceSnapshot,
)
from .crypto_spot_models import SpotPriceContext

BINANCE_PREMIUM_INDEX: Final = "https://fapi.binance.com/fapi/v1/premiumIndex"
PREMIUM_CLOCK_LIMIT: Final = timedelta(seconds=2)


class LiveSourceSnapshot(SourceSnapshot):
    model_config = ConfigDict(from_attributes=True)

    premium_index_server_time: AwareDatetime | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def is_binance_premium_index(self) -> bool:
        return (
            self.source == "binance"
            and self.venue == "Binance USD-M Futures"
            and self.endpoint == f"{BINANCE_PREMIUM_INDEX}?symbol={self.coverage}"
            and self.failure is None
        )

    def freshness_reference(self, metric: Metric) -> AwareDatetime:
        """Use recorded same-venue clock evidence only for this contract's premium metrics."""
        clock = self.premium_index_server_time
        if (
            clock is not None
            and self.is_binance_premium_index
            and timedelta(0) < clock - self.fetched_at <= PREMIUM_CLOCK_LIMIT
            and metric.coverage == self.coverage
            and metric.name in {"mark_price", "index_price", "last_funding_rate"}
        ):
            return clock
        return self.fetched_at


class LiveCryptoContext(CryptoContext):
    snapshots: tuple[LiveSourceSnapshot, ...]

    def summary(self) -> CryptoContextSummary:
        from .crypto_context import endpoints

        summary = super().summary()
        sources = list(summary.sources)
        for index, row in enumerate(self.snapshots):
            if row.premium_index_server_time is None or not row.is_binance_premium_index:
                continue
            policy = next(
                (
                    spec
                    for spec in endpoints(self.asset, row.fetched_at)
                    if spec.url == row.endpoint
                ),
                None,
            )
            if policy is None:
                continue
            source = sources[index]
            sources[index] = source.model_copy(
                update={
                    "metrics": tuple(
                        metric.model_copy(
                            update={"quality": metric.freshness(reference, policy.max_age)}
                        )
                        if metric.value is not None
                        and (reference := row.freshness_reference(metric)) != row.fetched_at
                        else metric
                        for metric in source.metrics
                    )
                }
            )
        return summary.model_copy(update={"sources": tuple(sources)})


class LiveCryptoAnalystContext(LiveCryptoContext):
    spot_prices: SpotPriceContext


class BinanceAdvisorContext(FrozenModel):
    asset: Asset
    snapshots: tuple[LiveSourceSnapshot, ...]
