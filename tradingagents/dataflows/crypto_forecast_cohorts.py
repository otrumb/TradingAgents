"""Pure per-symbol comparisons of frozen entry worth on matured forecasts."""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Context, Decimal, localcontext
from typing import Literal, assert_never

from .crypto_entry_worth import EntryWorthAssessment
from .crypto_forecast_models import EntryAssessment, ForecastScore, FuturesForecast
from .crypto_forecast_scoring import aggregate_forecasts
from .crypto_models import ContextContractError


@dataclass(frozen=True, slots=True)
class CohortRow:
    """Persisted facts only; entry_worth must have been frozen before outcomes."""

    symbol: str
    forecast: FuturesForecast | None = None
    entry: EntryAssessment | None = None
    entry_worth: EntryWorthAssessment | None = None
    outcome: ForecastScore | None = None

    def __post_init__(self) -> None:
        if self.forecast is None:
            if self.entry is not None or self.entry_worth is not None or self.outcome is not None:
                raise ContextContractError(field="cohort missing forecast")
            return
        if (
            self.forecast.decision.symbol != self.symbol
            or (self.entry is not None and self.entry.expected_open != self.forecast.expected_entry)
            or (
                self.entry_worth is not None
                and (
                    self.entry_worth.forecast != self.forecast
                    or self.entry_worth.entry != self.entry
                )
            )
            or (
                self.outcome is not None
                and (
                    self.outcome.forecast != self.forecast
                    or (self.entry is not None and self.outcome.entry != self.entry)
                )
            )
        ):
            raise ContextContractError(field="cohort persisted identity")


@dataclass(frozen=True, slots=True)
class CohortCoverage:
    """Exclusive exclusion counts plus eligible and selected parent coverage."""

    total_count: int
    missing_forecast_count: int
    wait_count: int
    missing_entry_count: int
    invalid_entry_count: int
    unfrozen_count: int
    pending_count: int
    eligible_count: int
    excluded_overlap_count: int
    selected_count: int


@dataclass(frozen=True, slots=True)
class CohortMetrics:
    sample: int
    stopped_count: int
    min_sample: int
    status: Literal["sufficient", "insufficient"]
    stopped_fraction: Decimal | None = None
    horizon_mean_net_return: Decimal | None = None
    horizon_net_win_fraction: Decimal | None = None
    strategy_mean_net_return: Decimal | None = None
    strategy_net_win_fraction: Decimal | None = None


@dataclass(frozen=True, slots=True)
class CohortComparison:
    symbol: str
    coverage: CohortCoverage
    selected: tuple[ForecastScore, ...]
    all_ready: CohortMetrics
    worthwhile: CohortMetrics


def _metrics(scores: tuple[ForecastScore, ...], min_sample: int) -> CohortMetrics:
    """Keep counts below threshold; both post-cost axes share one sample."""
    sample = len(scores)
    stopped = sum(score.invalidation_touch is not None for score in scores)
    if sample < min_sample:
        return CohortMetrics(sample, stopped, min_sample, "insufficient")
    horizon: list[Decimal] = []
    strategy: list[Decimal] = []
    for score in scores:
        assert score.horizon_close is not None and score.strategy_exit is not None
        horizon.append(score.horizon_close.net_return)
        strategy.append(score.strategy_exit.net_return)
    with localcontext(Context(prec=28)):
        return CohortMetrics(
            sample=sample,
            stopped_count=stopped,
            min_sample=min_sample,
            status="sufficient",
            stopped_fraction=Decimal(stopped) / sample,
            horizon_mean_net_return=sum(horizon, Decimal(0)) / sample,
            horizon_net_win_fraction=Decimal(sum(value > 0 for value in horizon)) / sample,
            strategy_mean_net_return=sum(strategy, Decimal(0)) / sample,
            strategy_net_win_fraction=Decimal(sum(value > 0 for value in strategy)) / sample,
        )


def compare_matured_cohorts(
    rows: Sequence[CohortRow], symbol: str, min_sample: int = 5
) -> CohortComparison:
    """Select one exact-symbol parent first, then its frozen worthwhile subset."""
    if type(min_sample) is not int or min_sample < 1:
        raise ContextContractError(field="cohort min_sample")
    scoped = tuple(row for row in rows if row.symbol == symbol)
    missing_forecast = waits = missing_entry = invalid_entry = unfrozen = pending = 0
    eligible: list[ForecastScore] = []
    worthwhile: set[FuturesForecast] = set()
    for row in scoped:
        if row.forecast is None:
            missing_forecast += 1
            continue
        if row.forecast.direction is None:
            waits += 1
            continue
        if row.entry is None:
            missing_entry += 1
            continue
        match row.entry.status:
            case "wait" | "invalid_geometry":
                invalid_entry += 1
                continue
            case "missing_entry":
                missing_entry += 1
                continue
            case "ready":
                pass
            case unreachable:
                assert_never(unreachable)
        if row.entry_worth is None:
            unfrozen += 1
            continue
        if row.outcome is None or row.outcome.horizon_close is None:
            pending += 1
            continue
        eligible.append(row.outcome)
        if row.entry_worth.entry_worth == "worthwhile":
            worthwhile.add(row.forecast)
    selected = aggregate_forecasts(tuple(eligible)).selected
    return CohortComparison(
        symbol=symbol,
        coverage=CohortCoverage(
            total_count=len(scoped),
            missing_forecast_count=missing_forecast,
            wait_count=waits,
            missing_entry_count=missing_entry,
            invalid_entry_count=invalid_entry,
            unfrozen_count=unfrozen,
            pending_count=pending,
            eligible_count=len(eligible),
            excluded_overlap_count=len(eligible) - len(selected),
            selected_count=len(selected),
        ),
        selected=selected,
        all_ready=_metrics(selected, min_sample),
        worthwhile=_metrics(
            tuple(score for score in selected if score.forecast in worthwhile), min_sample
        ),
    )
