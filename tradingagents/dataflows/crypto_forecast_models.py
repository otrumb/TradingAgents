"""Immutable watch-only futures forecast and scoring contracts."""

from datetime import timedelta
from decimal import Context, Decimal, localcontext
from typing import Annotated, Literal, Self, assert_never

from pydantic import AwareDatetime, Field, model_validator

from .crypto_models import ContextContractError, FrozenModel
from .crypto_spot_models import PositivePrice
from .crypto_watch_models import DURATIONS, EPOCH, WatchDecision
from .crypto_watch_scenario_models import HypotheticalPlan

Count = Annotated[int, Field(ge=0, strict=True)]


class FuturesForecast(FrozenModel):
    """Freeze original decision, including its exact hypothetical plan."""

    decision: WatchDecision

    @property
    def direction(self) -> Literal["long", "short"] | None:
        match self.decision.action:
            case "consider_long":
                return "long"
            case "consider_short":
                return "short"
            case "wait":
                return None
            case unreachable:
                assert_never(unreachable)

    @property
    def plan(self) -> HypotheticalPlan | None:
        return self.decision.hypothetical

    @property
    def expected_entry(self) -> AwareDatetime | None:
        plan = self.plan
        if plan is None:
            return None
        hour = DURATIONS["1h"]
        offset = plan.observable_at - EPOCH
        return EPOCH + ((offset + hour - timedelta(microseconds=1)) // hour) * hour


class EntryAssessment(FrozenModel):
    status: Literal["wait", "missing_entry", "invalid_geometry", "ready"]
    expected_open: AwareDatetime | None = None
    entry_price: PositivePrice | None = None

    @model_validator(mode="after")
    def coherent_entry(self) -> Self:
        match self.status:
            case "wait":
                valid = self.expected_open is None and self.entry_price is None
            case "missing_entry":
                valid = self.expected_open is not None and self.entry_price is None
            case "invalid_geometry" | "ready":
                valid = self.expected_open is not None and self.entry_price is not None
            case unreachable:
                assert_never(unreachable)
        if not valid:
            raise ContextContractError(field="forecast entry state")
        return self


class ForecastReturn(FrozenModel):
    """Entry-notional return and explicit cost debits for one exit."""

    close_time: AwareDatetime
    exit_price: PositivePrice
    closed_holding_bars: Annotated[int, Field(ge=1, le=168, strict=True)]
    gross_return: Decimal
    fee_slippage_return: Annotated[Decimal, Field(ge=0)]
    funding_return: Annotated[Decimal, Field(ge=0)]
    cost_return: Annotated[Decimal, Field(ge=0)]
    net_return: Decimal

    @model_validator(mode="after")
    def coherent_costs(self) -> Self:
        with localcontext(Context(prec=28)):
            if (
                self.cost_return != self.fee_slippage_return + self.funding_return
                or self.net_return != self.gross_return - self.cost_return
            ):
                raise ContextContractError(field="forecast cost/net invariant")
        return self


class ForecastScore(FrozenModel):
    """Intrabar first touch and fixed-horizon close remain independent outcomes."""

    forecast: FuturesForecast
    evaluated_as_of: AwareDatetime
    entry: EntryAssessment
    closed_holding_bars: Annotated[int, Field(ge=0, le=168, strict=True)] = 0
    invalidation_touch: ForecastReturn | None = None
    horizon_close: ForecastReturn | None = None

    @property
    def strategy_exit(self) -> ForecastReturn | None:
        """First invalidation touch, otherwise the completed 168h close."""
        return (
            self.invalidation_touch if self.invalidation_touch is not None else self.horizon_close
        )

    @model_validator(mode="after")
    def coherent_score(self) -> Self:
        if self.entry.expected_open != self.forecast.expected_entry:
            raise ContextContractError(field="forecast expected entry")
        if (self.forecast.direction is None) != (self.entry.status == "wait"):
            raise ContextContractError(field="forecast wait entry")
        if self.entry.status != "ready" and (
            self.closed_holding_bars or self.invalidation_touch or self.horizon_close
        ):
            raise ContextContractError(field="forecast unscorable entry")
        plan = self.forecast.plan
        if plan is not None and self.evaluated_as_of < plan.observable_at:
            raise ContextContractError(field="forecast evaluation order")
        if (self.horizon_close is not None) != (self.closed_holding_bars == 168):
            raise ContextContractError(field="forecast horizon completion")
        for outcome in (self.invalidation_touch, self.horizon_close):
            if outcome is None:
                continue
            start = self.entry.expected_open
            if (
                start is None
                or outcome.closed_holding_bars > self.closed_holding_bars
                or outcome.close_time
                != start + outcome.closed_holding_bars * DURATIONS["1h"] - timedelta(milliseconds=1)
                or outcome.close_time >= self.evaluated_as_of
            ):
                raise ContextContractError(field="forecast outcome interval")
        if self.horizon_close is not None and self.horizon_close.closed_holding_bars != 168:
            raise ContextContractError(field="forecast horizon length")
        return self


class AggregateScore(FrozenModel):
    """Headline statistics use only selected completed closed intervals."""

    total_count: Count
    wait_count: Count
    directional_count: Count
    completed_count: Count
    selected: tuple[ForecastScore, ...]

    @model_validator(mode="after")
    def coherent_selection(self) -> Self:
        if (
            self.total_count != self.wait_count + self.directional_count
            or not len(self.selected) <= self.completed_count <= self.directional_count
            or any(score.horizon_close is None for score in self.selected)
        ):
            raise ContextContractError(field="forecast aggregate counts")
        last_end = None
        for score in self.selected:
            start = score.entry.expected_open
            outcome = score.horizon_close
            if start is None or outcome is None or (last_end is not None and start <= last_end):
                raise ContextContractError(field="forecast aggregate closed overlap")
            last_end = outcome.close_time
        return self

    @property
    def non_overlapping_count(self) -> int:
        return len(self.selected)

    @property
    def horizon_count(self) -> int:
        return len(self.selected)

    @property
    def strategy_count(self) -> int:
        """Use the same completed, non-overlapping 168h cohort as the horizon."""
        return len(self.selected)

    @property
    def strategy_stopped_count(self) -> int:
        return sum(score.invalidation_touch is not None for score in self.selected)

    @property
    def mean_net_return(self) -> Decimal | None:
        """Compatibility headline: always the 168h mark, even after a stop."""
        return self.horizon_mean_net_return

    @property
    def horizon_mean_net_return(self) -> Decimal | None:
        returns = tuple(s.horizon_close.net_return for s in self.selected if s.horizon_close)
        with localcontext(Context(prec=28)):
            return sum(returns, Decimal(0)) / len(returns) if returns else None

    @property
    def net_win_fraction(self) -> Decimal | None:
        return self.horizon_net_win_fraction

    @property
    def horizon_net_win_fraction(self) -> Decimal | None:
        returns = tuple(s.horizon_close.net_return for s in self.selected if s.horizon_close)
        with localcontext(Context(prec=28)):
            return Decimal(sum(value > 0 for value in returns)) / len(returns) if returns else None

    @property
    def strategy_mean_net_return(self) -> Decimal | None:
        returns = tuple(s.strategy_exit.net_return for s in self.selected if s.strategy_exit)
        with localcontext(Context(prec=28)):
            return sum(returns, Decimal(0)) / len(returns) if returns else None

    @property
    def strategy_net_win_fraction(self) -> Decimal | None:
        returns = tuple(s.strategy_exit.net_return for s in self.selected if s.strategy_exit)
        with localcontext(Context(prec=28)):
            return Decimal(sum(value > 0 for value in returns)) / len(returns) if returns else None
