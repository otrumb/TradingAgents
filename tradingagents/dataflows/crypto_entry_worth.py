"""Write-once entry quality from frozen decision facts and exact entry only."""

from decimal import Context, Decimal, localcontext
from typing import Annotated, Literal, Self, assert_never

from pydantic import Field, model_validator

from .crypto_forecast_models import EntryAssessment, FuturesForecast
from .crypto_models import ContextContractError, FrozenModel

Worth = Literal["unavailable", "worthwhile", "not_worthwhile"]
TargetStatus = Literal[
    "available",
    "unavailable_no_decision_time_perpetual_target",
    "unavailable_target_not_favorable_at_entry",
]
FiniteDistance = Annotated[Decimal, Field(allow_inf_nan=False)]


def _geometry(
    forecast: FuturesForecast, entry: EntryAssessment
) -> tuple[Decimal, Decimal | None, TargetStatus, Worth]:
    plan = forecast.plan
    price = entry.entry_price
    if (
        plan is None
        or entry.status != "ready"
        or price is None
        or entry.expected_open != forecast.expected_entry
    ):
        raise ContextContractError(field="entry worth requires exact ready entry")
    match forecast.direction:
        case "long":
            sign = Decimal(1)
        case "short":
            sign = Decimal(-1)
        case None:
            raise ContextContractError(field="entry worth direction")
        case unreachable:
            assert_never(unreachable)
    target = plan.target_candidate
    prices = (price, plan.invalidation) + (() if target is None else (target.price,))
    # Enough digits for exact subtraction and doubling, independent of ambient precision.
    precision = max(p.adjusted() for p in prices) - min(p.as_tuple().exponent for p in prices) + 3
    with localcontext(Context(prec=precision)):
        risk = sign * (price - plan.invalidation)
        if risk <= 0:
            raise ContextContractError(field="entry worth invalidation geometry")
        if target is None:
            return risk, None, "unavailable_no_decision_time_perpetual_target", "unavailable"
        reward = sign * (target.price - price)
        if reward <= 0:
            return risk, reward, "unavailable_target_not_favorable_at_entry", "unavailable"
        worth = "worthwhile" if reward >= 2 * risk else "not_worthwhile"
        return risk, reward, "available", worth


class EntryWorthAssessment(FrozenModel):
    """Fixed gross 2R policy; unavailable targets remain explicit observations."""

    forecast: FuturesForecast
    entry: EntryAssessment
    policy: Literal["reward >= 2*risk"] = "reward >= 2*risk"
    risk: Annotated[Decimal, Field(gt=0, allow_inf_nan=False)]
    reward: FiniteDistance | None
    reward_risk_status: TargetStatus
    entry_worth: Worth

    @model_validator(mode="after")
    def coherent_worth(self) -> Self:
        expected = _geometry(self.forecast, self.entry)
        if (self.risk, self.reward, self.reward_risk_status, self.entry_worth) != expected:
            raise ContextContractError(field="entry worth frozen geometry/policy")
        return self


def classify_entry_worth(forecast: FuturesForecast, entry: EntryAssessment) -> EntryWorthAssessment:
    """Classify without access to holding bars, evaluation time, or outcomes."""
    risk, reward, status, worth = _geometry(forecast, entry)
    return EntryWorthAssessment(
        forecast=forecast,
        entry=entry,
        risk=risk,
        reward=reward,
        reward_risk_status=status,
        entry_worth=worth,
    )
