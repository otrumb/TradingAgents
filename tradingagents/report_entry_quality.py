"""Transient watch-only entry display contract."""

from decimal import Decimal
from typing import Literal

from tradingagents.dataflows.crypto_forecast_models import ForecastScore, FuturesForecast
from tradingagents.dataflows.crypto_models import FrozenModel
from tradingagents.dataflows.crypto_watch_scenario_models import TargetCandidate


class EntryQuality(FrozenModel):
    authority: Literal["watch-only"] = "watch-only"
    forecast: FuturesForecast
    score: ForecastScore
    reference_close: Decimal | None
    current_close: Decimal | None
    frozen_invalidation: Decimal | None
    directional_gap: Decimal | None
    invalidation_distance: Decimal | None
    adverse_gap_through_invalidation: bool | None
    signal_validity: Literal["directional", "wait"]
    target_candidate: TargetCandidate | None
    reward: Decimal | None
    risk: Decimal | None
    reward_risk: Decimal | None
    reward_risk_status: Literal[
        "unavailable_wait",
        "unavailable_missing_entry",
        "unavailable_invalid_geometry",
        "unavailable_no_decision_time_perpetual_target",
        "unavailable_target_not_favorable_at_entry",
        "available",
    ]
    entry_worth: Literal["unavailable", "worthwhile", "not_worthwhile"]
