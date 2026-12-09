"""Read-only persisted forecast projection and shared measurement presentation."""

import json
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime
from decimal import Decimal

from tradingagents.dataflows.crypto_entry_worth import EntryWorthAssessment
from tradingagents.dataflows.crypto_forecast_cohorts import CohortComparison, CohortRow
from tradingagents.dataflows.crypto_forecast_models import (
    EntryAssessment,
    ForecastScore,
    FuturesForecast,
)
from tradingagents.dataflows.symbols import crypto_base
from tradingagents.memory.journal_records import Entry, JSONObject


def journal_cohort_rows(
    entries: Sequence[Entry], outcome_cutoff: datetime | None
) -> tuple[CohortRow, ...]:
    """Keep outcomes at/before aware cutoff; None hides outcomes, preserving frozen facts."""
    rows = []
    for entry in entries:
        base = crypto_base(entry["ticker"])
        if base is None:
            continue
        forecast = (
            FuturesForecast.model_validate_json(json.dumps(entry["futures_forecast"]))
            if "futures_forecast" in entry
            else None
        )
        outcome = (
            ForecastScore.model_validate_json(json.dumps(entry["futures_outcome"]))
            if "futures_outcome" in entry
            else None
        )
        if outcome_cutoff is None or (
            outcome is not None and outcome.evaluated_as_of > outcome_cutoff
        ):
            outcome = None
        rows.append(
            CohortRow(
                symbol=forecast.decision.symbol if forecast is not None else f"{base}USDT",
                forecast=forecast,
                entry=EntryAssessment.model_validate_json(
                    json.dumps(entry["futures_entry_assessment"])
                )
                if "futures_entry_assessment" in entry
                else None,
                entry_worth=EntryWorthAssessment.model_validate_json(
                    json.dumps(entry["futures_entry_worth"])
                )
                if "futures_entry_worth" in entry
                else None,
                outcome=outcome,
            )
        )
    return tuple(rows)


def comparison_document(comparison: CohortComparison) -> JSONObject:
    """Expose descriptive counts and decimal metrics without execution fields."""
    return {
        "authority": "measurement-only",
        "symbol": comparison.symbol,
        "coverage": asdict(comparison.coverage),
        **{
            name: {
                key: str(value) if isinstance(value, Decimal) else value
                for key, value in asdict(getattr(comparison, name)).items()
            }
            for name in ("all_ready", "worthwhile")
        },
    }


def comparison_lines(comparisons: Sequence[CohortComparison]) -> list[str]:
    """Render the same frozen policy, coverage and two axes on both surfaces."""
    lines = [
        "- Frozen entry-worth cohorts: measurement-only; policy frozen at exact next 1h "
        "entry before outcome; persisted worth only; reward/risk >= 2; worthwhile is a "
        "subset of the non-overlapping all-ready parent; no statistical independence assumed."
    ]
    for comparison in comparisons:
        coverage = comparison.coverage
        lines.append(
            f"- {comparison.symbol} cohort coverage: total={coverage.total_count}; "
            f"WAIT={coverage.wait_count}; missing forecast={coverage.missing_forecast_count}; "
            f"missing entry={coverage.missing_entry_count}; invalid={coverage.invalid_entry_count}; "
            f"unfrozen legacy={coverage.unfrozen_count}; pending={coverage.pending_count}; "
            f"eligible={coverage.eligible_count}; overlap={coverage.excluded_overlap_count}; "
            f"selected={coverage.selected_count}"
        )
        for name in ("all_ready", "worthwhile"):
            metrics = getattr(comparison, name)
            lines.append(
                f"- {comparison.symbol} {name}: status={metrics.status}; sample={metrics.sample}; "
                f"min_sample={metrics.min_sample}; stopped={metrics.stopped_count}; "
                f"stopped fraction={metrics.stopped_fraction}; "
                f"post-cost Fixed-168h mark mean={metrics.horizon_mean_net_return}; "
                f"net win fraction={metrics.horizon_net_win_fraction}; "
                f"post-cost invalidation-exit strategy mean={metrics.strategy_mean_net_return}; "
                f"net win fraction={metrics.strategy_net_win_fraction}"
            )
    return lines
