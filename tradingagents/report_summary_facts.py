"""Pure typed facts shared by localized decision summaries."""

from dataclasses import dataclass
from typing import Literal

from tradingagents.dataflows.crypto_relative import calculate_relative_baseline
from tradingagents.dataflows.crypto_relative_models import RelativeBaseline, RelativePriceContext
from tradingagents.dataflows.crypto_watch_models import WatchCondition, WatchDecision
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook, ReviewPoint
from tradingagents.relative_run import RelativeBias, RelativeBiasProvenance

WatchDataStatus = Literal["unavailable", "insufficient_history", "stale", "sufficient"]


@dataclass(frozen=True, slots=True)
class RelativeSummaryFacts:
    bias: RelativeBias
    provenance: RelativeBiasProvenance | None
    baseline: RelativeBaseline | None

    @classmethod
    def from_evidence(
        cls, state: dict, evidence: RelativePriceContext | None
    ) -> "RelativeSummaryFacts":
        """Compute baseline once, independently of report language."""
        return cls(
            bias=RelativeBias(state.get("relative_bias_7d") or "REVIEW"),
            provenance=RelativeBiasProvenance(state["relative_bias_provenance"])
            if state.get("relative_bias_provenance")
            else None,
            baseline=calculate_relative_baseline(evidence) if evidence is not None else None,
        )


@dataclass(frozen=True, slots=True)
class FuturesSummaryFacts:
    watch: WatchDecision | None
    outlook: FuturesReferenceOutlook | None

    @property
    def watch_data_status(self) -> WatchDataStatus:
        """Aggregate evidence quality independently of signal readiness or AI generation."""
        if self.watch is None:
            return "unavailable"
        precedence: tuple[WatchDataStatus, ...] = ("unavailable", "insufficient_history", "stale")
        for status in precedence:
            if status in self.watch.statuses:
                return status
        return "sufficient"

    @property
    def observation_cadence(self) -> ReviewPoint:
        return (
            "next_1h_close"
            if self.watch is not None and self.watch.cutoff is not None
            else "unavailable"
        )

    @property
    def watch_setup_review_point(self) -> ReviewPoint:
        """Review missing rule-based setup independently of AI scenario availability."""
        return (
            "next_4h_close"
            if self.watch is not None
            and self.watch.cutoff is not None
            and self.watch.action == "wait"
            and self.watch.reasons == ("missing_setup",)
            and self.watch_data_status == "sufficient"
            else "unavailable"
        )

    @property
    def review_point(self) -> ReviewPoint:
        return self.outlook.review_point if self.outlook is not None else "unavailable"

    @property
    def counter_conditions(self) -> tuple[WatchCondition, ...]:
        """Keep only scenario citations, with first occurrence order preserved."""
        if self.outlook is None:
            return ()
        counter = self.outlook.counter_scenario
        conditions = (
            counter.conditions if counter is not None else ()
        ) + self.outlook.weakening_invalidation
        return tuple(dict.fromkeys(conditions))
