"""Reference-only Futures outlook contracts and pure evidence validation."""

from collections.abc import Mapping
from typing import Annotated, Literal, Self, assert_never

from pydantic import (
    AwareDatetime,
    ConfigDict,
    Field,
    JsonValue,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.json_schema import JsonSchemaValue

from .crypto_models import Asset, ContextContractError, FrozenModel
from .crypto_spot_models import SpotSymbol
from .crypto_watch_evaluator import evaluate_watch
from .crypto_watch_models import WatchCondition, WatchDecision, WatchSnapshot
from .futures_advisor_evidence import AdvisorEvidence, advisor_evidence
from .futures_narrative import has_unsafe_futures_language, has_unsupported_futures_number

Leaning = Literal["long_leaning", "short_leaning", "balanced", "unavailable"]
WatchAction = Literal["consider_long", "consider_short", "wait"]
ReviewPoint = Literal[
    "next_1h_close", "next_4h_close", "next_1d_close", "evidence_refresh", "unavailable"
]
UnavailableReason = Literal[
    "unsupported_provider", "generation_failed", "validation_failed", "semantic_mismatch"
]
Text = Annotated[str, Field(min_length=1, pattern=r"\S")]
AvailableViolation = Literal[
    "leaning_unavailable",
    "as_of_missing",
    "primary_scenario_missing",
    "counter_scenario_missing",
    "primary_leaning_mismatch",
    "strengthening_empty",
    "weakening_invalidation_empty",
    "review_point_unavailable",
    "generation_not_structured_llm",
    "unavailable_reason_present",
]


class AvailableContentError(ContextContractError):
    def __init__(self, violations: tuple[AvailableViolation, ...]) -> None:
        super().__init__(field="available outlook content")
        self.violations = violations


class OutlookScenario(FrozenModel):
    """Explanation cites exact closed-candle conditions, never executable levels."""

    leaning: Literal["long_leaning", "short_leaning", "balanced"]
    rationale: Text
    conditions: Annotated[tuple[WatchCondition, ...], Field(min_length=1)]


class OutlookProvenance(FrozenModel):
    source: Literal["https://fapi.binance.com"] = "https://fapi.binance.com"
    market: Literal["USD-M perpetual"] = "USD-M perpetual"
    evidence: Literal["closed_candle_watch"] = "closed_candle_watch"
    generation: Literal["structured_llm", "unavailable"]


HorizonText = Annotated[str, Field(min_length=1, max_length=240, pattern=r"\S")]
OpportunityScenario = Literal["breakout_long", "pullback_long", "rejection_short"]


class OutlookHorizons(FrozenModel):
    near_1_4h: HorizonText | None
    session_4_24h: HorizonText | None
    swing_1_7d: HorizonText | None


class OutlookOpportunity(FrozenModel):
    """Quality and review priority, not a recommendation to take a position."""

    quality: Literal["favorable", "conditional", "unfavorable", "uncertain"]
    priority: Literal["long", "short", "neither"]
    rationale: Annotated[str, Field(min_length=1, max_length=320, pattern=r"\S")]
    scenario: OpportunityScenario | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def qualitative_advice(self) -> Self:
        if (
            (self.quality in {"unfavorable", "uncertain"} and self.priority != "neither")
            or (self.quality == "favorable" and self.priority == "neither")
            or (
                self.scenario is not None
                and (self.priority, self.scenario)
                not in {
                    ("long", "breakout_long"),
                    ("long", "pullback_long"),
                    ("short", "rejection_short"),
                }
            )
            or has_unsafe_futures_language(self.rationale)
            or has_unsupported_futures_number(self.rationale)
            or any(c in "{}[]`<>*\\%‰‱$€£¥" for c in self.rationale)
        ):
            raise ContextContractError(field="outlook opportunity")
        return self


def _outlook_wire_schema(schema: JsonSchemaValue) -> None:
    """Require nullable keys on the wire while permitting omission on legacy reads."""
    for key in ("horizons", "opportunity"):
        schema["required"].append(key)
        schema["properties"][key].pop("default", None)


class FuturesReferenceOutlook(FrozenModel):
    """Closed, frozen schema; undeclared execution and probability fields fail."""

    model_config = ConfigDict(json_schema_extra=_outlook_wire_schema)

    asset: Asset
    symbol: SpotSymbol
    as_of: AwareDatetime | None
    watch_action: WatchAction
    status: Literal["available", "unavailable"]
    leaning: Leaning
    rationale: Text
    primary_scenario: OutlookScenario | None
    counter_scenario: OutlookScenario | None
    strengthening: tuple[WatchCondition, ...]
    weakening_invalidation: tuple[WatchCondition, ...]
    missing_evidence: tuple[Text, ...]
    review_point: ReviewPoint
    provenance: OutlookProvenance
    unavailable_reason: UnavailableReason | None
    horizons: OutlookHorizons | None = None
    opportunity: OutlookOpportunity | None = None

    @field_validator("opportunity", mode="before")
    @classmethod
    def _optional_opportunity(
        cls, value: OutlookOpportunity | JsonValue
    ) -> OutlookOpportunity | None:
        if value is None:
            return None
        try:
            return OutlookOpportunity.model_validate(value)
        except ValidationError:
            return None

    @model_validator(mode="after")
    def consistent_status(self) -> Self:
        if self.symbol != f"{self.asset}USDT":
            raise ContextContractError(field="outlook symbol")
        match self.status:
            case "available":
                violations: list[AvailableViolation] = []
                if self.leaning == "unavailable":
                    violations.append("leaning_unavailable")
                if self.as_of is None:
                    violations.append("as_of_missing")
                if self.primary_scenario is None:
                    violations.append("primary_scenario_missing")
                if self.counter_scenario is None:
                    violations.append("counter_scenario_missing")
                if (
                    self.primary_scenario is not None
                    and self.primary_scenario.leaning != self.leaning
                ):
                    violations.append("primary_leaning_mismatch")
                if not self.strengthening:
                    violations.append("strengthening_empty")
                if not self.weakening_invalidation:
                    violations.append("weakening_invalidation_empty")
                if self.review_point == "unavailable":
                    violations.append("review_point_unavailable")
                if self.provenance.generation != "structured_llm":
                    violations.append("generation_not_structured_llm")
                if self.unavailable_reason is not None:
                    violations.append("unavailable_reason_present")
                if violations:
                    raise AvailableContentError(tuple(violations))
                expected = {"consider_long": "long_leaning", "consider_short": "short_leaning"}
                if self.watch_action in expected and self.leaning != expected[self.watch_action]:
                    raise ContextContractError(field="outlook watch action override")
                opposite = {"long_leaning": "short_leaning", "short_leaning": "long_leaning"}
                if (
                    self.leaning in opposite
                    and self.counter_scenario is not None
                    and self.counter_scenario.leaning != opposite[self.leaning]
                ):
                    raise ContextContractError(field="outlook counter scenario")
            case "unavailable":
                if (
                    self.horizons is not None
                    or self.opportunity is not None
                    or self.leaning != "unavailable"
                    or self.primary_scenario is not None
                    or self.counter_scenario is not None
                    or self.strengthening
                    or self.weakening_invalidation
                    or self.review_point != "unavailable"
                    or self.provenance.generation != "unavailable"
                    or self.unavailable_reason is None
                ):
                    raise ContextContractError(field="unavailable outlook content")
            case unreachable:
                assert_never(unreachable)
        return self


class OutlookInput(FrozenModel):
    """Only deterministic evidence crosses into model input; plans are excluded."""

    asset: Asset
    symbol: SpotSymbol
    as_of: AwareDatetime | None
    watch_action: WatchAction
    conditions: tuple[WatchCondition, ...]
    missing_evidence: tuple[str, ...]
    context: AdvisorEvidence


def prepare_outlook_input(
    snapshot: WatchSnapshot, decision: WatchDecision, channels: Mapping[str, str] | None = None
) -> OutlookInput:
    """Reject mismatched identity, time, action or evidence before any invocation."""
    if decision != evaluate_watch(snapshot):
        raise ContextContractError(field="outlook snapshot/decision mismatch")
    return OutlookInput(
        asset=decision.asset,
        symbol=decision.symbol,
        as_of=decision.as_of,
        watch_action=decision.action,
        conditions=decision.conditions,
        missing_evidence=decision.reasons,
        context=advisor_evidence(snapshot, decision, channels or {}),
    )


def validate_outlook(outlook: FuturesReferenceOutlook, evidence: OutlookInput) -> None:
    """Reject fabricated or altered citations and mismatched watch context."""
    if (outlook.asset, outlook.symbol, outlook.as_of, outlook.watch_action) != (
        evidence.asset,
        evidence.symbol,
        evidence.as_of,
        evidence.watch_action,
    ) or outlook.status != "available":
        raise ContextContractError(field="outlook context")
    citations = outlook.strengthening + outlook.weakening_invalidation
    for scenario in (outlook.primary_scenario, outlook.counter_scenario):
        if scenario is not None:
            citations += scenario.conditions
    if any(condition not in evidence.conditions for condition in citations):
        raise ContextContractError(field="outlook condition citation")
    if outlook.missing_evidence != evidence.missing_evidence:
        raise ContextContractError(field="outlook missing evidence")
    if outlook.horizons is not None:
        intervals = {bar.interval for bar in evidence.context.closed_perpetual_bars}
        horizons = outlook.horizons
        if any(
            text is not None and interval not in intervals
            for interval, text in (
                ("1h", horizons.near_1_4h),
                ("4h", horizons.session_4_24h),
                ("1d", horizons.swing_1_7d),
            )
        ):
            raise ContextContractError(field="outlook unsupported horizon")


def unavailable_outlook(
    decision: WatchDecision, reason: UnavailableReason
) -> FuturesReferenceOutlook:
    """Preserve deterministic identity/action even when generation is unavailable."""
    return FuturesReferenceOutlook(
        asset=decision.asset,
        symbol=decision.symbol,
        as_of=decision.as_of,
        watch_action=decision.action,
        status="unavailable",
        leaning="unavailable",
        rationale="Reference outlook unavailable.",
        primary_scenario=None,
        counter_scenario=None,
        strengthening=(),
        weakening_invalidation=(),
        missing_evidence=decision.reasons,
        review_point="unavailable",
        provenance=OutlookProvenance(generation="unavailable"),
        unavailable_reason=reason,
    )
