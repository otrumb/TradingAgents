"""Native double-turn event geometry and exact two-family scan partition."""

from decimal import Decimal
from typing import Annotated, Final, Literal, Self, assert_never

from pydantic import Field, StrictInt, model_validator

from .crypto_derivatives_models import Timestamp
from .crypto_models import ContextContractError, FrozenModel
from .crypto_pattern_coverage import Identifier
from .crypto_pattern_identity import PatternStreamKey
from .crypto_watch_models import DURATIONS

ChartId = Literal["chart.double_top", "chart.double_bottom"]
CHART_IDS: Final[tuple[ChartId, ...]] = ("chart.double_bottom", "chart.double_top")
CHART_DETECTOR_VERSION: Final = "native-double-turn-v1"
Index = Annotated[StrictInt, Field(ge=0)]
Price = Annotated[Decimal, Field(gt=0)]


class ChartScanError(FrozenModel):
    pattern_id: ChartId
    error_type: Identifier


class ChartScanCoverage(FrozenModel):
    detected: tuple[ChartId, ...] = ()
    scanned_absent: tuple[ChartId, ...] = ()
    error: tuple[ChartScanError, ...] = ()

    @model_validator(mode="after")
    def exact_partition(self) -> Self:
        groups = (self.detected, self.scanned_absent, tuple(row.pattern_id for row in self.error))
        ids = tuple(item for group in groups for item in group)
        if any(group != tuple(sorted(set(group))) for group in groups) or (
            len(ids) != 2 or set(ids) != set(CHART_IDS)
        ):
            raise ContextContractError(field="chart coverage exact two-detector partition")
        return self


class ChartPatternEvent(PatternStreamKey):
    event_type: Literal["chart"] = "chart"
    pattern_id: ChartId
    status: Literal["forming", "confirmed", "invalidated", "expired"]
    reason: Literal["formed", "crossing", "extrema_breach", "timeout", "superseded"]
    first_index: Index
    second_index: Index
    neckline_index: Index
    first_at: Timestamp
    second_at: Timestamp
    neckline_at: Timestamp
    formed_at: Timestamp
    first_price: Price
    second_price: Price
    neckline: Price
    signal_at: Timestamp
    observable_at: Timestamp
    confirmation_at: Timestamp | None = None

    @property
    def candidate_key(self) -> tuple:
        return self.pattern_id, self.first_at, self.second_at

    @property
    def dedupe_key(self) -> tuple:
        return (
            self.asset,
            self.market,
            self.timeframe,
            self.candidate_key,
            self.status,
            self.signal_at,
        )

    @model_validator(mode="after")
    def causal_lifecycle(self) -> Self:
        if not (
            self.first_index < self.neckline_index < self.second_index
            and self.first_at < self.neckline_at < self.second_at < self.formed_at
            and self.formed_at <= self.signal_at <= self.observable_at
        ):
            raise ContextContractError(field="chart causal anchors/timestamps")
        duration = DURATIONS[self.timeframe]
        if (
            self.second_at - self.first_at != (self.second_index - self.first_index) * duration
            or self.neckline_at - self.first_at
            != (self.neckline_index - self.first_index) * duration
            or self.formed_at != self.second_at + 2 * duration
        ):
            raise ContextContractError(field="chart causal pivot delay")
        if abs(self.second_price - self.first_price) * 100 > self.first_price * 2:
            raise ContextContractError(field="chart extrema tolerance")
        prominent = (
            all((p - self.neckline) * 100 >= p * 3 for p in (self.first_price, self.second_price))
            if self.pattern_id == "chart.double_top"
            else all(
                (self.neckline - p) * 100 >= p * 3 for p in (self.first_price, self.second_price)
            )
        )
        if not prominent:
            raise ContextContractError(field="chart neckline prominence")
        match self.status:
            case "forming":
                valid = self.reason == "formed" and self.signal_at == self.formed_at
            case "confirmed":
                valid = self.reason == "crossing" and self.signal_at > self.formed_at
            case "invalidated":
                valid = (
                    self.reason in {"extrema_breach", "superseded"}
                    and self.signal_at > self.formed_at
                )
            case "expired":
                valid = self.reason == "timeout" and self.signal_at > self.formed_at
            case unreachable:
                assert_never(unreachable)
        if not valid or self.confirmation_at != (
            self.signal_at if self.status == "confirmed" else None
        ):
            raise ContextContractError(field="chart lifecycle reason/confirmation")
        return self


def validate_chart_lifecycles(events: tuple[ChartPatternEvent, ...]) -> None:
    active: dict[tuple, ChartPatternEvent] = {}
    for event in events:
        key = event.candidate_key
        match event.status:
            case "forming":
                if key in active:
                    raise ContextContractError(field="chart duplicate formation")
                active[key] = event
            case "confirmed" | "invalidated" | "expired":
                formed = active.pop(key, None)
                if formed is None or formed.model_dump(
                    exclude={"status", "reason", "signal_at", "confirmation_at", "observable_at"}
                ) != event.model_dump(
                    exclude={"status", "reason", "signal_at", "confirmation_at", "observable_at"}
                ):
                    raise ContextContractError(field="chart terminal without matching formation")
            case unreachable:
                assert_never(unreachable)
