from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Literal, assert_never

import pytest
from pydantic import JsonValue, ValidationError

from tradingagents.agents.futures_outlook import generate_futures_outlook
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import (
    DURATIONS,
    INTERVALS,
    WatchCandle,
    WatchSeries,
    WatchSnapshot,
)
from tradingagents.dataflows.futures_outlook_models import (
    FuturesReferenceOutlook,
    OutlookProvenance,
    OutlookScenario,
    prepare_outlook_input,
)


def snapshot(direction: int = -1, wait: bool = True) -> WatchSnapshot:
    cutoff = datetime(2024, 5, 1, tzinfo=UTC)
    series = []
    for interval in INTERVALS:
        count = 55 if interval == "1d" else 24
        candles = []
        for index in range(count):
            price = Decimal(200 + (0 if wait and interval == "1h" else direction * index * 2))
            start = cutoff - (count - index) * DURATIONS[interval]
            candles.append(
                WatchCandle(
                    interval=interval,
                    open_time=start,
                    close_time=start + DURATIONS[interval] - timedelta(milliseconds=1),
                    open=price,
                    close=price,
                    high=Decimal(400)
                    if interval == "4h" and index == count - 2 and direction < 0
                    else price + 1,
                    low=Decimal(1)
                    if interval == "4h" and index == count - 2 and direction > 0
                    else price - 1,
                    volume=Decimal(20),
                )
            )
        series.append(WatchSeries(interval=interval, candles=tuple(candles)))
    return WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        cutoff=cutoff,
        as_of=cutoff,
        observable_at=cutoff,
        server_time=None,
        series=tuple(series),
    )


def payload(
    source: WatchSnapshot,
    leaning: Literal["long_leaning", "short_leaning", "balanced"] = "short_leaning",
) -> dict[str, JsonValue]:
    decision = evaluate_watch(source)
    evidence = prepare_outlook_input(source, decision)
    counter = "short_leaning" if leaning == "long_leaning" else "long_leaning"
    outlook = FuturesReferenceOutlook(
        asset=decision.asset,
        symbol=decision.symbol,
        as_of=decision.as_of,
        watch_action=decision.action,
        status="available",
        leaning=leaning,
        rationale="Closed candles support reference scenario.",
        primary_scenario=OutlookScenario(
            leaning=leaning,
            rationale="Primary evidence",
            conditions=(evidence.conditions[2],),
        ),
        counter_scenario=OutlookScenario(
            leaning=counter,
            rationale="Counter evidence",
            conditions=(evidence.conditions[0],),
        ),
        strengthening=(evidence.conditions[3],),
        weakening_invalidation=(evidence.conditions[1],),
        missing_evidence=evidence.missing_evidence,
        review_point="next_1h_close",
        provenance=OutlookProvenance(generation="structured_llm"),
        unavailable_reason=None,
    )
    return outlook.model_dump(mode="json")


@dataclass(frozen=True, slots=True)
class FakeModel:
    response: JsonValue
    failure: Literal["none", "unsupported", "invocation", "binding"] = "none"

    def with_structured_output(self, schema: type[FuturesReferenceOutlook]) -> "FakeModel":
        match self.failure:
            case "unsupported":
                raise NotImplementedError
            case "binding":
                raise RuntimeError
            case "none" | "invocation":
                return self
            case unreachable:
                assert_never(unreachable)

    def invoke(self, prompt: str) -> JsonValue:
        if self.failure == "invocation":
            raise RuntimeError
        return self.response


@dataclass(slots=True)
class RetryModel:
    responses: list[JsonValue]
    calls: int = 0
    prompt: str = ""

    def with_structured_output(self, schema: type[FuturesReferenceOutlook]) -> "RetryModel":
        return self

    def invoke(self, prompt: str) -> JsonValue:
        self.prompt = prompt
        response = self.responses[self.calls]
        self.calls += 1
        return response


def test_invocation_includes_available_contract_and_exact_watch_evidence() -> None:
    source = snapshot()
    decision = evaluate_watch(source)
    model = RetryModel([payload(source, "balanced")])

    generate_futures_outlook(source, decision, model)

    instructions, evidence = model.prompt.rsplit("\n", 1)
    assert evidence == prepare_outlook_input(source, decision).model_dump_json()
    assert "status=available" in instructions
    assert "provenance.generation=structured_llm" in instructions
    assert "unavailable_reason=null" in instructions
    assert "primary_scenario.leaning" in instructions
    assert "counter_scenario.leaning" in instructions
    assert "weakening_invalidation" in instructions


@pytest.mark.parametrize("leaning", ["short_leaning", "balanced"])
def test_wait_accepts_reference_lean_without_mutating_watch(leaning):
    source = snapshot()
    decision = evaluate_watch(source)
    before = decision.model_dump_json()

    result = generate_futures_outlook(source, decision, FakeModel(payload(source, leaning)))

    assert (result.status, result.leaning, result.watch_action) == ("available", leaning, "wait")
    assert decision.model_dump_json() == before
    assert result.primary_scenario.conditions == (decision.conditions[2],)


@pytest.mark.parametrize(
    ("failure", "response", "reason"),
    [
        ("unsupported", None, "unsupported_provider"),
        ("binding", None, "generation_failed"),
        ("invocation", None, "generation_failed"),
        ("none", None, "generation_failed"),
        ("none", {}, "validation_failed"),
        ("none", "malformed", "validation_failed"),
    ],
)
def test_failures_return_explicit_unavailable(failure, response, reason):
    source = snapshot()
    decision = evaluate_watch(source)

    result = generate_futures_outlook(source, decision, FakeModel(response, failure))

    assert (result.status, result.leaning, result.unavailable_reason) == (
        "unavailable",
        "unavailable",
        reason,
    )
    assert (result.watch_action, result.as_of) == (decision.action, decision.as_of)
    assert result.primary_scenario is None


def test_one_bounded_structured_retry_can_recover() -> None:
    source = snapshot()
    model = RetryModel([None, payload(source)])

    result = generate_futures_outlook(source, evaluate_watch(source), model)

    assert result.status == "available"
    assert model.calls == 2


def test_bounded_retry_never_falls_back_to_free_text() -> None:
    source = snapshot()
    model = RetryModel([None, None])

    result = generate_futures_outlook(source, evaluate_watch(source), model)

    assert (result.status, result.unavailable_reason) == ("unavailable", "generation_failed")
    assert model.calls == 2


@pytest.mark.parametrize(
    "field", ["interval", "comparison", "observed", "threshold", "as_of", "met", "name"]
)
def test_altered_condition_rejected(field):
    source = snapshot()
    response = payload(source)
    condition = response["strengthening"][0]
    condition[field] = {
        "interval": "1h",
        "comparison": ">=",
        "observed": "999",
        "threshold": "999",
        "as_of": "2020-01-01T00:00:00Z",
        "met": False,
        "name": "fabricated",
    }[field]

    result = generate_futures_outlook(source, evaluate_watch(source), FakeModel(response))

    assert result.unavailable_reason == "semantic_mismatch"


@pytest.mark.parametrize("field", ["asset", "symbol", "as_of", "watch_action"])
def test_context_mismatch_rejected(field):
    source = snapshot()
    response = payload(source)
    response[field] = {
        "asset": "ETH",
        "symbol": "ETHUSDT",
        "as_of": "2020-01-01T00:00:00Z",
        "watch_action": "consider_long",
    }[field]

    result = generate_futures_outlook(source, evaluate_watch(source), FakeModel(response))

    assert result.status == "unavailable"


@pytest.mark.parametrize(
    "field", ["order", "entry", "stop", "target", "quantity", "leverage", "probability"]
)
@pytest.mark.parametrize("location", ["root", "scenario", "condition", "provenance"])
def test_execution_fields_forbidden_at_every_nested_boundary(field, location):
    source = snapshot()
    response = payload(source)
    destination = {
        "root": response,
        "scenario": response["primary_scenario"],
        "condition": response["strengthening"][0],
        "provenance": response["provenance"],
    }[location]
    destination[field] = "123"

    result = generate_futures_outlook(source, evaluate_watch(source), FakeModel(response))

    assert result.unavailable_reason == "validation_failed"


@pytest.mark.parametrize(("direction", "leaning"), [(1, "long_leaning"), (-1, "short_leaning")])
def test_consider_action_cannot_be_overridden(direction, leaning):
    source = snapshot(direction, wait=False)
    decision = evaluate_watch(source)
    response = payload(source, leaning)
    response["leaning"] = "balanced"
    response["primary_scenario"]["leaning"] = "balanced"

    result = generate_futures_outlook(source, decision, FakeModel(response))

    assert result.unavailable_reason == "validation_failed"
    assert result.watch_action == ("consider_long" if direction == 1 else "consider_short")


def test_snapshot_decision_mismatch_rejected_before_invocation():
    source = snapshot()
    decision = evaluate_watch(snapshot(1, wait=False))

    result = generate_futures_outlook(source, decision, FakeModel(None, "invocation"))

    assert result.unavailable_reason == "semantic_mismatch"


def test_schema_frozen_and_missing_required_scenario_rejected():
    source = snapshot()
    result = FuturesReferenceOutlook.model_validate(payload(source))

    with pytest.raises(ValidationError, match="frozen_instance"):
        result.leaning = "balanced"
    response = payload(source)
    del response["primary_scenario"]
    with pytest.raises(ValidationError):
        FuturesReferenceOutlook.model_validate(response)
