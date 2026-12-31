import pytest
from pydantic import JsonValue

from tests.test_futures_outlook import FakeModel, payload, snapshot
from tradingagents.agents.futures_outlook import generate_futures_outlook
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch


@pytest.mark.parametrize(
    ("priority", "scenario", "accepted"),
    [
        ("long", "breakout_long", True),
        ("long", "pullback_long", True),
        ("short", "rejection_short", True),
        ("short", "breakout_long", False),
        ("short", "pullback_long", False),
        ("long", "rejection_short", False),
        ("neither", "rejection_short", False),
        ("long", "unknown", False),
        ("long", None, True),
        ("short", None, True),
        ("neither", None, True),
    ],
)
def test_opportunity_scenario_agrees_with_priority_without_overriding_balanced_outlook(
    priority: str, scenario: str | None, accepted: bool
) -> None:
    source = snapshot()
    response = payload(source, "balanced")
    opportunity: dict[str, JsonValue] = {
        "quality": "conditional",
        "priority": priority,
        "rationale": "The next close could clarify the reaction.",
    }
    if scenario is not None:
        opportunity["scenario"] = scenario
    response["opportunity"] = opportunity

    result = generate_futures_outlook(source, evaluate_watch(source), FakeModel(response))

    assert (result.status, result.leaning, result.watch_action) == ("available", "balanced", "wait")
    assert result.model_dump(mode="json")["opportunity"] == (opportunity if accepted else None)
