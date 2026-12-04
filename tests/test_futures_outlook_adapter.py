import copy
from unittest.mock import Mock

import pytest

from tests.test_futures_outlook import FakeModel, payload, snapshot
from tests.test_futures_outlook_lifecycle import initial_state
from tradingagents.agents.futures_outlook import create_futures_outlook
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook
from tradingagents.graph.futures_outlook import create_futures_outlook_node


def test_adapter_parses_evidence_and_invokes_supplied_model() -> None:
    source = snapshot()
    decision = evaluate_watch(source)
    state = initial_state("BTCUSDT")
    state["crypto_futures_watch_evidence"] = source.model_dump_json()
    state["crypto_futures_watch_data"] = decision.model_dump_json()

    result = create_futures_outlook_node(create_futures_outlook(FakeModel(payload(source))))(state)

    outlook = FuturesReferenceOutlook.model_validate_json(result["crypto_futures_outlook_data"])
    assert (outlook.status, outlook.asset, outlook.watch_action) == ("available", "BTC", "wait")
    assert outlook.primary_scenario.conditions == (decision.conditions[2],)


@pytest.mark.parametrize(
    "case,reason",
    [
        ("malformed_snapshot", "validation_failed"),
        ("malformed_decision", None),
        ("mismatched_decision", "semantic_mismatch"),
        ("mismatched_asset", None),
    ],
)
def test_bad_state_evidence_fails_closed_without_mutating_decisions(case, reason) -> None:
    source = snapshot()
    state = initial_state("BTCUSDT")
    state["crypto_futures_watch_evidence"] = source.model_dump_json()
    state["crypto_futures_watch_data"] = evaluate_watch(source).model_dump_json()
    match case:
        case "malformed_snapshot":
            state["crypto_futures_watch_evidence"] = "{"
        case "malformed_decision":
            state["crypto_futures_watch_data"] = "{"
        case "mismatched_decision":
            state["crypto_futures_watch_data"] = evaluate_watch(
                snapshot(1, wait=False)
            ).model_dump_json()
        case "mismatched_asset":
            state["company_of_interest"] = "ETHUSDT"
    before = copy.deepcopy(state)
    model = Mock()
    model.with_structured_output.side_effect = AssertionError("Invalid evidence reached model")

    result = create_futures_outlook_node(create_futures_outlook(model))(state)

    if reason is None:
        assert result == {}
    else:
        outlook = FuturesReferenceOutlook.model_validate_json(result["crypto_futures_outlook_data"])
        assert (outlook.status, outlook.unavailable_reason) == ("unavailable", reason)
    model.with_structured_output.assert_not_called()
    assert state == before
