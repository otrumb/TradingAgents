import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.output_parsers.openai_tools import PydanticToolsParser
from pydantic import ValidationError

from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.schemas import PortfolioDecision
from tradingagents.graph.propagation import Propagator
from tradingagents.reporting import write_report_tree
from tradingagents.spot_advisor_status import SpotAdvisorDiagnosticEvidence
from tradingagents.spot_decision import SpotAllocation, SpotDecision


@pytest.mark.parametrize(
    ("mode", "advice", "outcome", "calls"),
    [
        ("unsupported", None, "structured_unavailable", (0, 1)),
        ("empty", None, "structured_empty", (1, 1)),
        ("schema", None, "structured_schema_failure", (1, 1)),
        ("provider_validation", None, "structured_failed", (1, 1)),
        ("provider", None, "structured_failed", (1, 1)),
        ("parsed", {"rationale": "Buy 2 ETH"}, "no_usable_advice", (1, 0)),
        ("parsed", {"hold_cash_condition": "Weak demand"}, "filtered_advice", (1, 0)),
        ("parsed", {"rationale": "Read https://private-token"}, "filtered_advice", (1, 0)),
        ("parsed", {"rationale": "Demand is mixed."}, "success", (1, 0)),
        ("parsed", {"rationale": "Demand is mixed. Read https://private-token"}, "success", (1, 0)),
    ],
)
def test_pm_to_report_distinguishes_spot_advisor_outcomes(
    mode: str,
    advice: dict[str, str] | None,
    outcome: str,
    calls: tuple[int, int],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    state = Propagator().create_initial_state("BTC-USD", "2026-12-30", "crypto")
    state.update(
        investment_plan="research",
        trader_investment_plan="trader",
        spot_allocation_data=SpotAllocation(
            ticker="BTC-USD", held_quantity=Decimal(2)
        ).model_dump_json(),
    )
    llm = Mock()
    bound = llm.with_structured_output.return_value
    llm.invoke.return_value = SimpleNamespace(content="**Rating**: Hold")
    if mode == "unsupported":
        llm.with_structured_output.side_effect = NotImplementedError("private-token")
    elif mode == "empty":
        bound.invoke.return_value = None
    elif mode == "schema":
        parser = PydanticToolsParser(tools=[PortfolioDecision], first_tool_only=True)
        message = AIMessage(
            content="",
            tool_calls=[
                {"name": "PortfolioDecision", "args": {"rating": "private-token"}, "id": "call"}
            ],
        )
        bound.invoke.side_effect = lambda _: parser.invoke(message)
    elif mode == "provider_validation":
        bound.invoke.side_effect = ValidationError.from_exception_data("provider-schema", [])
    elif mode == "provider":
        bound.invoke.side_effect = RuntimeError("private-token")
    else:
        bound.invoke.return_value = PortfolioDecision.model_validate(
            {
                "rating": "Hold",
                "executive_summary": "Wait",
                "investment_thesis": "Mixed",
                "spot_advisor": advice,
            }
        )

    result = create_portfolio_manager(llm)(state)
    write_report_tree({**state, **result}, "BTC-USD", tmp_path, html=False)

    assert result["final_rating"] == "Hold"
    action = SpotDecision.model_validate_json(result["spot_action_data"])
    assert (action.action, action.quantity) == ("NO TRADE", 0)
    assert (bound.invoke.call_count, llm.invoke.call_count) == calls
    raw = (tmp_path / "evidence" / "spot_advisor_diagnostic.json").read_text(encoding="utf-8")
    assert SpotAdvisorDiagnosticEvidence.model_validate_json(raw).outcome == outcome
    assert json.loads(raw) == {"outcome": outcome}
    assert "private-token" not in raw + caplog.text


@pytest.mark.parametrize(
    "replacement",
    [
        {"asset_type": "crypto", "spot_advisor_data": '{"rationale":"Legacy advice"}'},
        {"asset_type": "crypto", "spot_advisor_diagnostic": ""},
        {"asset_type": "crypto", "spot_advisor_diagnostic": "unknown legacy value"},
        {"asset_type": "stock", "spot_advisor_diagnostic": "success"},
    ],
)
def test_report_rewrite_removes_stale_spot_diagnostic(
    replacement: dict[str, str], tmp_path: Path
) -> None:
    state = {"asset_type": "crypto", "company_of_interest": "BTC-USD"}
    write_report_tree(
        {**state, "spot_advisor_diagnostic": "structured_empty"},
        "BTC-USD",
        tmp_path,
        html=False,
    )
    sidecar = tmp_path / "evidence" / "spot_advisor_diagnostic.json"
    assert sidecar.is_file()
    notes = sidecar.with_name("notes.txt")
    notes.write_text("keep", encoding="utf-8")

    write_report_tree({**state, **replacement}, "BTC-USD", tmp_path, html=False)

    assert not sidecar.exists()
    assert notes.read_text(encoding="utf-8") == "keep"
