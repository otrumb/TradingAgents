import json
from dataclasses import replace
from pathlib import Path
from typing import Final, Literal

import httpx
import pytest
from pydantic import JsonValue

from tests.test_futures_outlook import payload, snapshot
from tradingagents.agents.futures_outlook import create_futures_outlook
from tradingagents.agents.state import AgentState
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.futures_outlook_models import (
    FuturesReferenceOutlook,
    prepare_outlook_input,
)
from tradingagents.graph.futures_outlook import create_futures_outlook_node
from tradingagents.llm_clients import capabilities
from tradingagents.llm_clients.factory import create_tier_client
from tradingagents.llm_clients.openai_client import LocalCompatibleChatOpenAI
from tradingagents.reporting import write_report_tree

MODEL: Final = "opencode-9r"
BASE_URL: Final = "https://outlook.invalid/v1"


@pytest.mark.parametrize(
    ("case", "malformed_opportunity"),
    [
        ("stop-without-tools", False),
        ("tool-call", False),
        ("tool-call", True),
        ("json-object", False),
        ("json-schema", False),
    ],
)
def test_outlook_chat_completions_wire_and_sidecar(
    case: Literal["stop-without-tools", "tool-call", "json-object", "json-schema"],
    malformed_opportunity: bool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    returns_tool = case == "tool-call"
    json_format = {"json-object": "json_object", "json-schema": "json_schema"}.get(case)
    if json_format is not None:
        monkeypatch.setitem(
            capabilities._BY_ID,
            MODEL,
            replace(
                capabilities.get_capabilities(MODEL),
                preferred_structured_method="json_mode" if case == "json-object" else "json_schema",
            ),
        )
    source = snapshot()
    decision = evaluate_watch(source)
    state: AgentState = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "crypto_futures_watch_data": decision.model_dump_json(),
        "crypto_futures_watch_evidence": source.model_dump_json(),
    }
    arguments = payload(source)
    opportunity: dict[str, JsonValue] = {
        "quality": "conditional",
        "priority": "neither",
        "rationale": "Dư địa tăng còn nhưng giá sát đỉnh vùng; lực hồi chưa có xác nhận.",
    }
    if malformed_opportunity:
        opportunity["entry"] = "123"
    arguments["opportunity"] = opportunity
    message: dict[str, JsonValue] = {
        "role": "assistant",
        "content": json.dumps(arguments) if json_format is not None else "unstructured reply",
    }
    if returns_tool:
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_outlook",
                    "type": "function",
                    "function": {
                        "name": "FuturesReferenceOutlook",
                        "arguments": json.dumps(arguments),
                    },
                }
            ],
        }
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-outlook",
                "object": "chat.completion",
                "created": 1,
                "model": MODEL,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls" if returns_tool else "stop",
                        "message": message,
                    }
                ],
            },
        )

    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "test-key")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    config = {
        "llm_provider": "openai_compatible",
        "backend_url": BASE_URL,
        "quick_think_llm": MODEL,
        "llm_max_retries": 0,
    }
    with httpx.Client(transport=httpx.MockTransport(respond), trust_env=False) as http:
        llm = create_tier_client(config, "quick", http_client=http).get_llm()
        assert isinstance(llm, LocalCompatibleChatOpenAI)
        update = create_futures_outlook_node(create_futures_outlook(llm))(state)
    write_report_tree({**state, **update}, "BTC-USD", tmp_path)

    structured_reply = returns_tool or json_format is not None
    assert [(request.method, str(request.url)) for request in requests] == [
        ("POST", f"{BASE_URL}/chat/completions")
    ] * (1 if structured_reply else 2)
    wire, *retries = [json.loads(request.content) for request in requests]
    assert all(retry == wire for retry in retries)
    assert wire["model"] == MODEL
    assert wire["stream"] is False
    assert "tool_choice" not in wire
    (message_sent,) = wire["messages"]
    assert message_sent["role"] == "user"
    instructions, evidence = message_sent["content"].rsplit("\n", 1)
    assert json.loads(evidence) == json.loads(
        prepare_outlook_input(source, decision).model_dump_json()
    )
    if json_format is None:
        assert wire["parallel_tool_calls"] is False
        assert "response_format" not in wire
        (tool,) = wire["tools"]
        assert tool["type"] == "function"
        assert tool["function"]["name"] == "FuturesReferenceOutlook"
        assert tool["function"]["name"] in instructions
        parameters = tool["function"]["parameters"]
    else:
        assert "tools" not in wire
        assert "parallel_tool_calls" not in wire
        assert wire["response_format"]["type"] == json_format
        assert "json" in instructions.lower().split()
        parameters = (
            wire["response_format"]["json_schema"]["schema"] if case == "json-schema" else None
        )
    if parameters is not None:
        assert parameters["type"] == "object"
        assert parameters["additionalProperties"] is False
        assert set(parameters["properties"]) == set(FuturesReferenceOutlook.model_fields)
        assert set(parameters["required"]) == set(FuturesReferenceOutlook.model_fields)

    sidecar = tmp_path / "evidence" / "crypto_futures_outlook_diagnostic.json"
    diagnostic = json.loads(sidecar.read_text(encoding="utf-8"))
    outlook = json.loads(update["crypto_futures_outlook_data"])
    if structured_reply:
        assert diagnostic == {"outcome": "no_details", "failures": []}
        assert outlook == {
            **arguments,
            "opportunity": None if malformed_opportunity else opportunity,
        }
    else:
        assert diagnostic == {
            "outcome": "failed",
            "failures": [
                {
                    "stage": "missing_structured_output",
                    "exception_class": "ValueError",
                    "finish_reason": "stop",
                    "tool_call_evidence": "tool_calls_absent",
                }
            ]
            * 2,
        }
        assert outlook["status"] == "unavailable"
        assert outlook["unavailable_reason"] == "generation_failed"
