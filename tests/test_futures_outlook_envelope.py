import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import JsonValue, ValidationError

from tests.test_futures_outlook import payload, snapshot
from tradingagents.agents.futures_outlook import OutlookGenerationDiagnostic, create_futures_outlook
from tradingagents.agents.outlook_structured import OutlookEnvelope
from tradingagents.agents.state import AgentState
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook
from tradingagents.graph.futures_outlook import create_futures_outlook_node
from tradingagents.llm_clients.openai_client import DeepSeekChatOpenAI
from tradingagents.reporting import write_report_tree

SECRET = "outlook_sensitive_payload"


@dataclass(frozen=True, slots=True)
class EnvelopeModel:
    responses: Iterator[OutlookEnvelope | None]
    bindings: list[bool] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)

    def with_structured_output(
        self, schema: type[FuturesReferenceOutlook], *, include_raw: bool = False
    ) -> "EnvelopeModel":
        self.bindings.append(include_raw)
        return self

    def invoke(self, prompt: str) -> OutlookEnvelope | None:
        self.prompts.append(prompt)
        return next(self.responses)


@pytest.fixture
def outlook_state() -> AgentState:
    source = snapshot()
    return {
        "crypto_futures_watch_data": evaluate_watch(source).model_dump_json(),
        "crypto_futures_watch_evidence": source.model_dump_json(),
    }


@pytest.mark.parametrize(
    ("raw", "error", "stage", "exception_class", "finish_reason"),
    [
        (None, None, "no_response", "ValueError", None),
        (
            AIMessage(content=SECRET, response_metadata={"finish_reason": "stop"}),
            None,
            "missing_structured_output",
            "ValueError",
            "stop",
        ),
        (
            AIMessage(content="", response_metadata={"finish_reason": "length"}),
            None,
            "missing_structured_output",
            "ValueError",
            "length",
        ),
        (
            AIMessage(content=SECRET, response_metadata={"finish_reason": "tool_calls"}),
            ValueError(SECRET),
            "parse_error",
            "ValueError",
            "tool_calls",
        ),
        (
            AIMessage(content=SECRET, response_metadata={"finish_reason": SECRET}),
            type(SECRET, (Exception,), {})(SECRET),
            "parse_error",
            "Exception",
            None,
        ),
    ],
)
def test_envelope_failure_is_sanitized_and_retries_once(
    raw: AIMessage | None,
    error: Exception | None,
    stage: str,
    exception_class: str,
    finish_reason: str | None,
    outlook_state: AgentState,
    caplog: pytest.LogCaptureFixture,
) -> None:
    envelope: OutlookEnvelope = {"raw": raw, "parsed": None, "parsing_error": error}
    model = EnvelopeModel(iter([envelope, envelope]))

    result = create_futures_outlook(model)(outlook_state)

    assert result.outlook is not None and result.outlook.unavailable_reason == "generation_failed"
    assert model.bindings == [True]
    assert len(model.prompts) == 2 and model.prompts[0] == model.prompts[1]
    diagnostic = result.diagnostic.model_dump_json()
    assert OutlookGenerationDiagnostic.model_validate_json(diagnostic) == result.diagnostic
    assert result.diagnostic.outcome == "failed"
    assert [(f.stage, f.exception_class, f.finish_reason) for f in result.diagnostic.failures] == [
        (stage, exception_class, finish_reason),
        (stage, exception_class, finish_reason),
    ]
    assert SECRET not in diagnostic
    assert SECRET not in repr([record.__dict__ for record in caplog.records])
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("symbol", "ETHUSDT", "symbol_mismatch"),
        ("as_of", None, "available_content"),
        ("status", "unavailable", "unavailable_content"),
        ("watch_action", "consider_long", "watch_action_override"),
        ("counter_scenario", "short_leaning", "counter_scenario"),
    ],
)
def test_real_root_parse_error_persists_only_allowlisted_reason(
    key: str,
    value: JsonValue,
    reason: str,
    outlook_state: AgentState,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    invalid = payload(snapshot())
    if key == "counter_scenario":
        counter = invalid[key]
        assert isinstance(counter, dict)
        value = {**counter, "leaning": value}
    invalid[key] = value
    invalid["rationale"] = SECRET
    with pytest.raises(ValidationError) as failure:
        FuturesReferenceOutlook.model_validate(invalid)
    envelope: OutlookEnvelope = {
        "raw": AIMessage(content=SECRET, response_metadata={"finish_reason": "tool_calls"}),
        "parsed": None,
        "parsing_error": failure.value,
    }
    state: AgentState = {**outlook_state, "asset_type": "crypto", "company_of_interest": "BTC-USD"}
    model = EnvelopeModel(iter([envelope, envelope]))
    update = create_futures_outlook_node(create_futures_outlook(model))(state)
    write_report_tree({**state, **update}, "BTC-USD", tmp_path)

    sidecar = tmp_path / "evidence/crypto_futures_outlook_diagnostic.json"
    saved = sidecar.read_text(encoding="utf-8")
    assert json.loads(saved) == {
        "outcome": "failed",
        "failures": [
            {
                "stage": "parse_error",
                "exception_class": "ValidationError",
                "finish_reason": "tool_calls",
                "validation_issues": [
                    {
                        "path": "$",
                        "code": "value_error",
                        "reason": reason,
                        **({"violations": ["as_of_missing"]} if key == "as_of" else {}),
                    }
                ],
            }
        ]
        * 2,
    }
    assert f"$:value_error:{reason}" in caplog.text
    assert SECRET not in repr([record.__dict__ for record in caplog.records])
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        (AIMessage(content=SECRET), "tool_calls_absent"),
        (
            AIMessage(
                content="",
                invalid_tool_calls=[
                    {"name": SECRET, "args": SECRET, "error": SECRET, "id": SECRET}
                ],
            ),
            "invalid_tool_calls",
        ),
        (
            AIMessage(
                content="", tool_calls=[{"name": SECRET, "args": {SECRET: SECRET}, "id": SECRET}]
            ),
            "tool_calls_present_unparsed",
        ),
        (AIMessage(content="", additional_kwargs={"tool_calls": SECRET}), "no_evidence"),
    ],
)
def test_missing_output_evidence(raw, code, outlook_state, caplog):
    envelope: OutlookEnvelope = {"raw": raw, "parsed": None, "parsing_error": None}
    model = EnvelopeModel(iter([envelope, envelope]))
    diagnostic = create_futures_outlook(model)(outlook_state).diagnostic
    assert len(model.prompts) == 2
    assert (
        diagnostic.model_dump(mode="json")["failures"]
        == [
            {
                "stage": "missing_structured_output",
                "exception_class": "ValueError",
                "finish_reason": None,
                "tool_call_evidence": code,
            }
        ]
        * 2
    )
    assert f"tool_call_evidence={code}" in caplog.text
    assert SECRET not in repr([r.__dict__ for r in caplog.records])
    assert (
        OutlookGenerationDiagnostic.model_validate_json(diagnostic.model_dump_json()) == diagnostic
    )


def test_legacy_missing_output_and_evidence_scope():
    failure = {
        "stage": "missing_structured_output",
        "exception_class": "ValueError",
        "finish_reason": "stop",
    }
    legacy = {"outcome": "failed", "failures": [failure]}
    assert (
        OutlookGenerationDiagnostic.model_validate_json(json.dumps(legacy)).model_dump(mode="json")
        == legacy
    )
    for stage, code in [
        ("parse_error", "tool_calls_absent"),
        ("missing_structured_output", SECRET),
    ]:
        with pytest.raises(ValidationError) as rejected:
            OutlookGenerationDiagnostic.model_validate(
                {
                    "outcome": "failed",
                    "failures": [{**failure, "stage": stage, "tool_call_evidence": code}],
                }
            )
        assert SECRET not in str(rejected.value)


@pytest.mark.parametrize("semantic_mismatch", [False, True])
def test_parsed_envelope_still_requires_semantic_validation(
    semantic_mismatch: bool,
    outlook_state: AgentState,
) -> None:
    source = snapshot()
    parsed = payload(source)
    if semantic_mismatch:
        parsed["strengthening"][0]["threshold"] = "999"
    model = EnvelopeModel(
        iter(
            [
                {
                    "raw": AIMessage(content=SECRET),
                    "parsed": FuturesReferenceOutlook.model_validate(parsed),
                    "parsing_error": None,
                }
            ]
        )
    )

    result = create_futures_outlook(model)(outlook_state)

    assert result.outlook is not None
    assert len(model.prompts) == 1
    if semantic_mismatch:
        assert result.outlook.unavailable_reason == "semantic_mismatch"
        assert [f.stage for f in result.diagnostic.failures] == ["semantic_validation"]
    else:
        assert result.outlook.status == "available"
        assert result.diagnostic.outcome == "no_details"


def test_forwarding_provider_retains_finish_reason_and_recovers_without_raw_payload(
    outlook_state: AgentState,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    messages = iter(
        [
            AIMessage(content=SECRET, response_metadata={"finish_reason": "stop"}),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "FuturesReferenceOutlook",
                        "args": payload(snapshot()),
                        "id": SECRET,
                    }
                ],
            ),
        ]
    )

    def generate(*_args: object, **_kwargs: object) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=next(messages))])

    monkeypatch.setattr(DeepSeekChatOpenAI, "_generate", generate)
    model = DeepSeekChatOpenAI(model="deepseek-reasoner", api_key="test-key")
    result = create_futures_outlook(model)(outlook_state)

    assert result.outlook is not None and result.outlook.status == "available"
    assert result.diagnostic.outcome == "recovered"
    assert [(f.stage, f.finish_reason) for f in result.diagnostic.failures] == [
        ("missing_structured_output", "stop"),
    ]
    assert SECRET not in result.model_dump_json()
    assert SECRET not in caplog.text


def test_raw_binding_type_error_does_not_fall_back_to_legacy_binding(
    outlook_state: AgentState,
) -> None:
    class BrokenModel(EnvelopeModel):
        def with_structured_output(
            self, schema: type[FuturesReferenceOutlook], *, include_raw: bool = False
        ) -> EnvelopeModel:
            self.bindings.append(include_raw)
            raise TypeError(SECRET)

    model = BrokenModel(iter([]))
    result = create_futures_outlook(model)(outlook_state)

    assert model.bindings == [True] and not model.prompts
    assert result.outlook is not None and result.outlook.unavailable_reason == "generation_failed"
    assert [(f.stage, f.exception_class) for f in result.diagnostic.failures] == [
        ("binding", "TypeError"),
    ]


def test_kwargs_only_stub_keeps_legacy_empty_result(outlook_state: AgentState) -> None:
    class LegacyModel:
        def with_structured_output(
            self, schema: type[FuturesReferenceOutlook], **kwargs: bool
        ) -> "LegacyModel":
            assert not kwargs
            return self

        def invoke(self, prompt: str) -> None:
            return None

    result = create_futures_outlook(LegacyModel())(outlook_state)

    assert result.outlook is not None and result.outlook.unavailable_reason == "generation_failed"
    assert [(f.stage, f.finish_reason) for f in result.diagnostic.failures] == [
        ("empty_result", None),
        ("empty_result", None),
    ]
