from collections.abc import Iterator
from dataclasses import dataclass, field

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from tests.test_futures_outlook import payload, snapshot
from tradingagents.agents.futures_outlook import OutlookGenerationDiagnostic, create_futures_outlook
from tradingagents.agents.outlook_structured import OutlookEnvelope
from tradingagents.agents.state import AgentState
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook
from tradingagents.llm_clients.openai_client import DeepSeekChatOpenAI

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
