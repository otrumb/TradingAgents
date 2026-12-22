from collections.abc import Callable
from inspect import Parameter, signature
from typing import Protocol, TypedDict

from langchain_core.messages import AIMessage
from pydantic import BaseModel, JsonValue

from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook
from tradingagents.llm_clients.openai_client import (
    LocalCompatibleChatOpenAI,
    NormalizedChatOpenAI,
)


class OutlookEnvelope(TypedDict):
    raw: AIMessage | None
    parsed: BaseModel | JsonValue
    parsing_error: Exception | None


class StructuredOutlookModel(Protocol):
    def invoke(self, prompt: str) -> BaseModel | JsonValue | OutlookEnvelope: ...


class OutlookModel(Protocol):
    def with_structured_output(
        self, schema: type[FuturesReferenceOutlook]
    ) -> StructuredOutlookModel | None: ...


def supports_outlook_envelope(
    bind: Callable[[type[FuturesReferenceOutlook]], StructuredOutlookModel | None],
) -> bool:
    # These two repository adapters forward **kwargs to ChatOpenAI. Arbitrary
    # **kwargs on other providers or mocks do not prove support.
    implementation = getattr(bind, "__func__", None)
    if (
        implementation is NormalizedChatOpenAI.with_structured_output
        or implementation is LocalCompatibleChatOpenAI.with_structured_output
    ):
        return True
    try:
        parameter = signature(bind).parameters.get("include_raw")
    except (TypeError, ValueError):
        return False
    return parameter is not None and parameter.kind in {
        Parameter.KEYWORD_ONLY,
        Parameter.POSITIONAL_OR_KEYWORD,
    }
