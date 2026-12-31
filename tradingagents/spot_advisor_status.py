import re
from enum import StrEnum
from html import escape
from typing import Final, Self

from pydantic import BaseModel, ConfigDict

_LINK: Final = re.compile(r"(?:https?:|www\.|mailto:)", re.I)
_SENTENCE_BREAK: Final = re.compile(r"(?<!\b\w\.\w\.)(?<=[.!?])\s+")
_PROSE_LIMIT: Final = 320


class SpotAdvisorDiagnostic(StrEnum):
    STRUCTURED_UNAVAILABLE = "structured_unavailable"
    STRUCTURED_EMPTY = "structured_empty"
    STRUCTURED_SCHEMA_FAILURE = "structured_schema_failure"
    STRUCTURED_FAILED = "structured_failed"
    NO_USABLE_ADVICE = "no_usable_advice"
    FILTERED_ADVICE = "filtered_advice"
    SUCCESS = "success"


class SpotAdvisorDiagnosticEvidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    outcome: SpotAdvisorDiagnostic

    @classmethod
    def from_state_code(cls, code: str | None) -> Self | None:
        if not code:
            return None
        try:
            outcome = SpotAdvisorDiagnostic(code)
        except ValueError:
            return None
        return cls(outcome=outcome)


def spot_advisor_display_text(value: str | None) -> str:
    """Render a validated SpotAdvisor field as safe reference prose, or omit it."""
    sentences: list[str] = []
    remaining = _PROSE_LIMIT
    for sentence in _SENTENCE_BREAK.split(" ".join((value or "").split())):
        if (
            not sentence
            or _LINK.search(sentence)
            or any(char in "{}[]`<>*\\%‰‱" or char.isnumeric() for char in sentence)
        ):
            break
        text = escape(sentence).replace("_", "&#95;").replace("|", "&#124;")
        if len(text) > remaining:
            break
        sentences.append(text)
        remaining -= len(text) + 1
    return " ".join(sentences)
