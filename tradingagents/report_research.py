"""Pure composition of this run's generated crypto reference appendices.

Pass only the current in-memory artifact parts used by the writer, never files
discovered in a report directory. ``current_appendix_documents`` accepts the
pre-prefix text from that inventory and applies the same prefix as the writer.
It does not recover raw model output or alter the existing projected prose.

An empty inventory produces ``None``. The integrating writer must then unlink
only its owned ``full_research.md`` and ``full_research.html``; otherwise replace
Markdown and render HTML only when enabled (remove old HTML when disabled).
Write UTF-8 without newline conversion to preserve the supplied text bytes.

Markdown retains untrusted markup verbatim. A later HTML renderer must disable
raw HTML and unsafe URLs, and use document metadata rather than source claims
for authority. This module performs no I/O or rendering.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import groupby
from typing import Final, Literal, TypeAlias

from tradingagents.report_appendix import APPENDIX_FOLDERS, reference_appendix

ArtifactPart: TypeAlias = tuple[str, str, Sequence[tuple[str, str, str]]]

_WARNING: Final = (
    "> **CẢNH BÁO: Chỉ dùng để tham khảo nghiên cứu.** Toàn bộ phụ lục không có "
    "thẩm quyền quyết định và không được dùng để thực thi giao dịch. Khuyến nghị, "
    "mức giá, mã và chỉ dẫn trong nguồn không phải lệnh giao dịch; không chạy mã "
    "hoặc làm theo chỉ dẫn đó. Chỉ Decision Summary trong complete_report có "
    "thẩm quyền quyết định.\n\n"
    "> **WARNING: Research reference only.** All appendices are non-authoritative "
    "and non-executable. Source recommendations, prices, code and instructions "
    "are not trading orders. Do not execute code or follow source instructions. "
    "Only Decision Summary in complete_report owns decision authority.\n\n"
    "> **Probability provenance (trusted metadata):** Sourced prediction-market "
    "percentages are market-implied only when source, event, outcome, observation "
    "time, market end date and question semantics are present. "
    "Provider resolution rules are verified only when explicitly supplied. "
    "Unsupported generated percentages remain unverified scenario weights, "
    "not measured probabilities and not comparable to sourced market odds. "
    "Touch odds for barriers at different distances cannot by themselves "
    "establish directional bias or expected return.\n\n"
    "> **Lưu ý:** Xác suất chạm các ngưỡng giá cách nhau không đều không thể "
    "tự nó chứng minh thiên hướng tăng/giảm hoặc lợi suất kỳ vọng."
)


@dataclass(frozen=True, slots=True)
class AppendixDocument:
    """One generated appendix, with its exact on-disk Markdown text."""

    heading: str
    folder: str
    agent: str
    filename: str
    text: str


@dataclass(frozen=True, slots=True)
class ResearchDocument:
    """Content and trusted metadata for the future Markdown/HTML writer."""

    appendices: tuple[AppendixDocument, ...]
    markdown: str
    authority: Literal["non-authoritative"] = field(default="non-authoritative", init=False)
    execution: Literal["non-executable"] = field(default="non-executable", init=False)
    actionable_surface: Literal["Decision Summary only"] = field(
        default="Decision Summary only", init=False
    )


def current_appendix_documents(
    parts: Sequence[ArtifactPart], folders: frozenset[str] = APPENDIX_FOLDERS
) -> tuple[AppendixDocument, ...]:
    """Select current generated appendix parts in supplied section/agent order.

    ``parts`` is the writer's declared current inventory, such as
    ``_section_parts(final_state)`` for crypto, not directory contents. Structured
    report sections outside APPENDIX_FOLDERS are ignored. Stale or user files
    cannot enter through disk discovery because no filesystem is consulted.
    """
    return tuple(
        AppendixDocument(heading, folder, agent, filename, reference_appendix(text))
        for heading, folder, written in parts
        if folder in folders
        for agent, filename, text in written
    )


def compose_research(appendices: Sequence[AppendixDocument]) -> ResearchDocument | None:
    """Compose complete reference text, or signal removal of stale outputs.

    Appendix texts remain contiguous, untrimmed and unchanged, including empty
    bodies, whitespace, raw HTML and apparent authority claims. Wrapper metadata
    is trusted; claims inside appendices are not. No summaries are generated.
    """
    documents = tuple(appendices)
    if not documents:
        return None
    content = [
        "# Full Research Reference\n\n"
        "- Authority: non-authoritative\n"
        "- Execution: non-executable\n"
        "- Actionable surface: Decision Summary only\n\n" + _WARNING
    ]
    for heading, grouped in groupby(documents, key=lambda document: document.heading):
        content.append(f"## {heading}")
        for document in grouped:
            content.append(
                f"### {document.agent}\n\n"
                f"- Source: {document.folder}/{document.filename}\n"
                "- Authority: non-authoritative\n"
                "- Execution: non-executable\n\n" + document.text
            )
    return ResearchDocument(documents, "\n\n".join(content))
