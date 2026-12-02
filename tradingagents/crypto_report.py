"""Human public evidence projection; canonical evidence stays in sidecars."""

import json
import re

from pydantic import JsonValue

from tradingagents.dataflows.crypto_models import CryptoContext
from tradingagents.dataflows.crypto_spot_models import SpotPriceContext


def project_crypto_prose(text: str, role: str) -> str:
    """Keep first whitespace-equal prose per section, in original claim order.

    Role labels duplicate the report's agent heading. Strip only that role's
    line prefixes; never strip a quoted opposing role. Deduplicate only complete
    whitespace-equivalent paragraphs. Tables and fenced blocks remain intact.
    Only the proposal label changes; opinions and evidence are not rewritten.
    """
    roles = {role, role.replace("Researcher", "Analyst")}
    prefix = "|".join(re.escape(name) for name in sorted(roles))
    text = re.sub(rf"(?m)^[ \t]*(?:(?:{prefix}):[ \t]*)+", "", text)
    text = re.sub(r"(?m)^([ \t]*)FINAL TRANSACTION PROPOSAL:", r"\1DIRECTIONAL OPINION:", text)
    paragraphs: list[str] = []
    seen: set[str] = set()
    for paragraph in re.split(r"\n[ \t]*\n", text):
        if not paragraph.strip():
            continue
        # Structural Markdown may repeat rows or delimiters with meaning.
        if "|" in paragraph or "```" in paragraph or "~~~" in paragraph:
            paragraphs.append(paragraph)
            continue
        key = " ".join(paragraph.split())
        if key not in seen:
            paragraphs.append(paragraph)
            seen.add(key)
    return "\n\n".join(paragraphs)


def _evidence_lines(value: JsonValue, depth: int = 0) -> list[str]:
    """Render summary fields as nested Markdown, without JSON containers."""
    lines = []
    match value:
        case dict():
            for key, item in value.items():
                if isinstance(item, (dict, list)):
                    if item:
                        lines.append(f"{'  ' * depth}- {key}:")
                        lines.extend(_evidence_lines(item, depth + 1))
                else:
                    lines.append(
                        f"{'  ' * depth}- {key}: {item if item is not None else 'unavailable'}"
                    )
        case list():
            for item in value:
                lines.extend(_evidence_lines(item, depth))
        case _:
            lines.append(f"{'  ' * depth}- {value}")
    return lines


def render_public_evidence(spot: SpotPriceContext, context: CryptoContext | None = None) -> str:
    """Use bounded source/option summaries and latest Spot finality only."""
    summary = context.summary().model_dump(mode="json") if context is not None else {}
    summary["spot_prices"] = spot.summary().model_dump(mode="json")
    return "Public crypto evidence (provenance and finality):\n" + "\n".join(
        _evidence_lines(summary)
    )


def without_json_dumps(text: str) -> str:
    """Remove parseable JSON containers, preserving ordinary prose and Markdown.

    Only valid JSON objects/arrays qualify; no transaction prose is rewritten.
    Empty fences left by removed dumps are discarded.
    """
    decoder = json.JSONDecoder()
    pieces = []
    start = 0
    index = 0
    while index < len(text):
        if text[index] in "{[":
            try:
                value, end = decoder.raw_decode(text, index)
            except json.JSONDecodeError:
                index += 1
                continue
            if isinstance(value, (dict, list)):
                pieces.append(text[start:index])
                start = end
                index = end
                continue
        index += 1
    pieces.append(text[start:])
    return re.sub(r"(?m)^(`{3,}|~{3,})(?:json)?[ \t]*\n\s*\1[ \t]*$", "", "".join(pieces)).strip()
