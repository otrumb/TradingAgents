"""Human public evidence projection; canonical evidence stays in sidecars."""

import json
import re

from pydantic import JsonValue

from tradingagents.dataflows.crypto_models import CryptoContext
from tradingagents.dataflows.crypto_spot_models import SpotPriceContext
from tradingagents.dataflows.symbols import CRYPTO_BASES

_PROSE_ROLES = {
    "Market Analyst",
    "Sentiment Analyst",
    "News Analyst",
    "Fundamentals Analyst",
    "Crypto Context",
    "Bull Researcher",
    "Bear Researcher",
    "Bull Analyst",
    "Bear Analyst",
    "Aggressive Analyst",
    "Conservative Analyst",
    "Neutral Analyst",
}
_WITHHELD = "[Non-authoritative trading recommendation withheld.]"
_HISTORICAL_POSITION = re.compile(
    r"\b(?:were liquidated|was liquidated|had closed)\b"
    r"|\b(?:were|was)\s+(?:long|short)\s+at\b.*\b"
    r"(?:before|prior\s+to)\s+(?:liquidation|liquidations|closing|close)\b",
    re.IGNORECASE,
)
_CRYPTO_NAMES = {"BTC": "Bitcoin", "ETH": "Ethereum", "SOL": "Solana"}
_CRYPTO_ASSET = (
    r"(?:"
    + "|".join(sorted((*CRYPTO_BASES, *_CRYPTO_NAMES.values()), key=len, reverse=True))
    + r")(?:[-/]?(?:USD|USDT|BTC))?"
)
_FACTUAL_POSITION = re.compile(
    rf"\b(?:data\s+(?:showed|shows)|the\s+desk|whales|traders|funds|accounts?)\b.*"
    rf"\b(?:is|are|was|were)\s+(?:long|short)\s+{_CRYPTO_ASSET}\s+at\b",
    re.IGNORECASE,
)
_DIRECT_ACTION = re.compile(
    rf"\b(?:buy|sell|short|long)\s+{_CRYPTO_ASSET}\b"
    rf"|\b(?:I|we)\s+recommend\s+(?:buying|selling|shorting|longing)\s+{_CRYPTO_ASSET}\b",
    re.IGNORECASE,
)
_ACTIONABLE = re.compile(
    rf"\b(?:short|long)\s+(?:{_CRYPTO_ASSET}\s+)?"
    r"(?:at|below|above|on|if|when|around|near)\b"
    r"|\b(?:go|enter|open|initiate|take|consider|recommend)\s+"
    r"(?:(?:a|the)\s+)?(?:long|short(?!\s+(?:interest|squeeze))|position|trade)\b"
    rf"|\b(?:buy|sell|accumulate|add|trim|exit)\s+(?:{_CRYPTO_ASSET}\s+)?"
    r"(?:at|below|above|on|if|when|around|near)\b"
    r"|\b(?:entry|entries|stop(?:[ -]loss)?|target(?:s)?|take[ -]profit)\s*"
    r"(?:price\s*)?(?:[:=@]|(?:at|of|to|below|above)\b|\$?\d)"
    r"|\b(?:set|place|move|use|keep|tighten)\s+(?:(?:a|the|your)\s+)?"
    r"(?:stop|target|leverage)\b"
    r"|\b(?:risk|allocate|size|deploy|commit|invest|limit|cap)\s+"
    r"(?:(?:only|up\s+to|no\s+more\s+than|at\s+most|to|at)\s+)?\d+(?:\.\d+)?\s*%"
    r"|\brisk\s*[:=]\s*\d+(?:\.\d+)?\s*%"
    r"|\b\d+(?:\.\d+)?\s*%\s+(?:of\s+(?:the|your)\s+)?(?:portfolio|capital|equity|account)\b"
    r"|\b(?:position|portfolio)\s+siz(?:e|ing)\s*[:=]"
    r"|\b(?:use|apply|with|at)\s+\d+(?:\.\d+)?\s*[xX]\b"
    r"|\bleverage\s*(?:[:=]|\d)"
    r"|\b(?:trade|trading|execution)\s+(?:plan|setup)\s*:?(?:\s*$)",
    re.IGNORECASE | re.MULTILINE,
)


def _project_recommendations(text: str) -> str:
    """Project prose by line/sentence, but withhold actionable fences/tables whole.

    Numerical market evidence alone never triggers withholding. Structural blocks
    are atomic so removing a plan cannot leave executable rows or broken Markdown.
    """
    lines = text.splitlines(keepends=True)
    output: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        fence = re.match(r"^\s*(`{3,}|~{3,})", line)
        if fence or "|" in line:
            end = index + 1
            if fence:
                closing = rf"^\s*{re.escape(fence[1][0])}{{{len(fence[1])},}}\s*$"
                while end < len(lines):
                    end += 1
                    if re.match(closing, lines[end - 1]):
                        break
            else:
                while end < len(lines) and "|" in lines[end]:
                    end += 1
            block = "".join(lines[index:end])
            # Table headers encode a plan even when values occupy separate rows.
            fields = re.findall(r"\b(?:entry|stop|target|leverage|sizing)\b", block.lower())
            actionable = _ACTIONABLE.search(block) or len(set(fields)) >= 2
            output.append(_WITHHELD + "\n" if actionable else block)
            index = end
            continue
        # Keep factual sentences beside a recommendation, including decimals.
        sentences = re.split(r"(?<=[.!?])(?=\s+\S)", line)
        for sentence in sentences:
            clauses = re.split(
                r"(?<=;)"
                r"|(?=\s+and\s+(?:now\s+)?(?:short|long|buy|sell)\b)",
                sentence,
                flags=re.IGNORECASE,
            )
            expanded = []
            for clause in clauses:
                boundary = re.search(
                    r",(?=\s*(?:(?:now|then)\s+)?(?:short|long|buy|sell)\b)"
                    r"|(?:,?\s+)(?:but|while)\s+(?=(?:(?:now|then)\s+)?"
                    r"(?:short|long|buy|sell)\b)",
                    clause,
                    re.IGNORECASE,
                )
                factual_prefix = clause[: boundary.start() + 1] if boundary else ""
                if boundary and (
                    _HISTORICAL_POSITION.search(factual_prefix)
                    or _FACTUAL_POSITION.search(factual_prefix)
                ):
                    expanded.extend(
                        (clause[: boundary.start() + 1], clause[boundary.start() + 1 :])
                    )
                else:
                    expanded.append(clause)
            for clause in expanded:
                attributed = re.match(
                    r'^\s*>?\s*(?:[A-Z][\w -]*\s+)?(?:said|reported|quoted):?\s+["\u201c]',
                    clause,
                ) and re.search(r"\b(?:were liquidated|was liquidated|had closed)\b", clause)
                historical_position = _HISTORICAL_POSITION.search(clause)
                factual_position = _FACTUAL_POSITION.search(clause)
                if (
                    not attributed
                    and not historical_position
                    and not factual_position
                    and (
                        _DIRECT_ACTION.search(clause.replace("*", "").replace("`", ""))
                        or _ACTIONABLE.search(clause.replace("*", "").replace("`", ""))
                    )
                ):
                    leading = re.match(r"[ \t]*", clause)[0]
                    output.append(leading + _WITHHELD + ("\n" if clause.endswith("\n") else " "))
                else:
                    output.append(clause)
        index += 1
    # Adjacent plan lines become one neutral block, also on a second projection.
    return re.sub(
        rf"{re.escape(_WITHHELD)}(?:\s*{re.escape(_WITHHELD)})+",
        _WITHHELD,
        "".join(output),
    ).strip()


def project_crypto_prose(text: str, role: str) -> str:
    """Keep first whitespace-equal prose per section, in original claim order.

    Role labels duplicate the report's agent heading. Strip only that role's
    line prefixes; never strip a quoted opposing role. Deduplicate only complete
    whitespace-equivalent paragraphs. Withhold executable recommendations from
    public agent prose only; deterministic plans and canonical evidence have
    separate owners. Factual tables and fenced blocks remain intact.
    """
    if role not in _PROSE_ROLES:
        return text
    roles = {role, role.replace("Researcher", "Analyst")}
    prefix = "|".join(re.escape(name) for name in sorted(roles))
    text = re.sub(rf"(?m)^[ \t]*(?:(?:{prefix}):[ \t]*)+", "", text)
    text = re.sub(r"(?m)^([ \t]*)FINAL TRANSACTION PROPOSAL:", r"\1DIRECTIONAL OPINION:", text)
    text = _project_recommendations(text)
    paragraphs: list[str] = []
    seen: set[str] = set()
    in_fence = False
    for paragraph in re.split(r"\n[ \t]*\n", text):
        if not paragraph.strip():
            continue
        # Structural Markdown may repeat rows or delimiters with meaning.
        fenced = in_fence
        for line in paragraph.splitlines():
            if re.match(r"^\s*(?:`{3,}|~{3,})", line):
                fenced = True
                in_fence = not in_fence
        if fenced or "|" in paragraph:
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
                        f"{'  ' * depth}- {key}: "
                        f"{item if item is not None else 'unknown' if key.endswith(('_at', '_time')) else 'unavailable'}"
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
