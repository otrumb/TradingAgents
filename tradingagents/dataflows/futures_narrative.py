"""Lexical checks for reference-only Futures prose; not semantic enforcement."""

import re
from typing import Final
from unicodedata import normalize

_EVIDENCE_TERMS: Final = re.compile(
    r"\b(?:1h|4h|24h|1d|7d|1[–-]4h|4[–-]24h|1[–-]7d|EMA20|EMA50|RSI(?:14)?|ATR14|MA20)\b",
    re.I,
)
_LINK: Final = re.compile(r"(?:https?\s*(?::|/)|www\s*\.|mailto\s*:|//)", re.I)
_EXECUTION_TERMS: Final = re.compile(r"\b(?:stop[- ]loss|take[- ]profit|leverage|đòn bẩy)\b", re.I)
# Anchor commands at clause starts, not mentions after words like "avoid" or "consider".
_ORDER_COMMAND: Final = re.compile(
    r"(?:^|[.!?,;:—]|\b(?:then|thì|rồi)\b)\s*[\"“‘']?\s*"
    r"(?:(?:please|you (?:should|must)|hãy|nên)\s+)?"
    r"(?:"
    r"(?:buy|sell)\b(?![- ](?:side|pressure|volume|interest|flow|imbalance|signals?)\b)|"
    r"(?:open|enter|close|take) (?:an? |the |your )?(?:(?:long|short)(?: position)?|position)\b|"
    r"(?:go (?:long|short)|(?:place|submit|execute|cancel) (?:an? |the )?(?:market |limit )?order)\b|"
    r"(?:vào|mở|đóng|thoát) (?:lệnh|(?:vị thế )?(?:long|short)|vị thế)\b|"
    r"(?:đặt|hủy) lệnh\b|"
    r"(?:mua|bán)\b(?: (?:(?:ngay|luôn|lập tức|khi)\b|(?-i:[A-Z]{2,})\b)|(?=[.!?]|$))"
    r")",
    re.I,
)


def has_unsafe_futures_language(value: str) -> bool:
    text = " ".join(normalize("NFC", value).split())
    return bool(_LINK.search(text) or _EXECUTION_TERMS.search(text) or _ORDER_COMMAND.search(text))


def has_unsupported_futures_number(value: str) -> bool:
    return any(char.isnumeric() for char in _EVIDENCE_TERMS.sub("", value))
