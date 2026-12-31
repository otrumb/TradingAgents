import re
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta, timezone
from html import escape
from typing import Final

from tradingagents.dataflows.crypto_watch_models import INTERVALS, WatchDecision
from tradingagents.dataflows.futures_narrative import (
    has_unsafe_futures_language,
    has_unsupported_futures_number,
)

_LOOKBACK: Final = re.compile(
    r"(?<![\w.,+\-])20 nến (?:đóng )?trước\b|(?<![\w.,+\-])prior 20 (?:closed )?bars\b", re.I
)
_CLOSE_CLOCK: Final = re.compile(
    r"\b(?:(?P<en>1h|4h|1d) (?:bar|candle) closed at|nến (?P<vi>1h|4h|1d) đóng lúc) "
    r"(?P<clock>[0-9]{2}:[0-9]{2}) (?P<zone>UTC|ICT)\b",
    re.I,
)
_CLOCK_ZONES: Final = {"UTC": UTC, "ICT": timezone(timedelta(hours=7))}
_PROSE_LIMIT: Final = 320


def futures_closes(watch: WatchDecision | None) -> dict[str, datetime]:
    """Return raw finalized close stamps from this run's verified Watch."""
    if watch is None:
        return {}
    return {
        interval: stamp
        for interval, stamp, status in zip(
            INTERVALS, watch.latest_close_times, watch.statuses, strict=True
        )
        if stamp is not None and status == "ok"
    }


def safe_futures_lead(value: str, *, closes: Mapping[str, datetime]) -> str:
    """Return escaped contiguous safe lead. Close stamps use the raw Watch convention."""

    def check_clock(match: re.Match[str]) -> str:
        interval = (match["en"] or match["vi"]).lower()
        zone = _CLOCK_ZONES[match["zone"].upper()]
        close = closes.get(interval)
        if close is not None:
            boundary = close + timedelta(milliseconds=1)
            if f"{boundary.astimezone(zone):%H:%M}" == match["clock"]:
                return ""
        return match[0]

    sentences = []
    remaining = _PROSE_LIMIT
    # A rejected condition can change what its tail means.
    for sentence in re.split(r"(?<!\b\w\.\w\.)(?<=[.!?])\s+", " ".join(value.split())):
        if (
            not sentence
            or has_unsafe_futures_language(sentence)
            or any(char in sentence for char in "{}[]`<>*\\%@‰‱")
        ):
            break
        numeric_text = _LOOKBACK.sub("", _CLOSE_CLOCK.sub(check_clock, sentence))
        if has_unsupported_futures_number(numeric_text):
            break
        text = escape(sentence).replace("_", "&#95;").replace("|", "&#124;")
        if len(text) > remaining:
            break
        sentences.append(text)
        remaining -= len(text) + 1
    return " ".join(sentences)
