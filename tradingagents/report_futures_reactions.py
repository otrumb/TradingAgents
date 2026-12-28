from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from typing import Final, Literal

from tradingagents.dataflows.crypto_watch_models import DURATIONS, WatchCandle
from tradingagents.report_futures_mark import price_side
from tradingagents.report_language import ReportLanguage, label

_RECENT_HOURS: Final = 4
_ICT: Final = timezone(timedelta(hours=7))


@dataclass(frozen=True, slots=True)
class FixedReference:
    level: Decimal
    title: str
    reaction_start: datetime | None


class _Reaction(Enum):
    REJECTION = ("rejection", "rejections", "lần bị từ chối", "O,C < level < H", "O,C < mốc < H")
    BOUNCE = ("bounce", "bounces", "lần bật lên", "L < level < O,C", "L < mốc < O,C")
    CROSS_DOWN = ("cross down", "crosses down", "lần cắt xuống", "C < level < O", "C < mốc < O")
    CROSS_UP = ("cross up", "crosses up", "lần cắt lên", "O < level < C", "O < mốc < C")
    CLOSE_EQUAL = ("close at level", "closes at level", "lần đóng đúng mốc", "C = level", "C = mốc")
    OPEN_EQUAL = ("open at level", "opens at level", "lần mở đúng mốc", "O = level", "O = mốc")
    EXACT_TOUCH = (
        "exact touch",
        "exact touches",
        "lần chạm đúng mốc",
        "H or L = level",
        "H hoặc L = mốc",
    )


def _classify(bar: WatchCandle, level: Decimal) -> _Reaction | None:
    """Give body equality priority over directional comparisons, then wick-only touches."""
    if bar.close == level:
        return _Reaction.CLOSE_EQUAL
    if bar.open == level:
        return _Reaction.OPEN_EQUAL
    if bar.close < level < bar.open:
        return _Reaction.CROSS_DOWN
    if bar.open < level < bar.close:
        return _Reaction.CROSS_UP
    if max(bar.open, bar.close) < level < bar.high:
        return _Reaction.REJECTION
    if bar.low < level < min(bar.open, bar.close):
        return _Reaction.BOUNCE
    if level in (bar.high, bar.low):
        return _Reaction.EXACT_TOUCH
    return None


def _hour_end_ict(bar: WatchCandle) -> str:
    end = bar.open_time + DURATIONS["1h"]
    return end.astimezone(_ICT).isoformat(timespec="minutes")


def render_recent_reactions(
    reference: FixedReference,
    candles: tuple[WatchCandle, ...],
    language: ReportLanguage,
    *,
    cutoff: datetime | None = None,
    compact: bool | Literal["summary"] = False,
) -> str:
    """Render detailed counts, CLI compact counts, or summary counts with latest event."""
    cli = compact is True
    summary = compact == "summary"
    heading = label(language, "Recent reactions", "Phản ứng gần đây")
    prefix = "- " if cli else "  - "
    unavailable = label(language, "data unavailable", "không có dữ liệu")
    start = reference.reaction_start
    if start is None:
        return f"{prefix}{heading}: {unavailable}."
    hour = DURATIONS["1h"]
    first_close = start + hour - timedelta(milliseconds=1)
    bars = tuple(bar for bar in candles if bar.open_time >= start)
    if not bars and cutoff is not None and cutoff <= first_close:
        waiting = label(
            language,
            "waiting for the first finalized 1h bar after confirmation",
            "đang chờ nến 1h đầu tiên đóng sau xác nhận",
        )
        return f"{prefix}{heading}: {waiting}."
    if (
        not bars
        or any(bar.open_time != start + index * hour for index, bar in enumerate(bars))
        or (cutoff is not None and not bars[-1].close_time < cutoff <= bars[-1].close_time + hour)
    ):
        if cli:
            unavailable = label(
                language, "data unavailable (gap or missing bars)", "thiếu dữ liệu (nến bị khuyết)"
            )
        return f"{prefix}{heading}: {unavailable}."
    recent = bars[-_RECENT_HOURS:]
    level = reference.level
    events = tuple((bar, kind) for bar in recent if (kind := _classify(bar, level)) is not None)
    counts = []
    for kind in _Reaction:
        count = sum(event == kind for _, event in events)
        singular, plural, vi, rule, vi_rule = kind.value
        name = singular if count == 1 else plural
        if compact:
            if count:
                counts.append(label(language, f"{count} {name}", f"{count} {vi}"))
            continue
        counts.append(
            label(
                language,
                f"{count} {name} ({rule})",
                f"{count} {vi} ({vi_rule})",
            )
        )
    observed = "; ".join(counts) or label(language, "0 events observed", "ghi nhận 0 sự kiện")
    if cli:
        zone = UTC if language == "en" else _ICT
        zone_name = label(language, "UTC", "ICT (UTC+7)")
        first, last = (
            (bar.open_time + hour).astimezone(zone).strftime("%Y-%m-%d %H:%M")
            for bar in (recent[0], recent[-1])
        )
        window = first if first == last else f"{first}–{last}"
        scope = label(language, f"{len(recent)} closed 1h bars", f"{len(recent)} nến 1h đã đóng")
        return f"- {heading} ({scope}; {window} {zone_name}): {observed}."
    if summary:
        scope = label(
            language,
            f"last {len(recent)} finalized 1h bars",
            f"{len(recent)} nến 1h đã đóng gần nhất",
        )
        text = f"{heading} ({scope}): {observed}"
    else:
        start_stamp, end_stamp = _hour_end_ict(recent[0]), _hour_end_ict(recent[-1])
        text = (
            label(
                language,
                f"{heading} (last {len(recent)} finalized 1h bars, max {_RECENT_HOURS}; "
                f"hour ends {start_stamp} to {end_stamp} ICT; observed OHLC only): ",
                f"{heading} ({len(recent)} nến 1h đã đóng gần nhất, tối đa {_RECENT_HOURS}; "
                f"giờ kết thúc nến {start_stamp} đến {end_stamp} ICT; chỉ đối chiếu OHLC): ",
            )
            + observed
        )
    if events:
        latest, kind = events[-1]
        stamp = _hour_end_ict(latest)
        side = price_side(latest.close, level, language)
        name, _, vi, _, _ = kind.value
        text += label(
            language,
            f"; latest event: {stamp} ICT, {name}, closed {side} level",
            f"; sự kiện mới nhất: {stamp} ICT, {vi.removeprefix('lần ')}, đóng {side} mốc",
        )
    elif not summary:
        text += label(language, "; no events observed", "; không ghi nhận sự kiện")
    return f"  - {text}."
