from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal

from tradingagents.crypto_pattern_report import PatternEvidence
from tradingagents.dataflows.crypto_chart_models import (
    CHART_DETECTOR_VERSION,
    CHART_IDS,
    ChartId,
    ChartPatternEvent,
)
from tradingagents.dataflows.crypto_chart_runtime import evaluate_charts
from tradingagents.dataflows.crypto_double_turn import DoubleTurnInput
from tradingagents.dataflows.crypto_models import Metric
from tradingagents.dataflows.crypto_pattern_identity import PatternStreamKey
from tradingagents.dataflows.crypto_pattern_models import CryptoPatternEvidence
from tradingagents.dataflows.crypto_watch_models import (
    DURATIONS,
    FRESHNESS,
    WatchCandle,
    WatchDecision,
    WatchSnapshot,
)
from tradingagents.report_futures_mark import (
    compact_price,
    mark_display_price,
    price_distance,
    price_side,
)
from tradingagents.report_futures_reactions import FixedReference, render_recent_reactions
from tradingagents.report_language import ReportLanguage, label
from tradingagents.report_prior_levels import PriorLevelObservation


def rolling_levels(candles: tuple[WatchCandle, ...]) -> tuple[Decimal, Decimal]:
    """Return support and resistance from the 20 bars before the reference close."""
    prior = candles[-21:-1]
    return min(c.low for c in prior), max(c.high for c in prior)


def _closed_contiguous(bars: tuple[WatchCandle, ...], cutoff: datetime) -> bool:
    return all(bar.finality == "closed" and bar.close_time < cutoff for bar in bars) and all(
        right.open_time - left.open_time == DURATIONS[left.interval]
        for left, right in zip(bars, bars[1:], strict=False)
    )


def _neckline_references(
    snapshot: WatchSnapshot, language: ReportLanguage, evidence: CryptoPatternEvidence | None
) -> tuple[FixedReference, ...]:
    cutoff = snapshot.cutoff
    observed = snapshot.observable_at
    hour = snapshot.series[2]
    if (
        cutoff is None
        or observed is None
        or hour.failure is not None
        or not hour.candles
        or hour.candles[-1].close_time >= cutoff
    ):
        return ()
    if evidence is not None and (
        evidence.asset != snapshot.asset
        or evidence.analysis_date != (snapshot.as_of.date() if snapshot.as_of else None)
    ):
        return ()

    levels: dict[tuple[ChartId, Decimal], list[ChartPatternEvent]] = {}
    for series in snapshot.series[1:]:
        bars = series.candles
        if (
            series.failure is not None
            or not bars
            or any(bar.interval != series.interval for bar in bars)
            or not _closed_contiguous(bars, cutoff)
        ):
            continue
        stream = None
        if evidence is not None:
            stream = next(
                (
                    row
                    for row in evidence.streams
                    if row.asset == snapshot.asset
                    and row.market == "perpetual"
                    and row.timeframe == series.interval
                ),
                None,
            )
            if (
                stream is None
                or stream.status != "ok"
                or stream.failure is not None
                or stream.bar_state
                != ("historical_confirmed" if snapshot.as_of else "realtime_confirmed")
                or stream.provenance.source != "binance"
                or stream.provenance.endpoint != snapshot.endpoint
                or stream.provenance.chart_detector_version != CHART_DETECTOR_VERSION
                or stream.provenance.retrieved_at != observed
                or (stream.bar_count, stream.first_bar_at, stream.last_bar_at)
                != (len(bars), bars[0].close_time, bars[-1].close_time)
            ):
                continue
        key = PatternStreamKey(asset=snapshot.asset, market="perpetual", timeframe=series.interval)
        # Replay verifies actual geometry and the first valid crossing, not just a matching price.
        events, coverage = evaluate_charts(
            DoubleTurnInput(series.interval, bars, bars[-1].close_time), key, observed
        )
        if coverage.error:
            continue
        for kind in CHART_IDS:
            latest = max(
                (
                    event
                    for event in events
                    if event.pattern_id == kind
                    and event.status == "confirmed"
                    and event.signal_at < cutoff
                    and (stream is None or event in stream.events)
                ),
                key=lambda event: event.signal_at,
                default=None,
            )
            if latest is not None:
                levels.setdefault((kind, latest.neckline), []).append(latest)

    # Stable ties: 4h before 1h, bottom before top within a timeframe.
    references = []
    for (kind, level), events in levels.items():
        timeframe = "/".join(sorted(event.timeframe for event in events))
        en, vi = _NECKLINE_NAMES[kind]
        references.append(
            FixedReference(
                level,
                label(
                    language,
                    f"confirmed {timeframe} {en} neckline",
                    f"đường cổ {vi} {timeframe} đã xác nhận",
                ),
                max(event.signal_at for event in events) + timedelta(milliseconds=1),
            )
        )
    return tuple(references)


_NECKLINE_NAMES: dict[ChartId, tuple[str, str]] = {
    "chart.double_bottom": ("double-bottom", "hai đáy"),
    "chart.double_top": ("double-top", "hai đỉnh"),
}


def nearest_neckline(snapshot: WatchSnapshot, language: ReportLanguage) -> FixedReference | None:
    """Select a same-run confirmed neckline without Spot or stored pattern evidence."""
    references = _neckline_references(snapshot, language, None)
    if not references:
        return None
    close = snapshot.series[2].candles[-1].close
    return min(references, key=lambda item: Decimal(price_distance(close, item.level)))


def render_4h_progress(watch: WatchDecision, language: ReportLanguage) -> list[str]:
    from tradingagents.dataflows.crypto_watch_report import render_watch_condition

    names = {
        "long:close_above_ema20": ("close above EMA20", "giá đóng trên EMA20"),
        "long:close_above_previous_high": (
            "close above previous candle high",
            "giá đóng trên đỉnh nến trước",
        ),
        "long:min_pullback_low_minus_own_ema20": (
            "one of prior 3 lows at or below its own EMA20",
            "ít nhất 1 trong 3 đáy nến trước không cao hơn EMA20 của chính nến đó",
        ),
        "short:close_below_ema20": ("close below EMA20", "giá đóng dưới EMA20"),
        "short:close_below_previous_low": (
            "close below previous candle low",
            "giá đóng dưới đáy nến trước",
        ),
        "short:max_pullback_high_minus_own_ema20": (
            "one of prior 3 highs at or above its own EMA20",
            "ít nhất 1 trong 3 đỉnh nến trước không thấp hơn EMA20 của chính nến đó",
        ),
    }
    progress = []
    for side in ("Long", "Short"):
        conditions = [
            c
            for c in watch.conditions
            if c.interval == "4h" and c.name.startswith(f"{side.lower()}:")
        ]
        if not conditions:
            continue
        failed = "; ".join(
            f"{label(language, *names[c.name])} ({render_watch_condition(c, language)})"
            for c in conditions
            if not c.met
        ) or label(language, "none", "không có")
        count = f"{sum(c.met for c in conditions)}/{len(conditions)}"
        progress.append(
            label(
                language,
                f"- 4h {side}: {count} checks passed; failed: {failed}.",
                f"- 4h {side}: đạt {count} điều kiện; chưa đạt: {failed}.",
            )
        )
    return progress


@dataclass(frozen=True, slots=True)
class ObservationEvidence:
    watch: WatchDecision
    patterns: PatternEvidence | None
    prior: PriorLevelObservation | None
    mark: Metric | None


def _signed_side(
    price: Decimal,
    level: Decimal,
    language: ReportLanguage,
    *,
    trim: bool = False,
    compact: bool = False,
) -> str:
    sign = "+" if price > level else "−" if price < level else ""
    distance = price_distance(price, level)
    if compact:
        distance = compact_price(Decimal(distance), language)
    elif trim and "." in distance:
        distance = distance.rstrip("0").rstrip(".")
    return f"{price_side(price, level, language)} ({sign}{distance} USDT)"


def _evaluated_levels(
    watch: WatchDecision, bars: tuple[WatchCandle, ...]
) -> tuple[Decimal | None, Decimal | None]:
    if not watch.conditions:
        return rolling_levels(bars)
    latest = bars[-1]
    levels = {
        (c.name, c.comparison): c.threshold
        for c in watch.conditions
        if c.interval == "1h" and c.as_of == latest.close_time and c.observed == latest.close
    }
    return (
        levels.get(("short:close_below_prior_20_low", "<")),
        levels.get(("long:close_above_prior_20_high", ">")),
    )


@dataclass(frozen=True, slots=True)
class _ReactionInputs:
    anchor: Decimal
    projected: tuple[Decimal, Decimal]
    fixed: tuple[FixedReference, ...]


def _bracketed_reactions(inputs: _ReactionInputs, language: ReportLanguage) -> list[str]:
    lower, upper = inputs.projected
    anchor = inputs.anchor
    levels = (
        (lower, label(language, "rolling downside gate", "ngưỡng dưới cuốn chiếu")),
        (upper, label(language, "rolling upside gate", "ngưỡng trên cuốn chiếu")),
        *((reference.level, reference.title) for reference in inputs.fixed),
    )
    lines = []
    for long in (True, False):
        side = "Long" if long else "Short"
        nearest = (max if long else min)(
            (row for row in levels if (row[0] <= anchor if long else row[0] >= anchor)),
            key=lambda row: row[0],
            default=None,
        )
        if nearest is None:
            missing = label(
                language,
                "No authenticated reaction level on this side of the anchor.",
                "Không có mốc phản ứng đã kiểm chứng ở phía này của giá tham chiếu.",
            )
            lines.append(f"  - {side}: {missing}")
            continue
        level, title = nearest
        display = compact_price(level, language)
        confirm, invalidate = (">", "≤") if long else ("<", "≥")
        crossed_gate = level == upper < anchor if long else level == lower > anchor
        if crossed_gate:
            reaction = label(
                language,
                f"require a finalized 1h close {confirm} {display}, then a 1h retest of the gate "
                f"with a close {confirm} {display}",
                f"cần nến 1h đóng {confirm} {display}, sau đó nến 1h thử lại ngưỡng "
                f"và đóng {confirm} {display}",
            )
        else:
            reaction_name = (
                label(language, "bounce", "bật lên")
                if long
                else label(language, "rejection", "từ chối")
            )
            reaction = label(
                language,
                f"watch for a {reaction_name} only if 1h tests the level and closes {confirm} {display}",
                f"chỉ theo dõi phản ứng {reaction_name} nếu nến 1h thử mốc và đóng {confirm} {display}",
            )
        invalidation = label(
            language,
            f"invalidated by a later 1h close {invalidate} {display}",
            f"mất hiệu lực nếu nến 1h sau đó đóng {invalidate} {display}",
        )
        relation = _signed_side(anchor, level, language, compact=True)
        anchor_label = label(language, "anchor", "giá tham chiếu")
        lines.append(
            f"  - {side}: {title} {display} ({anchor_label} {relation}); {reaction}; {invalidation}."
        )
    return lines


def _threshold_lines(
    bars: tuple[WatchCandle, ...],
    evidence: ObservationEvidence,
    language: ReportLanguage,
    projected: tuple[Decimal, Decimal],
    *,
    compact: bool = False,
) -> list[str]:
    def display(value: Decimal) -> str:
        return compact_price(value, language) if compact else f"{value:f}"

    evaluated = _evaluated_levels(evidence.watch, bars)
    evaluated_title = (
        label(
            language,
            "Evaluated 1h Watch (prior 20 closed bars, excluding latest)",
            "Watch 1h đã đánh giá (20 nến đóng trước nến mới nhất)",
        )
        if evidence.watch.conditions
        else label(
            language,
            "Legacy 1h evidence (prior 20 closed bars; price checks only, not an evaluated Watch)",
            "Dữ liệu 1h cũ (20 nến đóng trước nến mới nhất; chỉ đối chiếu giá, không phải kết quả Watch)",
        )
    )
    projected_title = label(
        language,
        "Next projected 1h thresholds (last 20 closed bars, including latest; not a signal)",
        "Ngưỡng 1h dự phóng kế tiếp (20 nến đóng gần nhất gồm nến mới nhất; không phải tín hiệu)",
    )
    unavailable = label(language, "unavailable", "chưa có dữ liệu")
    lines = []
    for title, (lower, upper) in ((evaluated_title, evaluated), (projected_title, projected)):
        long = f"> {display(upper)}" if upper is not None else unavailable
        short = f"< {display(lower)}" if lower is not None else unavailable
        lines.append(f"  - {title}: Long {long}; Short {short}.")

    mark = evidence.mark
    close = bars[-1].close
    if mark is None or mark.value is None or mark.observed_at is None:
        return lines
    opposite: dict[Decimal, list[str]] = {}
    for levels, name in (
        (
            evaluated,
            label(language, "evaluated", "đã đánh giá")
            if evidence.watch.conditions
            else label(language, "legacy", "dữ liệu cũ"),
        ),
        (projected, label(language, "next projected", "dự phóng kế tiếp")),
    ):
        for side, level in zip(("Short", "Long"), levels, strict=True):
            if level is not None and (mark.value < level < close or close < level < mark.value):
                opposite.setdefault(level, []).append(f"{side} {name}")
    if opposite:
        title = label(language, "Mark and close on opposite sides", "Mark và giá đóng ở hai phía")
        comparisons = "; ".join(
            f"{' / '.join(names)} {display(level)} "
            f"({label(language, 'close', 'giá đóng')} {_signed_side(close, level, language, trim=True, compact=compact)}; "
            f"mark {_signed_side(mark.value, level, language, trim=True, compact=compact)})"
            for level, names in opposite.items()
        )
        lines.append(f"  - **{title}:** {comparisons}.")
    return lines


def _nearby_4h_reference(
    snapshot: WatchSnapshot,
    watch: WatchDecision,
    language: ReportLanguage,
    *,
    compact: bool = False,
) -> str:
    bars = snapshot.series[1].candles
    cutoff = snapshot.cutoff
    if (
        watch.statuses[1] != "ok"
        or not bars
        or cutoff is None
        or not _closed_contiguous(bars[-2:], cutoff)
    ):
        return ""
    latest = bars[-1]
    names = {
        "close_above_previous_high": ("previous candle high", "đỉnh nến trước"),
        "close_below_previous_low": ("previous candle low", "đáy nến trước"),
        "close_above_ema20": ("EMA20", "EMA20"),
        "close_below_ema20": ("EMA20", "EMA20"),
    }
    close = snapshot.series[2].candles[-1].close
    candidates = (
        (condition.threshold, names[name])
        for condition in watch.conditions
        if condition.interval == "4h"
        and condition.as_of == latest.close_time
        and condition.observed == latest.close
        and (name := condition.name.partition(":")[2]) in names
    )
    nearest = min(
        candidates, key=lambda item: Decimal(price_distance(close, item[0])), default=None
    )
    if nearest is None:
        return ""
    level, title = nearest
    heading = label(language, "Nearby 4h reference", "Mốc tham chiếu 4h gần nhất")
    note = label(
        language,
        "observation only; not a frozen level, rolling threshold, or stop",
        "chỉ quan sát; không phải mốc cố định, ngưỡng cuốn chiếu hay dừng lỗ",
    )
    rounded = f"{level:.2f}" if compact or title[0] == "EMA20" else f"{level:f}"
    price = compact_price(level, language) if compact else rounded
    displayed = Decimal(rounded)
    approximation = "≈" if displayed != level and (not compact or displayed != 0) else ""
    return f"  - {heading}: {label(language, *title)} {approximation}{price} ({note})."


def _advisor_4h_range(
    snapshot: WatchSnapshot, evidence: ObservationEvidence, language: ReportLanguage
) -> str:
    four = snapshot.series[1]
    cutoff = snapshot.cutoff
    watch = evidence.watch
    if watch.statuses[1] != "ok" or four.failure is not None or not four.candles or cutoff is None:
        return ""
    candle = four.candles[-1]
    if (
        not _closed_contiguous((candle,), cutoff)
        or cutoff - candle.close_time > FRESHNESS["4h"]
        or candle.close_time != watch.latest_close_times[1]
        or candle.close != watch.latest_closes[1]
        or (
            four.decision_window_start is not None and candle.open_time < four.decision_window_start
        )
    ):
        return ""

    title = label(
        language,
        "Latest finalized 4h candle (reference only)",
        "Nến 4h đã chốt gần nhất (chỉ tham khảo)",
    )
    headers = [
        label(language, "Low (USDT)", "Đáy (USDT)"),
        label(language, "High (USDT)", "Đỉnh (USDT)"),
    ]
    levels = candle.low, candle.high
    values = [compact_price(level, language) for level in levels]
    # Report composition supplies only an eligible same-run mark, never the fallback close.
    mark = evidence.mark
    if (
        mark is not None
        and mark.value is not None
        and mark.observed_at is not None
        and mark.observed_at > candle.close_time
    ):
        headers.extend(
            (
                label(language, "Mark vs low", "Mark so với đáy"),
                label(language, "Mark vs high", "Mark so với đỉnh"),
            )
        )
        values.extend(_signed_side(mark.value, level, language, compact=True) for level in levels)
    rows = (headers, ["---"] * len(headers), values)
    table = "\n".join("| " + " | ".join(row) + " |" for row in rows)
    return f"\n**{title}**\n\n{table}\n"


def render_observation_group(
    snapshot: WatchSnapshot,
    evidence: ObservationEvidence,
    language: ReportLanguage,
    *,
    advisor: bool = False,
) -> str:
    hour = snapshot.series[2]
    candles = hour.candles
    cutoff = snapshot.cutoff
    if (
        evidence.watch.statuses[2] != "ok"
        or hour.failure is not None
        or cutoff is None
        or len(candles) < 21
        or not _closed_contiguous(candles[-21:], cutoff)
        or cutoff - candles[-1].close_time > FRESHNESS["1h"]
        or (
            hour.decision_window_start is not None
            and candles[-21].open_time < hour.decision_window_start
        )
    ):
        return ""
    latest = candles[-1]
    window = candles[-20:]
    projected = min(bar.low for bar in window), max(bar.high for bar in window)
    prior = evidence.prior
    unavailable = label(language, "unavailable", "chưa có dữ liệu")
    frozen = unavailable
    candidates: list[FixedReference] = []
    if (
        prior is not None
        and prior.status == "available"
        and prior.observation_end == latest.close_time
        and prior.support is not None
        and prior.resistance is not None
    ):
        support, resistance = prior.support.level, prior.resistance.level
        candidates.extend(
            FixedReference(level, label(language, en, vi), prior.observation_start)
            for level, en, vi in (
                (support, "frozen prior support", "hỗ trợ cũ cố định"),
                (resistance, "frozen prior resistance", "kháng cự cũ cố định"),
            )
        )
        frozen = label(
            language,
            f"support {support:f}; resistance {resistance:f} (close {_signed_side(latest.close, resistance, language)})",
            f"hỗ trợ {support:f}; kháng cự {resistance:f} (giá đóng {_signed_side(latest.close, resistance, language)})",
        )
    necklines = (
        _neckline_references(snapshot, language, evidence.patterns)
        if isinstance(evidence.patterns, CryptoPatternEvidence)
        else ()
    )
    neckline = min(
        necklines, key=lambda item: Decimal(price_distance(latest.close, item.level)), default=None
    )
    close_label = label(language, "Finalized 1h close", "Giá đóng nến 1h đã chốt")
    mark = evidence.mark
    mark_text = ""
    mark_price = None
    if mark is not None and mark.value is not None and mark.observed_at is not None:
        mark_price = mark_display_price(mark.value)
        stamp = mark.observed_at.astimezone(UTC).isoformat()
        mark_label = label(language, "Later mark", "Mark sau nến đóng")
        display = compact_price(mark_price, language) if advisor else f"{mark_price:f}"
        mark_text = f"; {mark_label} {display} (premiumIndex; {stamp})"
    if advisor:
        if candidates:
            nearby = min(candidates, key=lambda item: abs(latest.close - item.level))
            if latest.close <= candidates[0].level:
                nearby = candidates[0]
            elif latest.close >= candidates[1].level:
                nearby = candidates[1]
            side = _signed_side(latest.close, nearby.level, language, compact=True)
            title = label(language, "Prior frozen reference", "Mốc cố định lần trước")
            close = label(language, "close", "giá đóng")
            reference = f"  - {title}: {nearby.title} {compact_price(nearby.level, language)} USDT; {close} {side}."
        elif neckline is not None:
            side = _signed_side(latest.close, neckline.level, language, compact=True)
            title = label(language, "Nearby confirmed structure", "Cấu trúc đã xác nhận gần nhất")
            reference = f"  - {title}: {neckline.title} {compact_price(neckline.level, language)} USDT; {label(language, 'close', 'giá đóng')} {side}."
        else:
            reference = _nearby_4h_reference(snapshot, evidence.watch, language, compact=True)
        heading = label(
            language,
            "Nearby Futures reactions (conditional; reference only, not orders)",
            "Phản ứng Futures quanh giá tham chiếu (có điều kiện; không phải lệnh)",
        )
        note = (
            label(language, "mark is not candle confirmation", "mark không xác nhận bằng nến đóng")
            if mark_text
            else label(language, "close is the anchor", "dùng giá đóng làm mốc so sánh")
        )
        observation = (
            f"  - {close_label} {compact_price(latest.close, language)}{mark_text} ({note})."
        )
        anchor = mark_price if mark_price is not None else latest.close
        fixed = (*candidates, *necklines)
        return "\n".join(
            filter(
                None,
                (
                    f"- **{heading}:**",
                    observation,
                    *_bracketed_reactions(_ReactionInputs(anchor, projected, fixed), language),
                    reference,
                    *_threshold_lines(candles, evidence, language, projected, compact=True),
                    _advisor_4h_range(snapshot, evidence, language),
                ),
            )
        )
    nearest = neckline or min(
        candidates, key=lambda item: Decimal(price_distance(latest.close, item.level)), default=None
    )
    observation = f"  - {close_label} {latest.close:f}"
    reactions = ""
    if nearest is not None:
        heading = (
            label(language, "Nearby neckline reference", "Mốc tham chiếu đường cổ gần nhất")
            if neckline is not None
            else label(language, "Nearest frozen reference", "Mốc cố định gần nhất")
        )
        level = nearest.level
        observation = f"  - {heading}: {nearest.title} {level:f}; {close_label} {latest.close:f} {_signed_side(latest.close, level, language)}"
        reactions = render_recent_reactions(
            nearest, candles, language, cutoff=cutoff, compact="summary"
        )
    observation += mark_text
    if mark_price is not None and nearest is not None:
        observation += f" {_signed_side(mark_price, nearest.level, language)}"
    return "\n".join(
        line
        for line in (
            "- "
            + label(
                language,
                "**Futures observation (reference only)**",
                "**Quan sát Futures (chỉ tham khảo)**",
            ),
            f"{observation}.",
            reactions,
            _nearby_4h_reference(snapshot, evidence.watch, language),
            "  - "
            + label(language, "Previous frozen 1h reference", "Mốc 1h cố định từ báo cáo trước")
            + f": {frozen}.",
            *_threshold_lines(candles, evidence, language, projected),
            "  - "
            + label(
                language,
                "Price observations only; reactions are not signals. No retest assessed or entry inferred.",
                "Chỉ quan sát giá; các phản ứng không phải tín hiệu. Không đánh giá retest hay suy ra điểm vào.",
            ),
        )
        if line
    )
