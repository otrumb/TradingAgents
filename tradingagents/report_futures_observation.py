from dataclasses import dataclass
from datetime import UTC, timedelta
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
    WatchCandle,
    WatchDecision,
    WatchSnapshot,
)
from tradingagents.report_futures_mark import mark_display_price, price_distance, price_side
from tradingagents.report_futures_reactions import FixedReference, render_recent_reactions
from tradingagents.report_language import ReportLanguage, label
from tradingagents.report_prior_levels import PriorLevelObservation


def rolling_levels(candles: tuple[WatchCandle, ...]) -> tuple[Decimal, Decimal]:
    """Return support and resistance from the 20 bars before the reference close."""
    prior = candles[-21:-1]
    return min(c.low for c in prior), max(c.high for c in prior)


def _nearest_neckline(
    snapshot: WatchSnapshot, language: ReportLanguage, evidence: CryptoPatternEvidence | None
) -> FixedReference | None:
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
        return None
    if evidence is not None and (
        evidence.asset != snapshot.asset
        or evidence.analysis_date != (snapshot.as_of.date() if snapshot.as_of else None)
    ):
        return None

    levels: dict[tuple[ChartId, Decimal], list[ChartPatternEvent]] = {}
    for series in snapshot.series[1:]:
        bars = series.candles
        if (
            series.failure is not None
            or not bars
            or bars[-1].close_time >= cutoff
            or any(bar.finality != "closed" or bar.interval != series.interval for bar in bars)
            or any(
                right.open_time - left.open_time != DURATIONS[series.interval]
                for left, right in zip(bars[:-1], bars[1:], strict=True)
            )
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
    close = hour.candles[-1].close
    winner = min(levels, key=lambda item: Decimal(price_distance(close, item[1])), default=None)
    if winner is None:
        return None
    kind, level = winner
    events = levels[winner]
    timeframe = "/".join(sorted(event.timeframe for event in events))
    en, vi = _NECKLINE_NAMES[kind]
    return FixedReference(
        level,
        label(
            language,
            f"confirmed {timeframe} {en} neckline",
            f"đường cổ {vi} {timeframe} đã xác nhận",
        ),
        max(event.signal_at for event in events) + timedelta(milliseconds=1),
    )


_NECKLINE_NAMES: dict[ChartId, tuple[str, str]] = {
    "chart.double_bottom": ("double-bottom", "hai đáy"),
    "chart.double_top": ("double-top", "hai đỉnh"),
}


def nearest_neckline(snapshot: WatchSnapshot, language: ReportLanguage) -> FixedReference | None:
    """Select a same-run confirmed neckline without Spot or stored pattern evidence."""
    return _nearest_neckline(snapshot, language, None)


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


def _signed_side(price: Decimal, level: Decimal, language: ReportLanguage) -> str:
    sign = "+" if price > level else "−" if price < level else ""
    return f"{price_side(price, level, language)} ({sign}{price_distance(price, level)} USDT)"


def render_observation_group(
    snapshot: WatchSnapshot, evidence: ObservationEvidence, language: ReportLanguage
) -> str:
    """Render one observation ranked only by distance from the finalized close."""
    candles = snapshot.series[2].candles
    if evidence.watch.statuses[2] != "ok":
        return ""
    latest = candles[-1]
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
    if isinstance(evidence.patterns, CryptoPatternEvidence):
        neckline = _nearest_neckline(snapshot, language, evidence.patterns)
        if neckline is not None:
            candidates.append(neckline)

    if not candidates:
        return ""
    close_label = label(language, "Finalized 1h close", "Giá đóng nến 1h đã chốt")
    nearest = min(candidates, key=lambda item: Decimal(price_distance(latest.close, item.level)))
    level = nearest.level
    observation = f"{nearest.title} {level:f}; {close_label} {latest.close:f} {_signed_side(latest.close, level, language)}"
    mark = evidence.mark
    if mark is not None and mark.value is not None and mark.observed_at is not None:
        price = mark_display_price(mark.value)
        stamp = mark.observed_at.astimezone(UTC).isoformat()
        mark_label = label(language, "Later mark", "Mark sau nến đóng")
        observation += f"; {mark_label} {price:f} (premiumIndex; {stamp}) {_signed_side(price, level, language)}"
    lower, upper = rolling_levels(candles)
    rolling = label(
        language, "Current rolling 1h Watch thresholds", "Ngưỡng Watch 1h cuốn chiếu hiện tại"
    )
    if not evidence.watch.conditions:
        rolling += label(language, " (price checks only)", " (chỉ đối chiếu giá)")
    reactions = render_recent_reactions(nearest, candles, language, cutoff=snapshot.cutoff)
    return "\n".join(
        line
        for line in (
            "- "
            + label(
                language,
                "**Futures observation (reference only)**",
                "**Quan sát Futures (chỉ tham khảo)**",
            ),
            "  - "
            + label(
                language, "Nearest observation by finalized close", "Mốc quan sát gần giá đóng nhất"
            )
            + f": {observation}.",
            reactions,
            "  - "
            + label(language, "Previous frozen 1h reference", "Mốc 1h cố định từ báo cáo trước")
            + f": {frozen}.",
            f"  - {rolling}: Long > {upper:f}; Short < {lower:f}.",
            "  - "
            + label(
                language,
                "Price observations only; reactions are not signals. No retest assessed or entry inferred.",
                "Chỉ quan sát giá; các phản ứng không phải tín hiệu. Không đánh giá retest hay suy ra điểm vào.",
            ),
        )
        if line
    )
