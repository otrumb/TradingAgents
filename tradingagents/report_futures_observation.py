from dataclasses import dataclass
from datetime import UTC
from decimal import Decimal

from tradingagents.crypto_pattern_report import PatternEvidence
from tradingagents.dataflows.crypto_chart_models import CHART_DETECTOR_VERSION, ChartPatternEvent
from tradingagents.dataflows.crypto_models import Metric
from tradingagents.dataflows.crypto_pattern_models import CryptoPatternEvidence
from tradingagents.dataflows.crypto_watch_models import (
    DURATIONS,
    WatchCandle,
    WatchDecision,
    WatchSnapshot,
)
from tradingagents.report_futures_mark import mark_display_price, price_distance, price_side
from tradingagents.report_language import ReportLanguage, label
from tradingagents.report_prior_levels import PriorLevelObservation


def rolling_levels(candles: tuple[WatchCandle, ...]) -> tuple[Decimal, Decimal]:
    """Return support and resistance from the 20 bars before the reference close."""
    prior = candles[-21:-1]
    return min(c.low for c in prior), max(c.high for c in prior)


def _matches_candles(event: ChartPatternEvent, candles: tuple[WatchCandle, ...]) -> bool:
    first = candles[event.first_index]
    second = candles[event.second_index]
    anchor = candles[event.neckline_index]
    if (
        first.close_time,
        first.low,
        second.close_time,
        second.low,
        anchor.close_time,
        anchor.high,
    ) != (
        event.first_at,
        event.first_price,
        event.second_at,
        event.second_price,
        event.neckline_at,
        event.neckline,
    ):
        return False
    formed = event.second_index + 2
    if formed >= len(candles) or candles[formed].close_time != event.formed_at:
        return False
    return any(
        bar.close_time == event.signal_at
        and bar.open_time - previous.open_time == DURATIONS[event.timeframe]
        and previous.close <= event.neckline < bar.close
        for previous, bar in zip(candles[formed:-1], candles[formed + 1 :], strict=True)
    )


def _necklines(
    evidence: PatternEvidence | None, snapshot: WatchSnapshot
) -> dict[Decimal, list[str]]:
    """Bind current schema events to the actual same-run USD-M candle stream."""
    cutoff = snapshot.cutoff
    observed = snapshot.observable_at
    if (
        not isinstance(evidence, CryptoPatternEvidence)
        or cutoff is None
        or observed is None
        or evidence.asset != snapshot.asset
        or (evidence.analysis_date is None) != (snapshot.as_of is None)
    ):
        return {}

    levels: dict[Decimal, list[str]] = {}
    for series in snapshot.series[1:]:
        bars = series.candles
        if not bars:
            continue
        stream = next(
            (
                row
                for row in evidence.streams
                if row.market == "perpetual" and row.timeframe == series.interval
            ),
            None,
        )
        if (
            stream is None
            or stream.status != "ok"
            or stream.provenance.source != "binance"
            or stream.provenance.endpoint != snapshot.endpoint
            or stream.provenance.chart_detector_version != CHART_DETECTOR_VERSION
            or stream.provenance.retrieved_at != observed
            or (stream.bar_count, stream.first_bar_at, stream.last_bar_at)
            != (len(bars), bars[0].close_time, bars[-1].close_time)
        ):
            continue
        # The cutoff limits candle event time. This run's retrieval time is later.
        latest = max(
            (
                event
                for event in stream.events
                if event.event_type == "chart"
                and event.pattern_id == "chart.double_bottom"
                and event.status == "confirmed"
                and event.signal_at < cutoff
                and event.observable_at == observed
            ),
            key=lambda event: event.signal_at,
            default=None,
        )
        if latest is not None and _matches_candles(latest, bars):
            levels.setdefault(latest.neckline, []).append(series.interval)
    return levels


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
    candidates: list[tuple[Decimal, str]] = []
    if (
        prior is not None
        and prior.status == "available"
        and prior.observation_end == latest.close_time
        and prior.support is not None
        and prior.resistance is not None
    ):
        support, resistance = prior.support.level, prior.resistance.level
        candidates.extend(
            (
                (support, label(language, "frozen prior support", "hỗ trợ cũ cố định")),
                (resistance, label(language, "frozen prior resistance", "kháng cự cũ cố định")),
            )
        )
        frozen = label(
            language,
            f"support {support:f}; resistance {resistance:f} (close {_signed_side(latest.close, resistance, language)})",
            f"hỗ trợ {support:f}; kháng cự {resistance:f} (giá đóng {_signed_side(latest.close, resistance, language)})",
        )
    for level, intervals in _necklines(evidence.patterns, snapshot).items():
        timeframe = "/".join(sorted(intervals))
        candidates.append(
            (
                level,
                label(
                    language,
                    f"confirmed {timeframe} double-bottom neckline",
                    f"đường cổ hai đáy {timeframe} đã xác nhận",
                ),
            )
        )

    if not candidates:
        return ""
    close_label = label(language, "Finalized 1h close", "Giá đóng nến 1h đã chốt")
    level, reference = min(
        candidates, key=lambda item: Decimal(price_distance(latest.close, item[0]))
    )
    observation = f"{reference} {level:f}; {close_label} {latest.close:f} {_signed_side(latest.close, level, language)}"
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
    return "\n".join(
        (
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
            "  - "
            + label(language, "Previous frozen 1h reference", "Mốc 1h cố định từ báo cáo trước")
            + f": {frozen}.",
            f"  - {rolling}: Long > {upper:f}; Short < {lower:f}.",
            "  - "
            + label(
                language,
                "Price comparison only; no retest assessed or entry inferred.",
                "Chỉ đối chiếu giá; không đánh giá retest hay suy ra điểm vào.",
            ),
        )
    )
