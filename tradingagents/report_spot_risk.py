"""Report-only sensitivity from run-start Spot allocation."""

import re
from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from typing import Final

from pydantic import ValidationError

from tradingagents.crypto_pattern_report import validate_patterns
from tradingagents.dataflows.crypto_chart_models import CHART_DETECTOR_VERSION, ChartPatternEvent
from tradingagents.dataflows.crypto_chart_runtime import evaluate_charts
from tradingagents.dataflows.crypto_double_turn import DoubleTurnInput
from tradingagents.dataflows.crypto_pattern_identity import PatternStreamKey
from tradingagents.dataflows.crypto_pattern_models import CryptoPatternEvidence
from tradingagents.dataflows.crypto_spot_models import CompletedDailyCandle, SpotPriceContext
from tradingagents.dataflows.symbols import crypto_base
from tradingagents.portfolio_runtime import SPOT_COST_CURRENCIES, SpotValuationEvidence
from tradingagents.report_futures_mark import compact_price
from tradingagents.report_language import ReportLanguage, label
from tradingagents.spot_decision import SpotAllocation

_SHOCK: Final = Decimal("0.10")
_VI_SEPARATORS: Final = str.maketrans(",.", ".,")
_CANDLE_PROVENANCE: Final = frozenset(
    {
        "source",
        "provider",
        "market",
        "base_url",
        "venue",
        "quote_currency",
        "endpoint",
        "data_source",
        "interval",
        "timezone",
        "finality",
        "finality_lag_ms",
    }
)


def spot_valuation(raw: str | None) -> SpotValuationEvidence | None:
    try:
        return SpotValuationEvidence.model_validate_json(raw) if raw else None
    except ValidationError:
        return None


def _amount(value: Decimal, language: ReportLanguage, *, signed: bool = False) -> str:
    if language == "en":
        return format(value, "+,.2f" if signed else ",.2f")
    prefix = "+" if signed and not value.is_signed() else ""
    return prefix + compact_price(value, language)


def _percent(value: Decimal, language: ReportLanguage, *, signed: bool = False) -> str:
    sign = "+" if signed else ""
    text = format(value, f"{sign}.2%")
    if language == "vi" and value and text.lstrip("+-") == "0.00%":
        text = format(value, f"{sign}%").removesuffix("%").rstrip("0") + "%"
    return label(language, text, text.translate(_VI_SEPARATORS))


def render_spot_risk(
    allocation: SpotAllocation | None,
    valuation: SpotValuationEvidence | None,
    language: ReportLanguage,
    *,
    compact: bool = False,
) -> list[str]:
    """Shock only the analyzed holding, before any trade; not execution advice."""
    title = label(language, "Spot downside sensitivity", "Độ nhạy giảm giá Spot")
    unavailable = label(language, "unavailable", "chưa có dữ liệu (unavailable)")
    if allocation is None:
        return [] if compact else [f"- {title}: {unavailable}"]
    if valuation is None or not valuation.marks_complete:
        reason = label(language, "insufficient valuation evidence", "thiếu bằng chứng định giá")
        return [] if compact else [f"- {title}: {unavailable} ({reason})"]
    held, exposure, weight = (
        allocation.held_quantity,
        allocation.current_exposure,
        allocation.current_weight,
    )
    cost_line = _held_cost_line(allocation, valuation, language)
    if (
        held is None
        or exposure is None
        or weight is None
        or held < 0
        or (held == 0 and (exposure != 0 or weight != 0))
        or (held > 0 and (exposure <= 0 or weight <= 0))
    ):
        lines = [] if compact else [f"- {title}: {unavailable}"]
        return [*lines, cost_line.lstrip()] if cost_line else lines

    currency = valuation.currency
    unit = (
        currency
        if currency and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", currency)
        else label(language, "recorded exposure units", "đơn vị giá trị vị thế đã ghi nhận")
    )
    held_details = ""
    if compact and held > 0:
        quantity = f"{held:,f}"
        held_details = (
            label(language, "Quantity", "Số lượng")
            + f": {label(language, quantity, quantity.translate(_VI_SEPARATORS))}; "
        )
        if valuation.cash is not None:
            held_details += (
                label(language, "Cash", "Tiền mặt")
                + f": {_amount(valuation.cash, language)} {unit}; "
            )
    lines = [
        f"- {title} ({allocation.ticker}): "
        + label(
            language,
            "run-start valuation, pre-trade; other assets and cash held constant. "
            "Hypothetical only, not a prediction or order.",
            "định giá đầu phiên phân tích, trước giao dịch; giữ nguyên tài sản khác và tiền mặt. "
            "Chỉ là giả định, không phải dự báo hay lệnh giao dịch.",
        ),
        "  - "
        + held_details
        + label(language, "Current exposure", "Giá trị vị thế hiện tại")
        + f": {_amount(exposure, language)} {unit}; "
        + label(language, "portfolio weight", "tỷ trọng danh mục")
        + f" {_percent(weight, language)}.",
    ]
    for decline in (_SHOCK,) if compact else (Decimal("0.05"), _SHOCK, Decimal("0.20")):
        lines.append(
            "  - "
            + label(language, "Asset decline", "Tài sản giảm")
            + f" {decline:.0%}: "
            + label(language, "loss", "tổn thất")
            + f" {_amount(exposure * decline, language)} {unit}; "
            + label(language, "portfolio decline", "danh mục giảm")
            + f" {_percent(weight * decline, language)}."
        )
    if cost_line:
        lines.append(cost_line)
    return lines


def _held_cost_line(
    allocation: SpotAllocation, valuation: SpotValuationEvidence, language: ReportLanguage
) -> str:
    cost, currency = valuation.held_cost, valuation.currency
    if (
        cost is None
        or currency not in SPOT_COST_CURRENCIES
        or (cost.usd_parity and currency != "USD")
        or (cost.ticker, cost.quantity) != (allocation.ticker, allocation.held_quantity)
        or allocation.current_exposure != cost.marked_value
    ):
        return ""
    average = f"{_amount(cost.total_cost / cost.quantity, language)} {currency}"
    mark = f"{_amount(cost.marked_value / cost.quantity, language)} {currency}"
    gain = cost.marked_value - cost.total_cost
    pnl = f"{_amount(gain, language, signed=True)} {currency} ({_percent(gain / cost.total_cost, language, signed=True)})"
    distance = _percent(cost.total_cost / cost.marked_value - 1, language, signed=True)
    parity = label(language, "; assumes USD = USDT 1:1", "; giả định USD = USDT 1:1")
    return "  - " + label(
        language,
        f"Weighted average cost: {average}; reference mark: {mark}; unrealized P&L: {pnl}; "
        f"breakeven distance from mark: {distance} (before fees{parity if cost.usd_parity else ''}).",
        f"Giá vốn bình quân gia quyền: {average}; giá định giá tham chiếu: {mark}; "
        f"lãi/lỗ chưa thực hiện: {pnl}; "
        f"khoảng cách từ giá định giá đến hòa vốn: {distance} (chưa tính phí{parity if cost.usd_parity else ''}).",
    )


def _price_text(price: Decimal, language: ReportLanguage) -> str:
    whole, _, fraction = f"{price:,f}".partition(".")
    text = f"{whole}.{fraction.rstrip('0').ljust(2, '0')}"
    return label(language, text, text.translate(_VI_SEPARATORS))


def _spot_context(state: Mapping[str, str]) -> tuple[SpotPriceContext, date] | None:
    raw = state.get("crypto_market_data")
    if state.get("asset_type") != "crypto" or not raw:
        return None
    try:
        run_day = date.fromisoformat(state.get("trade_date", ""))
        spot = SpotPriceContext.model_validate_json(raw)
    except (ValueError, OverflowError):
        return None
    if (
        "semantics" not in spot.model_fields_set
        or spot.asset != crypto_base(state.get("company_of_interest", ""))
        or (spot.analysis_date is not None and spot.analysis_date != run_day)
    ):
        return None
    return spot, run_day


def _previous_spot_day(spot: SpotPriceContext, run_day: date) -> CompletedDailyCandle | None:
    candle = next(
        (
            row
            for row in reversed(spot.daily_candles)
            if row.open_time.date().toordinal() == run_day.toordinal() - 1
        ),
        None,
    )
    if candle is None or not _CANDLE_PROVENANCE.issubset(candle.model_fields_set):
        return None
    if candle.server_time is not None:
        if candle.server_time.date() != run_day or candle.retrieved_at.date() != run_day:
            return None
    elif candle.retrieved_at < candle.cutoff:
        return None
    return candle


def _confirmed_necklines(
    state: Mapping[str, str], spot: SpotPriceContext, prior: CompletedDailyCandle
) -> tuple[ChartPatternEvent, ...]:
    """Replay stored Spot geometry against its finalized run-start candle batch."""
    candles = spot.daily_candles
    if any(
        not _CANDLE_PROVENANCE.issubset(row.model_fields_set)
        or (row.retrieved_at, row.server_time, row.cutoff)
        != (prior.retrieved_at, prior.server_time, prior.cutoff)
        for row in candles
    ):
        return ()
    observed = max(prior.retrieved_at, prior.server_time or prior.retrieved_at)
    try:
        evidence = validate_patterns(state)
        inputs = DoubleTurnInput("1d", candles, candles[-1].close_time)
    except ValueError:
        return ()
    if (
        not isinstance(evidence, CryptoPatternEvidence)
        or evidence.analysis_date != spot.analysis_date
    ):
        return ()
    stream = next((row for row in evidence.streams if row.market == "spot"), None)
    if (
        stream is None
        or stream.timeframe != "1d"
        or stream.status != "ok"
        or stream.provenance.source != "binance"
        or stream.provenance.endpoint != prior.endpoint
        or stream.provenance.chart_detector_version != CHART_DETECTOR_VERSION
        or stream.provenance.retrieved_at != observed
        or (stream.bar_count, stream.first_bar_at, stream.last_bar_at)
        != (len(candles), candles[0].close_time, candles[-1].close_time)
    ):
        return ()
    key = PatternStreamKey(asset=spot.asset, market="spot", timeframe="1d")
    replay, coverage = evaluate_charts(inputs, key, observed)
    if coverage.error:
        return ()
    return tuple(
        event for event in replay if event.status == "confirmed" and event in stream.events
    )


def render_spot_level_sensitivity(state: Mapping[str, str], language: ReportLanguage) -> list[str]:
    """Render only Spot scenarios backed by run-start valuation and levels."""
    valuation = spot_valuation(state.get("spot_valuation_evidence"))
    raw_allocation = state.get("spot_allocation_data")
    if (
        valuation is None
        or not valuation.marks_complete
        or valuation.currency not in {"USDT", "USD"}
        or not raw_allocation
    ):
        return []
    try:
        allocation = SpotAllocation.model_validate_json(raw_allocation)
    except ValidationError:
        return []
    held, exposure, weight = (
        allocation.held_quantity,
        allocation.current_exposure,
        allocation.current_weight,
    )
    if (
        held is None
        or held <= 0
        or exposure is None
        or exposure <= 0
        or weight is None
        or weight <= 0
    ):
        return []
    context = _spot_context(state)
    if context is None:
        return []
    spot, run_day = context
    candle = _previous_spot_day(spot, run_day)
    if candle is None or candle.asset != crypto_base(allocation.ticker):
        return []

    def scenario(price: Decimal, name: str) -> str:
        # Compare marked values directly; avoid rounding an implied per-unit mark.
        delta = held * price - exposure
        change = _percent(delta / exposure * weight, language, signed=True)
        return f"{name} {_price_text(price, language)} USDT: {_amount(delta, language, signed=True)} USDT ({change})"

    scenarios = (
        scenario(candle.low, label(language, "low", "thấp nhất")),
        scenario(candle.high, label(language, "high", "cao nhất")),
    )
    parity = (
        label(language, "; assumes USD = USDT 1:1", "; giả định USD = USDT 1:1")
        if valuation.currency == "USD"
        else ""
    )
    lines = [
        "  - "
        + label(
            language,
            f"Binance Spot {candle.asset} prior UTC day ({candle.open_time.date()}), "
            f"portfolio change vs run start (reference only; not orders or targets{parity}): ",
            f"Binance Spot {candle.asset} ngày UTC trước ({candle.open_time.date()}), "
            f"thay đổi danh mục so với đầu phiên (chỉ tham khảo; không phải lệnh hay mục tiêu{parity}): ",
        )
        + "; ".join(scenarios)
        + "."
    ]
    nearest = min(
        (
            event
            for event in _confirmed_necklines(state, spot, candle)
            if event.neckline not in {candle.low, candle.high}
        ),
        key=lambda event: abs(held * event.neckline - exposure),
        default=None,
    )
    if nearest is not None:
        day = nearest.signal_at.date()
        name = label(
            language, f"confirmed daily neckline ({day})", f"đường cổ ngày đã xác nhận ({day})"
        )
        reference = label(
            language,
            f"portfolio change vs run start; reference only{parity}",
            f"thay đổi danh mục so với đầu phiên; chỉ tham khảo{parity}",
        )
        lines.append(
            f"  - Binance Spot {candle.asset} ({reference}): {scenario(nearest.neckline, name)}."
        )
    return lines
