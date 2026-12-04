"""Validate deterministic state and render its report summary."""

from tradingagents.agents.rating import run_rating
from tradingagents.crypto_pattern_report import pattern_sources, validate_patterns
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_relative import calculate_relative_baseline
from tradingagents.dataflows.crypto_relative_models import RelativeBaselineSignal
from tradingagents.dataflows.crypto_spot_models import SpotPriceContext
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.dataflows.crypto_watch_report import render_watch_details
from tradingagents.dataflows.symbols import crypto_base, normalize_symbol
from tradingagents.relative_run import (
    RelativeBias,
    RelativeBiasProvenance,
    decimal_text,
    is_relative_run,
    relative_evidence,
)
from tradingagents.report_language import ReportLanguage
from tradingagents.spot_decision import SpotAllocation, SpotDecision, derive_spot_action


def decision_summary(state: dict, language: ReportLanguage = "en") -> str:
    relative = relative_evidence(state)
    allocation = (
        SpotAllocation.model_validate_json(state["spot_allocation_data"])
        if state.get("spot_allocation_data")
        else None
    )
    action = (
        SpotDecision.model_validate_json(state["spot_action_data"])
        if state.get("spot_action_data")
        else None
    )
    snapshot = (
        WatchSnapshot.model_validate_json(state["crypto_futures_watch_evidence"])
        if state.get("crypto_futures_watch_evidence")
        else None
    )
    watch = (
        WatchDecision.model_validate_json(state["crypto_futures_watch_data"])
        if state.get("crypto_futures_watch_data")
        else None
    )
    if allocation is not None and (
        allocation.ticker != normalize_symbol(state["company_of_interest"])
        or (state.get("final_rating") and action is None)
    ):
        raise ContextContractError(field="Spot allocation identity/completion")
    if action is not None and (
        action.allocation != allocation
        or action.market_bias != run_rating(state)
        or action != derive_spot_action(action.allocation, action.market_bias)
    ):
        raise ContextContractError(field="Spot decision consistency")
    if (snapshot is None) != (watch is None) or (
        snapshot is not None
        and (
            watch != evaluate_watch(snapshot)
            or snapshot.asset != crypto_base(state["company_of_interest"])
            or state.get("asset_type") != "crypto"
        )
    ):
        raise ContextContractError(field="futures watch evidence/decision consistency")
    if language == "vi":
        return _vietnamese_summary(state, action, watch)
    if allocation is None and action is None and watch is None and not is_relative_run(state):
        return ""
    lines = [f"- Market Bias: {run_rating(state)}"]
    if is_relative_run(state):
        lines = [f"- Absolute Bias: {run_rating(state)}"]
        lines.append(
            f"- Relative 7-Day Bias: {RelativeBias(state.get('relative_bias_7d') or 'REVIEW').value}"
        )
        baseline = calculate_relative_baseline(relative) if relative is not None else None
        if baseline is not None and baseline.signal != RelativeBaselineSignal.UNAVAILABLE:
            assert baseline.ema20 is not None
            assert baseline.ema50 is not None
            assert baseline.momentum_7d is not None
            lines.extend(
                [
                    f"- ETHBTC Close: {decimal_text(baseline.evidence.daily_candles[-1].close)}",
                    f"- ETHBTC EMA20: {decimal_text(baseline.ema20)}",
                    f"- ETHBTC EMA50: {decimal_text(baseline.ema50)}",
                    f"- ETHBTC 7-Day Momentum (fraction): {decimal_text(baseline.momentum_7d)}",
                ]
            )
        lines.append(
            "- Deterministic Baseline: "
            + (baseline.signal.value if baseline is not None else "UNAVAILABLE")
        )
        if baseline is not None and baseline.signal != RelativeBaselineSignal.UNAVAILABLE:
            lines.append(
                "- ETHBTC Baseline Rule: EMA20 > EMA50 and 7-day momentum > 0 gives "
                "ETH_OUTPERFORM; EMA20 < EMA50 and momentum < 0 gives BTC_OUTPERFORM; "
                "otherwise NEUTRAL. Uses finalized daily closes; momentum is "
                "close / close 7 days earlier - 1. Baseline is independent of AI relative bias."
            )
        lines.append(
            "- Relative Bias Provenance: "
            + (
                RelativeBiasProvenance(state["relative_bias_provenance"]).value
                if state.get("relative_bias_provenance")
                else "unavailable (legacy state)"
            )
        )
    if state.get("asset_type") == "crypto":
        lines.extend(
            [
                "- Authority: authoritative",
                "- Actionable surface: Decision Summary only",
                "- Spot review authority: non-executable",
                "- Spot review levels: unavailable (no typed Spot review levels)",
                "- Futures authority: watch-only",
                "- Execution scope: Spot Action only; NO TRADE authorizes no order; "
                "Spot review and Futures triggers authorize no orders.",
            ]
        )
    if allocation is not None:
        held = allocation.held_quantity
        lines.append(
            f"- Spot Position: {allocation.ticker}, {held if held is not None else 'unknown'} units"
        )
    lines.append(
        f"- Spot Action: {action.action}; quantity {action.quantity}"
        if action is not None
        else "- Spot Action: unavailable"
    )
    if watch is not None:
        lines.append(
            f"- Futures Watch: {watch.action}; 1d bias {watch.bias}, "
            f"4h setup {watch.setup}, 1h trigger {watch.trigger}"
        )
        lines.append("- Watch status (1d/4h/1h): " + "/".join(watch.statuses))
        if watch.reasons:
            lines.append("- Watch reasons: " + ", ".join(watch.reasons))
        lines.append(render_watch_details(watch))
    else:
        lines.append("- Futures Watch 1d/4h/1h: unavailable")
    observed = observed_sources(state, include_patterns=False)
    if observed:
        lines.append("- Observed evidence: " + observed)
    return "\n".join(lines)


def _vietnamese_summary(
    state: dict, action: SpotDecision | None, watch: WatchDecision | None
) -> str:
    """Separate model bias, executable Spot action and evidence-only Futures watch."""
    from tradingagents.report_futures_outlook import _conditions

    missing = "chưa có dữ liệu (unavailable)"
    lines = [
        "#### Thiên hướng mô hình",
        f"- Market Bias (giá trị gốc): {run_rating(state)}",
        f"- Lý do có cấu trúc: {missing}",
        f"- Bằng chứng ngược chiều: {missing}",
        f"- Lần xem xét tiếp theo: {missing}",
        "#### Hành động Spot",
        "- Thẩm quyền: authoritative; chỉ Spot Action có phạm vi thực thi.",
        "- NO TRADE không cho phép đặt lệnh; Futures chỉ dùng theo dõi/tham khảo.",
    ]
    if action is None:
        lines.append(f"- Spot Action: {missing}")
    else:
        lines.extend(
            [
                f"- Spot Action: {action.action}; khối lượng {action.quantity}",
                f"- Vị thế Spot: {action.allocation.ticker}; "
                f"khối lượng đang giữ {action.allocation.held_quantity}",
                f"- Lý do: Market Bias={action.market_bias}; quy tắc phân bổ Spot xác định.",
            ]
        )
    lines.extend(
        [
            f"- Bằng chứng ngược chiều: {missing}",
            f"- Lần xem xét tiếp theo: {missing}",
            "#### Theo dõi Futures (Futures Watch)",
            "- Thẩm quyền: watch-only; không cho phép đặt lệnh.",
        ]
    )
    if watch is None:
        lines.append(f"- Futures Watch 1d/4h/1h: {missing}")
    else:
        lines.extend(
            [
                f"- Futures Watch: {watch.action}; 1d {watch.bias}; 4h {watch.setup}; 1h {watch.trigger}",
                "- Trạng thái 1d/4h/1h: " + "/".join(watch.statuses),
                "- Lý do chờ: " + (", ".join(watch.reasons) or "không có"),
            ]
        )
        lines.extend(_conditions("Lý do / điều kiện quan sát", watch.conditions, "vi"))
        lines.extend(
            _conditions(
                "Bằng chứng ngược chiều", tuple(c for c in watch.conditions if not c.met), "vi"
            )
        )
    lines.append(
        "- Lần xem xét tiếp theo: nến 1h đóng kế tiếp (next_1h_close)"
        if watch is not None and watch.cutoff is not None
        else f"- Lần xem xét tiếp theo: {missing}"
    )
    if is_relative_run(state):
        lines.append(
            f"- Relative 7-Day Bias: {RelativeBias(state.get('relative_bias_7d') or 'REVIEW').value}"
        )
    return "\n".join(lines)


def observed_sources(state: dict, *, include_patterns: bool = True) -> str:
    sources = []
    if state.get("crypto_market_data"):
        spot = SpotPriceContext.model_validate_json(state["crypto_market_data"])
        if spot.daily_candles or spot.intraday is not None:
            sources.append("Binance Spot")
    if state.get("crypto_futures_watch_evidence"):
        watch = WatchSnapshot.model_validate_json(state["crypto_futures_watch_evidence"])
        if any(series.candles for series in watch.series):
            sources.append("Binance USD-M")
    if include_patterns:
        sources.extend(pattern_sources(validate_patterns(state)))
    return " / ".join(dict.fromkeys(sources))
