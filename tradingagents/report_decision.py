"""Validate deterministic state and render its report summary."""

from datetime import date
from decimal import Decimal

from pydantic import ValidationError

from tradingagents.agents.rating import run_rating
from tradingagents.agents.schemas import PortfolioRating
from tradingagents.crypto_pattern_report import pattern_sources, validate_patterns
from tradingagents.dataflows.crypto_models import ContextContractError, CryptoContext
from tradingagents.dataflows.crypto_relative_models import RelativeBaselineSignal
from tradingagents.dataflows.crypto_spot_models import SpotPriceContext
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.dataflows.crypto_watch_report import render_watch_details, render_watch_timing
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook
from tradingagents.dataflows.symbols import crypto_base, normalize_symbol
from tradingagents.portfolio_runtime import SpotValuationEvidence
from tradingagents.relative_run import (
    decimal_text,
    is_relative_run,
    relative_evidence,
)
from tradingagents.report_futures_mark import current_mark
from tradingagents.report_futures_scenarios import render_wait_scenarios
from tradingagents.report_language import ReportLanguage
from tradingagents.report_spot_risk import render_spot_risk
from tradingagents.report_summary_context import (
    conflict_explanation,
    flat_sell_explanation,
    missing_setup_explanation,
)
from tradingagents.report_summary_facts import FuturesSummaryFacts, RelativeSummaryFacts
from tradingagents.spot_decision import SpotAction, SpotAllocation, SpotDecision, derive_spot_action


def decision_summary(
    state: dict,
    language: ReportLanguage = "en",
    *,
    outlook: FuturesReferenceOutlook | None = None,
) -> str:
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
        if snapshot is not None and state.get("crypto_futures_watch_data")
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
    relative_facts = (
        RelativeSummaryFacts.from_evidence(state, relative) if is_relative_run(state) else None
    )
    scenarios = []
    if snapshot is not None and watch is not None and watch.action == "wait":
        mark = (
            current_mark(
                CryptoContext.model_validate_json(state["crypto_context_data"]),
                snapshot,
                date.fromisoformat(state["trade_date"]),
            )
            if state.get("crypto_context_data") and state.get("trade_date")
            else None
        )
        scenarios = render_wait_scenarios(snapshot, watch, language, mark=mark)
    spot_risk = []
    if state.get("asset_type") == "crypto":
        raw_valuation = state.get("spot_valuation_evidence")
        try:
            valuation = (
                SpotValuationEvidence.model_validate_json(raw_valuation) if raw_valuation else None
            )
        except ValidationError:
            valuation = None
        spot_risk = render_spot_risk(allocation, valuation, language)
    if language == "vi":
        relative_lines = (
            [
                "#### Tương quan ETH/BTC",
                f"- Absolute Bias: {run_rating(state)}",
                *_relative_lines(relative_facts, language),
            ]
            if relative_facts is not None
            else []
        )
        relative_lines.append(
            _vietnamese_summary(state, action, FuturesSummaryFacts(watch, outlook), spot_risk)
        )
        relative_lines.extend(scenarios)
        return "\n".join(relative_lines)
    if allocation is None and action is None and watch is None and not is_relative_run(state):
        return ""
    lines = [f"- Market Bias: {run_rating(state)}"]
    if relative_facts is not None:
        lines = [f"- Absolute Bias: {run_rating(state)}"]
        lines.extend(_relative_lines(relative_facts, language))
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
    lines.extend(_underweight_explanation(action, language))
    lines.extend(flat_sell_explanation(action, language))
    lines.extend(spot_risk)
    if watch is not None:
        lines.append(render_watch_timing(watch, language))
        lines.extend(conflict_explanation(watch, language))
        lines.extend(missing_setup_explanation(watch, language))
        futures = FuturesSummaryFacts(watch, outlook)
        cadence = futures.observation_cadence
        lines.append(f"- Observation cadence: {cadence}; not directional eligibility")
        if futures.watch_setup_review_point != "unavailable":
            lines.append(
                f"- Rule-based Watch setup review: {futures.watch_setup_review_point}; "
                "independent of AI scenario review"
            )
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
    lines.extend(scenarios)
    return "\n".join(lines)


def _underweight_explanation(action: SpotDecision | None, language: ReportLanguage) -> list[str]:
    if (
        action is None
        or action.market_bias != PortfolioRating.UNDERWEIGHT
        or action.action != SpotAction.NO_TRADE
    ):
        return []
    allocation = action.allocation
    held, exposure, gap = (
        allocation.held_quantity,
        allocation.current_exposure,
        allocation.target_gap,
    )
    reasons: list[tuple[str, str]] = []
    if held is None:
        reasons.append(("held quantity unknown", "chưa biết khối lượng đang giữ"))
    elif held <= 0:
        return [
            "- Lý do Underweight NO TRADE: không có vị thế Spot dương để giảm."
            if language == "vi"
            else "- Underweight NO TRADE reason: no positive Spot holding to reduce."
        ]
    if exposure is None:
        reasons.append(("current exposure unknown", "chưa biết giá trị vị thế hiện tại"))
    elif exposure <= 0:
        reasons.append(("current exposure must be positive", "giá trị vị thế hiện tại phải dương"))
    if gap is None:
        reasons.append(("target gap unknown", "chưa biết chênh lệch mục tiêu"))
        if "missing target_weight" in allocation.unknown_reasons:
            reasons[-1] = (
                reasons[-1][0] + " (missing target_weight)",
                reasons[-1][1] + " (thiếu target_weight)",
            )
    if not reasons:
        reasons.append(
            (
                "no excess above target (target gap >= 0)",
                "không có phần vượt mục tiêu (chênh lệch mục tiêu >= 0)",
            )
        )
    if language == "vi":
        return [
            "- Lý do Underweight NO TRADE: "
            + "; ".join(vi for _, vi in reasons)
            + ". Underweight chỉ giảm phần vượt mục tiêu; không tự động bán toàn bộ vị thế."
        ]
    return [
        "- Underweight NO TRADE reason: "
        + "; ".join(en for en, _ in reasons)
        + ". Underweight only reduces excess above target; it does not automatically sell the entire holding."
    ]


def _vietnamese_summary(
    state: dict, action: SpotDecision | None, futures: FuturesSummaryFacts, spot_risk: list[str]
) -> str:
    """Separate model bias, executable Spot action and evidence-only Futures watch."""
    from tradingagents.report_futures_outlook import _conditions, vietnamese_review_point

    watch = futures.watch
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
        lines.extend(_underweight_explanation(action, "vi"))
        lines.extend(flat_sell_explanation(action, "vi"))
    lines.extend(spot_risk)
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
        lines.append(render_watch_timing(watch, "vi"))
        opposite_trigger = (
            watch.action == "wait"
            and "timeframe_conflict" in watch.reasons
            and watch.trigger in ("long", "short")
            and watch.trigger != watch.bias
        )
        if not opposite_trigger:
            lines.extend(conflict_explanation(watch, "vi"))
        lines.extend(
            [
                f"- Futures Watch: {watch.action}; 1d {watch.bias}; 4h {watch.setup}; 1h {watch.trigger}",
                "- Trạng thái 1d/4h/1h: " + "/".join(watch.statuses),
                "- Lý do chờ: " + (", ".join(watch.reasons) or "không có"),
            ]
        )
        lines.extend(missing_setup_explanation(watch, "vi"))
        trigger_condition = next(
            (
                condition
                for condition in watch.conditions
                if condition.interval == "1h" and condition.name.startswith(f"{watch.trigger}:")
            ),
            None,
        )
        boundary = "high" if watch.bias == "long" else "low"
        relation = "above" if watch.bias == "long" else "below"
        condition = (
            trigger_condition
            if opposite_trigger
            else next(
                (
                    item
                    for item in watch.conditions
                    if item.interval == "1h"
                    and item.name == f"{watch.bias}:close_{relation}_prior_20_{boundary}"
                ),
                None,
            )
        )
        if condition is not None:
            direction = watch.trigger if opposite_trigger else watch.bias
            level = "đỉnh" if direction == "long" else "đáy"
            required = {
                ">": "trên",
                "<": "dưới",
                ">=": "trên hoặc bằng",
                "<=": "dưới hoặc bằng",
            }[condition.comparison]
            observed_relation = _vietnamese_relation(
                Decimal(condition.observed), Decimal(condition.threshold)
            )
            lines.append(
                f"- Quan sát 1h: {watch.asset} {'đã phá' if condition.met else 'chưa phá'} {level} 20 nến trước; "
                f"giá đóng cửa {condition.observed} {observed_relation} ngưỡng {direction} "
                f"{condition.threshold}; cần đóng {required} ngưỡng; "
                f"điều kiện {direction} 1h {'đã đạt' if condition.met else 'chưa đạt'}."
            )
            if opposite_trigger:
                lines[-1] += (
                    f" Thiết lập 4h {watch.setup} "
                    f"({'đạt' if watch.setup != 'neutral' else 'trung tính'}); "
                    f"Futures Watch vẫn WAIT vì {', '.join(watch.reasons)}."
                )
            elif watch.action == "wait" and "missing_setup" in watch.reasons:
                lines[-1] += " Futures Watch vẫn WAIT vì thiết lập 4h chưa đạt."
    status = futures.watch_data_status
    from tradingagents.report_futures_outlook import vietnamese_watch_data_status

    lines.append(f"- Dữ liệu Watch: {vietnamese_watch_data_status(status)}")
    if futures.outlook is not None and futures.outlook.unavailable_reason is not None:
        lines.append(f"- Diễn giải AI: chưa có diễn giải AI ({futures.outlook.unavailable_reason})")
    lines.extend(_conditions("Bằng chứng ngược chiều", futures.counter_conditions, "vi"))
    lines.append(f"- Nhịp quan sát: {vietnamese_review_point(futures.observation_cadence)}")
    if futures.watch_setup_review_point != "unavailable":
        lines.append(
            "- Lần xem xét thiết lập Watch theo quy tắc: "
            f"{vietnamese_review_point(futures.watch_setup_review_point)}; "
            "độc lập với lần xem xét kịch bản AI."
        )
    lines.append(f"- Lần xem xét kịch bản: {vietnamese_review_point(futures.review_point)}")
    return "\n".join(lines)


def _vietnamese_relation(observed: Decimal, threshold: Decimal) -> str:
    if observed > threshold:
        return "trên"
    if observed < threshold:
        return "dưới"
    return "bằng"


def _relative_lines(facts: RelativeSummaryFacts, language: ReportLanguage) -> list[str]:
    """Render identical canonical relative values for both locales."""
    lines = [f"- Relative 7-Day Bias: {facts.bias.value}"]
    baseline = facts.baseline
    available = baseline is not None and baseline.signal != RelativeBaselineSignal.UNAVAILABLE
    if available:
        assert baseline is not None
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
        "- Deterministic Baseline: " + (baseline.signal.value if baseline else "UNAVAILABLE")
    )
    if available:
        rule = (
            "EMA20 > EMA50 và động lượng 7 ngày > 0: ETH_OUTPERFORM; "
            "EMA20 < EMA50 và động lượng < 0: BTC_OUTPERFORM; còn lại NEUTRAL. "
            "Dùng giá đóng cửa ngày đã hoàn tất; động lượng = close / close 7 ngày trước - 1. "
            "Baseline độc lập với thiên hướng tương đối của AI."
            if language == "vi"
            else "EMA20 > EMA50 and 7-day momentum > 0 gives "
            "ETH_OUTPERFORM; EMA20 < EMA50 and momentum < 0 gives BTC_OUTPERFORM; "
            "otherwise NEUTRAL. Uses finalized daily closes; momentum is "
            "close / close 7 days earlier - 1. Baseline is independent of AI relative bias."
        )
        lines.append("- ETHBTC Baseline Rule: " + rule)
    lines.append(
        "- Relative Bias Provenance: "
        + (facts.provenance.value if facts.provenance is not None else "unavailable (legacy state)")
    )
    return lines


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
