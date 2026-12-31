"""Compact reference prose beside, never in place of, deterministic Spot Action."""

from dataclasses import dataclass
from decimal import Decimal

from pydantic import ValidationError

from tradingagents.agents.rating import run_rating
from tradingagents.agents.schemas import SpotAdvisor
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook
from tradingagents.relative_run import is_relative_run
from tradingagents.report_advisor_watch import render_advisor_watch
from tradingagents.report_futures_display import futures_closes, safe_futures_lead
from tradingagents.report_futures_observation import ObservationEvidence, render_observation_group
from tradingagents.report_futures_outlook import vietnamese_review_point
from tradingagents.report_language import ReportLanguage, label
from tradingagents.report_prior_call import PriorCallReview, render_prior_call_review
from tradingagents.report_spot_advisor_fallback import (
    render_held_spot_fallback,
    spot_advisor_unavailable_line,
)
from tradingagents.report_spot_risk import (
    render_spot_level_sensitivity,
    render_spot_risk,
    spot_valuation,
)
from tradingagents.report_summary_facts import RelativeSummaryFacts
from tradingagents.spot_advisor_status import spot_advisor_display_text
from tradingagents.spot_decision import SpotAllocation, SpotDecision


def _prose(language: ReportLanguage, en: str, vi: str, value: str | None) -> list[str]:
    text = spot_advisor_display_text(value)
    return [f"- {label(language, en, vi)}: {text}"] if text else []


def _spot_lines(raw: str | None, held: Decimal | None, language: ReportLanguage) -> list[str]:
    if not raw:
        return []
    try:
        spot = SpotAdvisor.model_validate_json(raw)
    except ValidationError:
        return []
    lines = []
    for en, vi, value in (
        ("Spot view", "Nhận định Spot", spot.rationale),
        ("Supporting evidence", "Bằng chứng ủng hộ", spot.supporting_evidence),
        ("Main Spot risk / counter-case", "Rủi ro / phản biện Spot", spot.contrary_evidence),
        ("What would change the view", "Điều kiện đổi nhận định", spot.what_changes_it),
        ("Next check", "Việc cần kiểm tra", spot.next_steps),
        ("Spot review point", "Mốc xem lại Spot", spot.review_point),
        ("Holding horizon", "Khung thời gian nắm giữ", spot.holding_horizon),
    ):
        lines.extend(_prose(language, en, vi, value))
    if held is not None and held > 0:
        lines.extend(
            _prose(
                language, "Review reduction if", "Xem lại giảm vị thế nếu", spot.reduction_condition
            )
        )
    elif held == 0:
        lines.extend(
            _prose(
                language, "Stay in cash if", "Tiếp tục giữ tiền mặt nếu", spot.hold_cash_condition
            )
        )
    if held is not None:
        lines.extend(
            _prose(
                language,
                "Review gradual additions if",
                "Xem lại tích lũy dần nếu",
                spot.dca_condition,
            )
        )
    return lines


def _futures_lines(
    outlook: FuturesReferenceOutlook, language: ReportLanguage, watch: WatchDecision | None
) -> tuple[list[str], str]:
    lines = []
    closes = futures_closes(watch)
    displayed_rationale = ""
    primary, counter, horizons = (
        outlook.primary_scenario,
        outlook.counter_scenario,
        outlook.horizons,
    )
    fields = [
        ("Futures view", "Nhận định Futures", outlook.rationale),
        ("Conditional opportunity", "Cơ hội có điều kiện", primary.rationale if primary else None),
        (
            "Alternative Futures scenario / what changes the view",
            "Kịch bản Futures thay thế / điều kiện đổi nhận định",
            counter.rationale if counter else None,
        ),
    ]
    if (opportunity := outlook.opportunity) is not None and (
        detail := safe_futures_lead(opportunity.rationale, closes=closes)
    ):
        quality = {
            "favorable": ("favorable", "thuận lợi"),
            "conditional": ("conditional", "cần xác nhận"),
            "unfavorable": ("unfavorable", "bất lợi"),
            "uncertain": ("uncertain", "chưa đủ căn cứ"),
        }[opportunity.quality]
        priority = {
            "long": ("Long reaction", "phản ứng cho kịch bản Long"),
            "short": ("Short reaction", "phản ứng cho kịch bản Short"),
            "neither": ("neither side", "không ưu tiên bên nào"),
        }[opportunity.priority]
        if opportunity.scenario is not None:
            priority = {
                "breakout_long": ("breakout Long", "Long khi phá kháng cự"),
                "pullback_long": ("pullback Long", "Long khi giá hồi về hỗ trợ"),
                "rejection_short": (
                    "rejection Short",
                    "Short khi giá bị từ chối tại kháng cự",
                ),
            }[opportunity.scenario]
        lines.append(
            label(
                language,
                f"- AI opportunity (reference only): {quality[0]}; watch {priority[0]}. {detail}",
                f"- Cơ hội theo AI (chỉ tham khảo): {quality[1]}; {priority[1]}. {detail}",
            )
        )
    if horizons is not None:
        fields.extend(
            [
                ("1–4h", "1–4 giờ", horizons.near_1_4h),
                ("4–24h", "4–24 giờ", horizons.session_4_24h),
                ("1–7d", "1–7 ngày", horizons.swing_1_7d),
            ]
        )
    seen = set()
    for en, vi, value in fields:
        if (
            not value
            or not value.strip()
            or (value in seen and en not in {"1–4h", "4–24h", "1–7d"})
        ):
            continue
        text = safe_futures_lead(value, closes=closes)
        if text:
            seen.add(value)
            if en == "Futures view":
                displayed_rationale = text
        else:
            text = label(
                language,
                "commentary unavailable; see Futures Reference Outlook for evidence.",
                "chưa có nhận định hiển thị; xem bằng chứng trong Triển vọng Futures tham khảo.",
            )
        lines.append(f"- {label(language, en, vi)}: {text}")
    if lines:
        point = outlook.review_point
        leaning = {
            "long_leaning": ("long-leaning", "nghiêng tăng"),
            "short_leaning": ("short-leaning", "nghiêng giảm"),
            "balanced": ("balanced", "cân bằng"),
            "unavailable": ("unavailable", "chưa có dữ liệu"),
        }[outlook.leaning]
        lines.insert(
            0,
            label(
                language,
                f"- Futures AI leaning: {leaning[0]}.",
                f"- Thiên hướng AI Futures: {leaning[1]}.",
            ),
        )
        lines.append(
            label(
                language,
                f"- AI scenario review: {point.replace('_', ' ')} (checkpoint, not forecast duration).",
                f"- Xem lại kịch bản AI: {vietnamese_review_point(point)} (mốc kiểm tra, không phải kỳ dự báo).",
            )
        )
    return lines, displayed_rationale


@dataclass(frozen=True, slots=True)
class AdvisorReportEvidence:
    outlook: FuturesReferenceOutlook | None
    prior: PriorCallReview | None
    freshness: str
    snapshot: WatchSnapshot | None
    observation: ObservationEvidence | None


def render_market_advisor(
    state: dict, evidence: AdvisorReportEvidence, language: ReportLanguage
) -> str:
    """Render safe new advice; legacy Outlook alone keeps its existing presentation."""
    raw_action = state.get("spot_action_data")
    action = SpotDecision.model_validate_json(raw_action) if raw_action else None
    raw_allocation = state.get("spot_allocation_data")
    allocation = (
        action.allocation
        if action is not None
        else SpotAllocation.model_validate_json(raw_allocation)
        if raw_allocation
        else None
    )
    held = allocation.held_quantity if allocation is not None else None
    spot = _spot_lines(state.get("spot_advisor_data"), held, language)
    outlook = evidence.outlook
    watch = evidence.observation.watch if evidence.observation is not None else None
    futures, displayed_rationale = (
        _futures_lines(outlook, language, watch)
        if outlook is not None
        and outlook.status == "available"
        and (spot or outlook.horizons is not None or outlook.opportunity is not None)
        else ([], "")
    )
    valuation = spot_valuation(state.get("spot_valuation_evidence"))
    diagnostic = state.get("spot_advisor_diagnostic")
    fallback = render_held_spot_fallback(allocation, valuation, language) if not spot else []
    if not spot and not futures and not (fallback and diagnostic):
        return ""
    risk = render_spot_risk(allocation, valuation, language, compact=True)
    risk.extend(render_spot_level_sensitivity(state, language))
    reference = (
        render_observation_group(evidence.snapshot, evidence.observation, language, advisor=True)
        if evidence.snapshot is not None and evidence.observation is not None
        else ""
    )
    spot_action = (
        label(
            language,
            f"{action.action}; quantity {action.quantity:f}",
            f"{action.action}; khối lượng {action.quantity:f}",
        )
        if action
        else label(language, "unavailable", "chưa có dữ liệu")
    )
    lines = [
        f"- Spot Action: {spot_action}",
        label(
            language,
            "- Only Spot Action has execution authority. NO TRADE authorizes no order. AI and Futures Watch are reference only.",
            "- Chỉ Spot Action có thẩm quyền thực thi. NO TRADE không cho phép đặt lệnh. AI và Futures Watch chỉ để tham khảo.",
        ),
        f"- Market Bias: {run_rating(state)}",
    ]
    if is_relative_run(state):
        relative = RelativeSummaryFacts.from_evidence(state, None)
        provenance = (
            relative.provenance.value if relative.provenance else "unavailable (legacy state)"
        )
        lines.extend(
            [
                f"- Relative 7-Day Bias: {relative.bias.value} (ETH/BTC)",
                f"- Relative Bias Provenance: {provenance}",
            ]
        )
    if held is not None and action is not None and action.action == "NO TRADE":
        lines.append(
            label(
                language,
                "- Keep existing holdings unchanged."
                if held > 0
                else "- No current holding; stay flat.",
                "- Giữ nguyên vị thế hiện có."
                if held > 0
                else "- Chưa có vị thế; tiếp tục đứng ngoài.",
            )
        )
    elif held is None:
        lines.append(
            label(
                language,
                "- Holdings unknown; do not assume flat.",
                "- Chưa rõ vị thế; không giả định đang đứng ngoài.",
            )
        )
    return "\n".join(
        [
            *lines,
            *risk,
            *([evidence.freshness] if evidence.freshness else []),
            *(spot or [spot_advisor_unavailable_line(diagnostic, language), *fallback]),
            *(
                futures
                or [
                    label(
                        language,
                        "- Futures AI commentary unavailable.",
                        "- Chưa có nhận định AI Futures.",
                    )
                ]
            ),
            *(render_advisor_watch(watch, language) if watch else []),
            *([reference] if reference else []),
            render_prior_call_review(
                evidence.prior, language, displayed_current_rationale=displayed_rationale
            ),
            label(
                language,
                "- [Full research and evidence](full_research.md)",
                "- [Nghiên cứu và bằng chứng chi tiết](full_research.md)",
            ),
        ]
    )
