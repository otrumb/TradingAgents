"""Shared report explanation for a blocked Underweight Spot reduction."""

from tradingagents.agents.schemas import PortfolioRating
from tradingagents.report_language import ReportLanguage
from tradingagents.spot_decision import SpotAction, SpotDecision


def underweight_explanation(action: SpotDecision | None, language: ReportLanguage) -> list[str]:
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
        if "missing target_weight" in allocation.unknown_reasons:
            reasons.append(
                (
                    "target gap unknown (missing target_weight)",
                    "chưa biết chênh lệch mục tiêu (thiếu target_weight)",
                )
            )
        else:
            reasons.append(("target gap unknown", "chưa biết chênh lệch mục tiêu"))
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
