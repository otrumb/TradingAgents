"""Report-only isolated downside sensitivity from run-start Spot allocation."""

import re
from decimal import Decimal

from tradingagents.portfolio_runtime import SpotValuationEvidence
from tradingagents.report_language import ReportLanguage, label
from tradingagents.spot_decision import SpotAllocation


def render_spot_risk(
    allocation: SpotAllocation | None,
    valuation: SpotValuationEvidence | None,
    language: ReportLanguage,
) -> list[str]:
    """Shock only the analyzed holding, before any trade; not execution advice."""
    title = label(language, "Spot downside sensitivity", "Độ nhạy giảm giá Spot")
    unavailable = label(language, "unavailable", "chưa có dữ liệu (unavailable)")
    if allocation is None:
        return [f"- {title}: {unavailable}"]
    if valuation is None or not valuation.marks_complete:
        reason = label(language, "insufficient valuation evidence", "thiếu bằng chứng định giá")
        return [f"- {title}: {unavailable} ({reason})"]
    held, exposure, weight = (
        allocation.held_quantity,
        allocation.current_exposure,
        allocation.current_weight,
    )
    if (
        held is None
        or exposure is None
        or weight is None
        or held < 0
        or (held == 0 and (exposure != 0 or weight != 0))
        or (held > 0 and (exposure <= 0 or weight <= 0))
    ):
        return [f"- {title}: {unavailable}"]

    currency = valuation.currency
    unit = (
        currency
        if currency and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", currency)
        else label(language, "recorded exposure units", "đơn vị giá trị vị thế đã ghi nhận")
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
        + label(language, "Current exposure", "Giá trị vị thế hiện tại")
        + f": {exposure:,.2f} {unit}; "
        + label(language, "portfolio weight", "tỷ trọng danh mục")
        + f" {weight:.2%}.",
    ]
    for decline in (Decimal("0.05"), Decimal("0.10"), Decimal("0.20")):
        lines.append(
            "  - "
            + label(language, "Asset decline", "Tài sản giảm")
            + f" {decline:.0%}: "
            + label(language, "loss", "tổn thất")
            + f" {exposure * decline:,.2f} {unit}; "
            + label(language, "portfolio decline", "danh mục giảm")
            + f" {weight * decline:.2%}."
        )
    return lines
