from tradingagents.portfolio_runtime import SpotValuationEvidence
from tradingagents.report_language import ReportLanguage, label
from tradingagents.report_spot_risk import render_spot_risk
from tradingagents.spot_advisor_status import SpotAdvisorDiagnostic
from tradingagents.spot_decision import SpotAllocation


def spot_advisor_unavailable_line(diagnostic: str | None, language: ReportLanguage) -> str:
    reasons: dict[str, tuple[str, str]] = {
        SpotAdvisorDiagnostic.STRUCTURED_UNAVAILABLE: (
            "structured PM output was not available",
            "không có đầu ra PM theo cấu trúc",
        ),
        SpotAdvisorDiagnostic.STRUCTURED_EMPTY: (
            "the structured PM attempt returned no parsed decision",
            "lượt PM theo cấu trúc không trả về quyết định đã phân tích được",
        ),
        SpotAdvisorDiagnostic.STRUCTURED_FAILED: (
            "the structured PM attempt did not complete successfully",
            "lượt PM theo cấu trúc không thành công",
        ),
        SpotAdvisorDiagnostic.STRUCTURED_SCHEMA_FAILURE: (
            "the structured PM decision failed schema validation",
            "quyết định PM không qua kiểm tra cấu trúc",
        ),
        SpotAdvisorDiagnostic.NO_USABLE_ADVICE: (
            "the structured decision supplied no usable Spot advice",
            "quyết định theo cấu trúc không có nhận định Spot dùng được",
        ),
        SpotAdvisorDiagnostic.FILTERED_ADVICE: (
            "no advice passed the summary display checks",
            "không có nhận định qua bộ lọc hiển thị tóm tắt",
        ),
    }
    title = label(language, "Spot AI commentary unavailable", "Chưa có nhận định AI Spot")
    reason = reasons.get(diagnostic or "")
    return f"- {title}: {label(language, *reason)}." if reason else f"- {title}."


def render_held_spot_fallback(
    allocation: SpotAllocation | None,
    valuation: SpotValuationEvidence | None,
    language: ReportLanguage,
) -> list[str]:
    if allocation is None or allocation.held_quantity is None or allocation.held_quantity <= 0:
        return []

    valued = bool(render_spot_risk(allocation, valuation, language, compact=True))
    review = (
        label(
            language,
            "At the next portfolio review, compare current weight and hypothetical downside "
            "above against documented concentration and loss limits.",
            "Ở lần rà soát danh mục tiếp theo, đối chiếu tỷ trọng hiện tại và mức lỗ giả định "
            "nêu trên với giới hạn tập trung và thua lỗ đã ghi nhận.",
        )
        if valued
        else label(
            language,
            "Verify current exposure and portfolio weight before assessing concentration or downside.",
            "Xác minh giá trị và tỷ trọng vị thế trước khi đánh giá mức tập trung hoặc rủi ro giảm giá.",
        )
    )
    return [
        label(
            language,
            "- Held Spot review (non-AI): Existing exposure is confirmed. Reference only; "
            "no market view or trade instruction.",
            "- Rà soát vị thế Spot đang nắm giữ (không dùng AI): Đã xác nhận có vị thế. "
            "Chỉ để tham khảo; không phải nhận định thị trường hay chỉ dẫn giao dịch.",
        ),
        f"- {review}",
    ]
