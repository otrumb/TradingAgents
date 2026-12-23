"""Bounded reference projection; canonical outlook remains in its exact sidecar."""

import re
from collections.abc import Mapping, Sequence
from html import escape
from typing import Final, assert_never

from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_watch_models import WatchCondition, WatchDecision, WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import (
    FuturesReferenceOutlook,
    ReviewPoint,
    prepare_outlook_input,
    validate_outlook,
)
from tradingagents.dataflows.symbols import crypto_base
from tradingagents.report_language import ReportLanguage, label as localized_label
from tradingagents.report_summary_facts import WatchDataStatus

MAX_CONDITIONS: Final = 6
MAX_TEXT: Final = 320
_ORDER_WORDS: Final = re.compile(
    r"\b(?:buy|sell|entry|entries|stop|targets?|orders?|leverage|execute|execution|"
    r"trade|trading|position|sizing|allocate|open|enter|exit|profit)\b",
    re.IGNORECASE,
)


def validated_outlook(state: Mapping[str, str]) -> FuturesReferenceOutlook | None:
    """Parse once before report writes; verify run identity and exact evidence citations."""
    if state.get("asset_type") != "crypto" or not state.get("crypto_futures_outlook_data"):
        return None
    outlook = FuturesReferenceOutlook.model_validate_json(state["crypto_futures_outlook_data"])
    if not state.get("crypto_futures_watch_evidence") or not state.get("crypto_futures_watch_data"):
        raise ContextContractError(field="outlook watch evidence/decision pair")
    snapshot = WatchSnapshot.model_validate_json(state["crypto_futures_watch_evidence"])
    decision = WatchDecision.model_validate_json(state["crypto_futures_watch_data"])
    evidence = prepare_outlook_input(snapshot, decision)
    if outlook.asset != crypto_base(state.get("company_of_interest", "")):
        raise ContextContractError(field="outlook run identity")
    match outlook.status:
        case "available":
            validate_outlook(outlook, evidence)
        case "unavailable":
            if (outlook.asset, outlook.symbol, outlook.as_of, outlook.watch_action) != (
                evidence.asset,
                evidence.symbol,
                evidence.as_of,
                evidence.watch_action,
            ) or outlook.missing_evidence != evidence.missing_evidence:
                raise ContextContractError(field="unavailable outlook context")
        case unreachable:
            assert_never(unreachable)
    return outlook


def _text(value: str) -> str:
    """Bound plain text; withhold unsafe prose while preserving canonical sidecar."""
    value = " ".join(value.split())
    if (
        not value.isascii()
        or _ORDER_WORDS.search(value)
        or any(char in value for char in "{}[]`<>*\\")
    ):
        return "Detail retained in sidecar."
    return escape(value[:MAX_TEXT]).replace("_", "&#95;").replace("|", "&#124;")


def _conditions(
    title: str, conditions: Sequence[WatchCondition], language: ReportLanguage = "en"
) -> list[str]:
    lines = [f"- {title}:"]
    if not conditions:
        return [
            f"- {title}: "
            + localized_label(language, "unavailable", "chưa có dữ liệu (unavailable)")
        ]
    for condition in conditions[:MAX_CONDITIONS]:
        lines.append(
            "  - "
            + localized_label(language, "Evidence condition", "Điều kiện bằng chứng")
            + f": {condition.interval} {_text(condition.name)}; "
            f"observed {_text(str(condition.observed))}; "
            f"comparison {escape(condition.comparison)}; "
            f"threshold {_text(str(condition.threshold))}; "
            f"met {str(condition.met).lower()}; closed {condition.as_of.isoformat()}."
        )
    if len(conditions) > MAX_CONDITIONS:
        lines.append("  - Additional citations retained in sidecar.")
    return lines


def render_outlook(outlook: FuturesReferenceOutlook, language: ReportLanguage = "en") -> str:
    """Use identical deterministic Markdown parts for standalone and HTML reports."""
    if language == "vi":
        return _vietnamese_outlook(outlook)
    lines = [
        "- Authority: reference-only",
        "- Scope: non-executable",
        "- AI scenarios do not determine the rule-based Futures Watch action.",
        "- Threshold meaning: evidence conditions only",
        f"- Status: {outlook.status}",
        f"- AI reference leaning: {_text(outlook.leaning)}",
        "- Narrative rationale: retained in exact sidecar; not part of the authoritative report.",
        f"- As of: {outlook.as_of.isoformat() if outlook.as_of else 'unavailable'}",
        f"- Source: {outlook.provenance.source}; {outlook.provenance.market}",
    ]
    for label, scenario in (
        ("Primary scenario", outlook.primary_scenario),
        ("Counter scenario", outlook.counter_scenario),
    ):
        if scenario is None:
            lines.append(f"- {label}: unavailable")
        else:
            lines.append(f"- {label}: {_text(scenario.leaning)}")
            lines.extend(_conditions(f"{label} citations", scenario.conditions))
    lines.extend(_conditions("Strengthening", outlook.strengthening))
    lines.extend(_conditions("Weakening / invalidation", outlook.weakening_invalidation))
    lines.append("- Missing evidence:")
    lines.extend(f"  - {_text(item)}" for item in outlook.missing_evidence[:MAX_CONDITIONS])
    if not outlook.missing_evidence:
        lines.append("  - none")
    if len(outlook.missing_evidence) > MAX_CONDITIONS:
        lines.append("  - Additional evidence gaps retained in sidecar.")
    lines.append(f"- Next review point: {_text(outlook.review_point)}")
    if outlook.unavailable_reason is not None:
        lines.append(f"- Unavailable reason: {_text(outlook.unavailable_reason)}")
    return "\n".join(lines)


def _vietnamese_outlook(outlook: FuturesReferenceOutlook) -> str:
    """Project typed citations only; never render model-written rationale."""
    lines = [
        "- Thẩm quyền: reference-only; phạm vi: non-executable.",
        "- Kịch bản AI không quyết định hành động Futures Watch theo quy tắc.",
        f"- Trạng thái: {outlook.status}",
        f"- Thiên hướng AI tham khảo (Leaning): {outlook.leaning}",
        f"- Thời điểm: {outlook.as_of.isoformat() if outlook.as_of else 'unavailable'}",
        f"- Nguồn: {outlook.provenance.source}; {outlook.provenance.market}",
        "- Diễn giải tự do: chỉ lưu trong sidecar gốc; không dùng làm quyết định.",
    ]
    for title, scenario in (
        ("Kịch bản chính", outlook.primary_scenario),
        ("Kịch bản ngược chiều", outlook.counter_scenario),
    ):
        lines.append(f"- {title}: {scenario.leaning if scenario else 'unavailable'}")
        if scenario is not None:
            lines.extend(_conditions(title + " / bằng chứng", scenario.conditions, "vi"))
    if outlook.status == "available":
        lines.extend(_conditions("Lý do / điều kiện củng cố", outlook.strengthening, "vi"))
        lines.extend(
            _conditions(
                "Bằng chứng ngược chiều / mất hiệu lực", outlook.weakening_invalidation, "vi"
            )
        )
    lines.append(
        "- Điều kiện Watch chưa đạt: "
        + (", ".join(_text(x) for x in outlook.missing_evidence[:MAX_CONDITIONS]) or "không có")
    )
    lines.append(f"- Lần xem xét tiếp theo: {vietnamese_review_point(outlook.review_point)}")
    if outlook.unavailable_reason is not None:
        lines.append(f"- Lý do chưa có diễn giải AI: {outlook.unavailable_reason}")
    return "\n".join(lines)


def vietnamese_watch_data_status(status: WatchDataStatus) -> str:
    text = {
        "sufficient": "đủ dữ liệu",
        "unavailable": "chưa có dữ liệu",
        "insufficient_history": "chưa đủ lịch sử",
        "stale": "dữ liệu cũ",
    }[status]
    return f"{text} ({status})"


def vietnamese_review_point(review: ReviewPoint) -> str:
    """Localize every typed review variant while retaining its canonical value."""
    match review:
        case "next_1h_close":
            text = "nến 1h đóng kế tiếp"
        case "next_4h_close":
            text = "nến 4h đóng kế tiếp"
        case "next_1d_close":
            text = "nến 1d đóng kế tiếp"
        case "evidence_refresh":
            text = "cập nhật bằng chứng"
        case "unavailable":
            text = "chưa có dữ liệu"
        case unreachable:
            assert_never(unreachable)
    return f"{text} ({review})"
