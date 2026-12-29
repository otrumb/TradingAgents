"""Allowlisted typed projections for consolidated reports."""

from datetime import UTC, date, datetime

from tradingagents.crypto_pattern_report import (
    render_legacy_patterns,
    render_patterns,
    validate_patterns,
)
from tradingagents.crypto_report import render_public_evidence
from tradingagents.dataflows.crypto_models import CryptoContext, SourceFailure
from tradingagents.dataflows.crypto_pattern_legacy import LegacyPatternEvidence
from tradingagents.dataflows.crypto_spot_models import SpotPriceContext
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.report_decision import decision_summary
from tradingagents.report_futures_mark import current_mark, mark_display_price
from tradingagents.report_futures_observation import ObservationEvidence, render_observation_group
from tradingagents.report_futures_outlook import render_outlook, validated_outlook
from tradingagents.report_futures_scenarios import scenario_heading
from tradingagents.report_language import ReportLanguage, label, localized_labels
from tradingagents.report_measurements import ReportContext
from tradingagents.report_prior_levels import render_prior_levels
from tradingagents.report_summary_context import (
    baseline_summary,
    saved_comparison_summary,
)
from tradingagents.report_timing import render_candle_freshness
from tradingagents.report_watch_history import render_watch_history

ReportParts = list[tuple[str, str, list[tuple[str, str, str]]]]

REVIEW_LABEL = (
    "- Authority: non-authoritative\n"
    "- Execution: non-executable\n"
    "- Purpose: for review only\n"
    "- Actionable surface: Decision Summary only\n\n"
)


def structured_parts(
    state: dict,
    language: ReportLanguage = "en",
    *,
    context: ReportContext | None = None,
    report_created_at: datetime | None = None,
) -> ReportParts:
    """Watch details and relative baseline already belong to Decision Summary.

    Context/derivatives renderers expose arbitrary strings and unbounded
    collections. Keep those families in exact sidecars until safe renderers exist.
    """
    parts: ReportParts = []
    outlook = validated_outlook(state)
    summary = decision_summary(state, language, outlook=outlook)
    patterns = validate_patterns(state)
    if summary and state.get("asset_type") == "crypto":
        observation = context.prior_level_observation if context is not None else None
        before, heading, after = summary.partition("\n" + scenario_heading(language) + "\n")
        has_prior = observation is not None and observation.status == "available"
        snapshot = (
            WatchSnapshot.model_validate_json(state["crypto_futures_watch_evidence"])
            if (heading or has_prior or report_created_at is not None)
            and state.get("crypto_futures_watch_evidence")
            else None
        )
        mark = (
            current_mark(
                CryptoContext.model_validate_json(state["crypto_context_data"]),
                snapshot,
                date.fromisoformat(state["trade_date"]),
            )
            if (heading or has_prior)
            and snapshot is not None
            and state.get("crypto_context_data")
            and state.get("trade_date")
            else None
        )
        prior_levels = render_prior_levels(
            observation,
            language,
            snapshot.series[2].candles if snapshot is not None else (),
            mark=mark,
        )
        compact = ""
        if heading and snapshot is not None:
            watch = WatchDecision.model_validate_json(state["crypto_futures_watch_data"])
            compact = render_observation_group(
                snapshot, ObservationEvidence(watch, patterns, observation, mark), language
            )
        if mark is not None and mark.value is not None and mark.observed_at is not None:
            stamp = mark.observed_at.astimezone(UTC).isoformat()
            exact_source = f"premiumIndex; {stamp}"
            if exact_source + " UTC)" in after:
                price = mark_display_price(mark.value)
                mark_title = label(language, "Later mark", "Mark sau nến đóng")
                full_mark = f"{mark_title} {price:f} ({exact_source})"
                compact = compact.replace(f"; {full_mark}.", ".")
                short_source = label(
                    language, "premiumIndex; see detail", "premiumIndex; xem chi tiết"
                )
                compact = compact.replace(exact_source, short_source)
                full_source = f"Binance USD-M {mark.coverage}, /fapi/v1/{exact_source} UTC"
                prior_levels = prior_levels.replace(
                    f"{price:f} USDT ({full_source});", f"({short_source});"
                )
        history = render_watch_history(context.watch_history, language) if context else ""
        freshness = render_candle_freshness(snapshot, report_created_at, language)
        if compact:
            compact += "\n\n"
        if heading and has_prior:
            summary = before + heading + compact + prior_levels + "\n" + after
        else:
            if compact:
                summary = before + heading + compact + after
            summary = prior_levels + "\n" + summary
        summary = (
            baseline_summary(context, language)
            + "\n"
            + saved_comparison_summary(context, language)
            + "\n"
            + "\n\n".join(filter(None, (freshness, history, summary)))
        )
    if summary:
        parts.append(
            (
                label(language, "Decision Summary", "Tóm tắt quyết định (Decision Summary)"),
                "0_summary",
                [
                    (
                        label(language, "Deterministic Decision", "Quyết định theo quy tắc"),
                        "decision.md",
                        summary,
                    )
                ],
            )
        )
    if outlook is not None:
        parts.append(
            (
                label(
                    language,
                    "Futures Reference Outlook",
                    "Triển vọng Futures tham khảo (Futures Outlook)",
                ),
                "8_futures_outlook",
                [
                    (
                        label(language, "Reference Outlook", "Triển vọng tham khảo"),
                        "outlook.md",
                        render_outlook(outlook, language),
                    )
                ],
            )
        )
    elif language == "vi":
        parts.append(
            (
                "Triển vọng Futures tham khảo (Futures Outlook)",
                "8_futures_outlook",
                [
                    (
                        "Triển vọng tham khảo",
                        "outlook.md",
                        "- Thẩm quyền: reference-only; non-executable.\n- Trạng thái: unavailable\n- Lý do / bằng chứng ngược chiều / lần xem xét tiếp theo: chưa có dữ liệu (unavailable).",
                    )
                ],
            )
        )
    if patterns is not None:
        text = (
            render_legacy_patterns(patterns, language)
            if isinstance(patterns, LegacyPatternEvidence)
            else render_patterns(patterns.summary(), language)
        )
        if state.get("asset_type") == "crypto":
            text = localized_labels(REVIEW_LABEL, language) + text
        parts.append(
            (
                label(language, "Classic Pattern Evidence", "Bằng chứng mẫu hình cổ điển"),
                "6_patterns",
                [
                    (
                        label(language, "Certified Observations", "Quan sát đã kiểm chứng"),
                        "patterns.md",
                        text,
                    )
                ],
            )
        )
    if state.get("asset_type") == "crypto" and state.get("crypto_market_data"):
        spot = SpotPriceContext.model_validate_json(state["crypto_market_data"])
        # Provider failure payloads stay exact in sidecars, outside human output.
        projection = spot.model_copy(
            update={
                name: SourceFailure(kind=failure.kind, detail="Detail retained in sidecar.")
                for name in ("daily_failure", "intraday_failure")
                if (failure := getattr(spot, name)) is not None
            }
        )
        parts.append(
            (
                label(language, "Spot Price Evidence", "Bằng chứng giá Spot"),
                "7_spot",
                [
                    (
                        label(language, "Finality and Provenance", "Nến đóng và nguồn dữ liệu"),
                        "spot.md",
                        localized_labels(
                            REVIEW_LABEL + render_public_evidence(projection), language
                        ),
                    )
                ],
            )
        )
    return parts
