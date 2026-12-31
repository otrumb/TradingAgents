"""Allowlisted typed projections for consolidated reports."""

from datetime import UTC, date, datetime

from tradingagents.crypto_pattern_report import (
    render_legacy_patterns,
    render_patterns,
    validate_patterns,
)
from tradingagents.crypto_report import render_public_evidence
from tradingagents.dataflows.crypto_live_models import LiveCryptoContext
from tradingagents.dataflows.crypto_models import SourceFailure
from tradingagents.dataflows.crypto_pattern_legacy import LegacyPatternEvidence
from tradingagents.dataflows.crypto_spot_models import SpotPriceContext
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.dataflows.symbols import crypto_base
from tradingagents.report_advisor import AdvisorReportEvidence, render_market_advisor
from tradingagents.report_decision import decision_summary
from tradingagents.report_futures_mark import current_mark, mark_display_price
from tradingagents.report_futures_observation import ObservationEvidence, render_observation_group
from tradingagents.report_futures_outlook import render_outlook, validated_outlook
from tradingagents.report_futures_scenarios import scenario_heading
from tradingagents.report_language import ReportLanguage, label, localized_labels
from tradingagents.report_measurements import ReportContext
from tradingagents.report_prior_call import (
    PriorCallReview,
    render_prior_call_review,
    render_prior_date_comparison,
)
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


def _compact_saved_comparison(
    context: ReportContext, prior: PriorCallReview | None, language: ReportLanguage
) -> str:
    delta, created = context.saved_delta, context.saved_run_created_at
    if delta is None or created is None or delta.previous_date != delta.current_date:
        return saved_comparison_summary(context, language)

    heading = label(language, "Latest saved comparison", "So sánh báo cáo đã lưu gần nhất")
    stamp = created.astimezone(UTC).isoformat()
    facts = [f"analysis date={delta.previous_date}; created at={stamp} (UTC)"]
    for name, field in (
        ("Market Bias", delta.rating),
        ("Spot Action", delta.spot_action),
        ("Futures Watch", delta.watch_action),
    ):
        if field.changed:
            facts.append(
                f"{name} {field.previous or 'unavailable'} -> {field.current or 'unavailable'}"
            )
    if delta.watch_reasons is not None and delta.watch_reasons.changed:
        reasons = delta.watch_reasons
        facts.append(
            label(language, "WAIT reason", "Lý do WAIT")
            + f" {', '.join(reasons.previous)} -> {', '.join(reasons.current)}"
        )

    shown_stages = ()
    if prior is not None and prior.created_at == created and prior.watch_changes is not None:
        shown_stages = prior.watch_changes
    details = delta.watch_details
    if details is None:
        facts.append(f"Futures Watch: {context.saved_watch_delta_status}")
    else:
        for frame in details.timeframes:
            before, after = frame.previous, frame.current
            if before is None or after is None:
                continue
            evidence_time = before.latest_close_time != after.latest_close_time
            threshold = False
            for condition in details.conditions:
                old, new = condition.previous, condition.current
                if condition.interval == frame.interval and old is not None and new is not None:
                    evidence_time |= old.as_of != new.as_of
                    threshold |= old.threshold != new.threshold
            changes = [
                label(language, en, vi)
                for changed, en, vi in (
                    (
                        before.latest_close != after.latest_close,
                        "close price changed",
                        "giá đóng thay đổi",
                    ),
                    (threshold, "threshold changed", "ngưỡng thay đổi"),
                    (evidence_time, "evidence time updated", "thời điểm bằng chứng cập nhật"),
                    (
                        before.status != after.status,
                        "data status changed",
                        "trạng thái dữ liệu thay đổi",
                    ),
                )
                if changed
            ]
            if before.signal != after.signal and frame not in shown_stages:
                changes.insert(0, f"{before.signal} -> {after.signal}")
            if changes:
                facts.append(f"{frame.interval} " + ", ".join(changes))

    return f"- {heading}: " + "; ".join(facts) + "."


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
    freshness = ""
    snapshot = None
    watch_observation = None
    if summary and state.get("asset_type") == "crypto":
        observation = context.prior_level_observation if context is not None else None
        before, heading, after = summary.partition("\n" + scenario_heading(language) + "\n")
        has_prior = observation is not None and observation.status == "available"
        snapshot = (
            WatchSnapshot.model_validate_json(state["crypto_futures_watch_evidence"])
            if state.get("crypto_futures_watch_evidence")
            else None
        )
        mark = (
            current_mark(
                LiveCryptoContext.model_validate_json(state["crypto_context_data"]),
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
        if snapshot is not None:
            watch = WatchDecision.model_validate_json(state["crypto_futures_watch_data"])
            watch_observation = ObservationEvidence(watch, patterns, observation, mark)
            if heading:
                compact = render_observation_group(snapshot, watch_observation, language)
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
    advisor = ""
    if state.get("asset_type") == "crypto":
        prior = context.prior_call_review if context is not None else None
        if (
            prior is not None
            and prior.symbol != f"{crypto_base(state.get('company_of_interest', ''))}USDT"
        ):
            prior = None
        advisor = render_market_advisor(
            state,
            AdvisorReportEvidence(outlook, prior, freshness, snapshot, watch_observation),
            language,
        )
        if context is not None:
            prior_date = render_prior_date_comparison(context.prior_date_comparison, language)
            saved_delta = context.saved_delta
            same_day_saved = (
                saved_delta is not None and saved_delta.previous_date == saved_delta.current_date
            )
            if prior_date or same_day_saved:
                comparison = _compact_saved_comparison(context, prior, language)
                if advisor:
                    advisor = "\n".join(filter(None, (advisor, comparison, prior_date)))
                elif summary and prior_date:
                    summary = f"{summary}\n\n{prior_date}"
        if prior is not None and not advisor:
            summary = "\n\n".join(
                filter(None, (summary, render_prior_call_review(prior, language)))
            )
    if advisor:
        parts.append(
            (
                label(language, "Decision Summary", "Tóm tắt quyết định (Decision Summary)"),
                "0_summary",
                [
                    (
                        label(language, "AI Market Advisor", "Cố vấn thị trường AI"),
                        "decision.md",
                        advisor,
                    )
                ],
            )
        )
        summary = summary.replace(
            "- Authority: authoritative\n",
            "- Authority: non-authoritative; see Spot Action in Decision Summary.\n",
        ).replace(
            "- Thẩm quyền: authoritative; chỉ Spot Action có phạm vi thực thi.\n",
            "- Thẩm quyền: chỉ tham khảo; xem Spot Action trong Tóm tắt quyết định.\n",
        ).strip() or label(
            language, "No additional decision details.", "Không có chi tiết quyết định bổ sung."
        )
    if summary:
        parts.append(
            (
                label(language, "Decision Details", "Chi tiết quyết định")
                if advisor
                else label(language, "Decision Summary", "Tóm tắt quyết định (Decision Summary)"),
                "0_details" if advisor else "0_summary",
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
