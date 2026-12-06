"""Validated classic pattern artifacts and bounded evidence-only report text."""

import json
from collections import Counter
from collections.abc import Mapping
from datetime import date
from html import escape
from typing import Final

from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_pattern_legacy import (
    LegacyPatternEvidence,
    read_legacy_pattern_evidence,
)
from tradingagents.dataflows.crypto_pattern_models import (
    CryptoPatternEvidence,
    CryptoPatternSummary,
)
from tradingagents.dataflows.symbols import crypto_base
from tradingagents.report_language import ReportLanguage, label, localized_labels

MAX_EVENTS: Final = 18
PatternEvidence = CryptoPatternEvidence | LegacyPatternEvidence


def validate_patterns(state: Mapping[str, str]) -> PatternEvidence | None:
    """Reject incomplete, malformed, inconsistent or wrong-run pattern state."""
    raw = state.get("crypto_pattern_evidence")
    compact = state.get("crypto_pattern_report")
    if raw in (None, "") and compact in (None, ""):
        return None
    if raw in (None, ""):
        raise ContextContractError(field="pattern evidence/summary pair")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ContextContractError(field="pattern evidence JSON") from error
    if not isinstance(payload, dict):
        raise ContextContractError(field="pattern evidence object")
    if payload.get("schema_version") in {"2", "3"}:
        legacy = read_legacy_pattern_evidence(raw)
        if compact:
            old_summary = read_legacy_pattern_evidence(compact).payload
            if any(
                old_summary.get(key) != payload.get(key)
                for key in ("schema_version", "asset", "run_date", "analysis_date", "catalog")
            ):
                raise ContextContractError(field="legacy pattern evidence/summary identity")
        stored_date = payload.get("run_date") or payload.get("analysis_date")
        if (
            state.get("asset_type") != "crypto"
            or payload.get("asset") != crypto_base(state.get("company_of_interest", ""))
            or not state.get("trade_date")
            or (stored_date is not None and stored_date != state["trade_date"])
        ):
            raise ContextContractError(field="pattern run identity/date")
        return legacy
    if compact in (None, ""):
        raise ContextContractError(field="pattern evidence/summary pair")
    evidence = CryptoPatternEvidence.model_validate_json(raw)
    summary = CryptoPatternSummary.model_validate_json(compact)
    if summary != evidence.summary():
        raise ContextContractError(field="pattern evidence/summary consistency")
    if (
        state.get("asset_type") != "crypto"
        or evidence.asset != crypto_base(state.get("company_of_interest", ""))
        or not state.get("trade_date")
        or date.fromisoformat(state["trade_date"]) != evidence.run_date
    ):
        raise ContextContractError(field="pattern run identity/date")
    return evidence


def pattern_sources(evidence: PatternEvidence | None) -> tuple[str, ...]:
    """Only observed Binance streams establish Binance source labels."""
    if evidence is None or isinstance(evidence, LegacyPatternEvidence):
        return ()
    return tuple(
        sorted(
            {
                {"spot": "Binance Spot", "perpetual": "Binance USD-M"}[row.market]
                for row in evidence.streams
                if row.bar_count and row.provenance.source == "binance"
            }
        )
    )


def _text(value: str) -> str:
    """Bound provenance/identifiers and prevent Markdown structure injection."""
    return (
        escape(" ".join(value.split())[:96])
        .replace("|", "&#124;")
        .replace("[", "&#91;")
        .replace("]", "&#93;")
        .replace("`", "&#96;")
        .replace("*", "&#42;")
        .replace("_", "&#95;")
    )


def render_legacy_patterns(evidence: LegacyPatternEvidence, language: ReportLanguage) -> str:
    """Keep historical counts under their original schema, without rescanning claims."""
    catalog = evidence.payload["catalog"]
    total = catalog.get("total_count") if isinstance(catalog, dict) else None
    lines = [
        label(
            language,
            f"Evidence only: legacy schema-v{evidence.schema_version}; not rescanned or reinterpreted. Archived directions are not reviewed schema-v4 semantics.",
            f"Chỉ là bằng chứng: legacy schema-v{evidence.schema_version}; chưa quét lại (not rescanned). Hướng lưu trữ chưa được diễn giải lại theo schema-v4.",
        )
    ]
    if type(total) is int and total >= 0:
        lines.append(f"- Legacy catalog: {total} total ({evidence.catalog_version}).")
    lines.append(
        label(
            language,
            "- Original evidence retained exactly in sidecar.",
            "- Bằng chứng gốc được giữ nguyên trong sidecar.",
        )
    )
    return "\n".join(lines)


def render_patterns(summary: CryptoPatternSummary, language: ReportLanguage = "en") -> str:
    """Render compact latest-bar evidence, never detector arrays or error payloads."""
    lines = [
        label(
            language,
            "Evidence only: certified historical observations; no predictive or execution meaning.",
            "Chỉ là bằng chứng: quan sát lịch sử đã kiểm chứng; không dự báo hoặc cho phép thực thi.",
        ),
        f"- Catalog: {summary.catalog.total_count} total; "
        f"{summary.catalog.scannable_count} TA-Lib candlestick patterns scannable; "
        f"{summary.catalog.catalog_only_count} chart patterns taxonomy-only.",
    ]
    conditions = {
        "ok": "none",
        "unavailable": "source unavailable",
        "insufficient_history": "required history unavailable",
        "missing_bars": "continuous bar coverage missing",
        "execution_error": "detector execution incomplete",
    }
    for row in sorted(summary.streams, key=lambda row: (row.asset, row.market, row.timeframe)):
        provenance = row.provenance
        lines.extend(
            [
                f"\n#### {row.asset} / {row.market} / {row.timeframe}",
                f"- Status: {row.status}; bars {row.bar_count}; required {row.required_bars}.",
                label(
                    language,
                    f"- Bar lifecycle: {row.bar_state}.",
                    f"- Vòng đời nến: {row.bar_state}.",
                ),
                f"- Window: {row.first_bar_at} to {row.last_bar_at}.",
                f"- Source: {provenance.source}; endpoint {_text(provenance.endpoint)}; "
                f"retrieved {provenance.retrieved_at}.",
                f"- Provenance: runner {_text(provenance.runner_version)}; "
                f"dependency {_text(provenance.dependency_version)}; "
                f"catalog {_text(provenance.catalog_digest)}.",
                f"- Semantics: {_text(provenance.semantics_registry_version)}; "
                f"digest {_text(provenance.semantics_registry_digest)}; "
                f"chart detector {_text(provenance.chart_detector_version)}.",
                f"- Missing conditions: {conditions[row.status]}.",
            ]
        )
        if row.failure is not None:
            lines.append(f"- Source failure: {row.failure.kind}; detail retained in sidecar.")
        coverage = row.scan_coverage
        if coverage is None:
            lines.append(
                label(language, "- Scan coverage: not scanned.", "- Phạm vi quét: chưa quét.")
            )
        else:
            lines.append(
                label(language, "- Scan coverage: ", "- Phạm vi quét: ")
                + f"detected {len(coverage.detected)}; absent {len(coverage.scanned_absent)}; errors {len(coverage.error)} (61 scannable)."
            )
            for error_type, count in sorted(
                Counter(error.error_type for error in coverage.error).items()
            ):
                lines.append(f"- Detector errors: {_text(error_type)}: {count}.")
        charts = row.chart_coverage
        if charts is not None:
            lines.append(
                f"- Native chart coverage: detected {len(charts.detected)}; absent {len(charts.scanned_absent)}; errors {len(charts.error)} (2 detectors; no Bulkowski variants)."
            )
        latest = sorted(
            (
                event
                for event in row.latest_events
                if event.event_type == "chart" or event.signal_at == row.last_bar_at
            ),
            key=lambda event: (
                event.pattern_id,
                event.signal_at,
                event.observable_at,
            ),
        )
        if not latest:
            lines.append("- No certified latest-bar pattern evidence.")
        for event in latest[:MAX_EVENTS]:
            match event.event_type:
                case "talib":
                    lines.append(
                        f"- Pattern {_text(event.pattern_id)}; direction {event.direction or 'not_applicable'}; "
                        f"raw signal {event.raw_signal}; signal {event.signal_at}; "
                        f"output_encoding {event.output_encoding}; "
                        f"directional_semantics {event.directional_semantics}; "
                        f"observable {event.observable_at}."
                    )
                case "chart":
                    lines.append(
                        f"- Pattern {_text(event.pattern_id)}; status {event.status}; "
                        f"reason {event.reason}; neckline {event.neckline}; "
                        f"first {event.first_at} at {event.first_price}; "
                        f"second {event.second_at} at {event.second_price}; "
                        f"neckline anchor {event.neckline_at}; formed {event.formed_at}; "
                        f"confirmation {event.confirmation_at or 'not_applicable'}; "
                        f"signal {event.signal_at}; observable {event.observable_at}."
                    )
        if len(latest) > MAX_EVENTS:
            lines.append(f"- Additional latest events omitted: {len(latest) - MAX_EVENTS}.")
    return localized_labels("\n".join(lines), language)
