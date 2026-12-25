"""Compact watch diagnostics and hypothetical-only scenario reporting."""

from datetime import UTC, datetime
from decimal import Decimal

from tradingagents.report_language import ReportLanguage, label

from .crypto_watch_models import WatchCondition, WatchDecision
from .crypto_watch_scenario_models import HypotheticalOutcome


def _number(value: Decimal | None) -> str:
    """Round display only, retaining small rates with six significant digits."""
    return format(value, ".6g") if value is not None else "unavailable"


def _condition_number(value: Decimal) -> str:
    text = _number(value)
    return f"≈{text}" if Decimal(text) != value else text


def render_watch_condition(condition: WatchCondition, language: ReportLanguage) -> str:
    """Keep the required check separate from the relation of the unrounded values."""
    observed, threshold = condition.observed, condition.threshold
    if observed == threshold:
        relation = label(language, "exactly equal to threshold", "bằng đúng ngưỡng")
    else:
        side = (
            label(language, "above threshold", "cao hơn ngưỡng")
            if observed > threshold
            else label(language, "below threshold", "thấp hơn ngưỡng")
        )
        gap = abs(observed - threshold)
        distance = "<0.01" if gap < Decimal("0.01") else _condition_number(gap)
        relation = f"{side}; {label(language, 'gap', 'chênh lệch')} {distance}"
    return (
        f"{label(language, 'observed', 'quan sát')}: {_condition_number(observed)}; "
        f"{label(language, 'required', 'yêu cầu')}: "
        f"{condition.comparison} {_condition_number(threshold)}; {relation}"
    )


def _timestamp(value: datetime | None) -> str:
    return value.astimezone(UTC).isoformat() + " (UTC)" if value is not None else "unavailable"


def render_watch_timing(decision: WatchDecision, language: ReportLanguage = "en") -> str:
    """Show included evidence times without inferring freshness from report creation."""

    lines = [
        "- "
        + label(language, "Watch cutoff", "Mốc chốt dữ liệu Watch")
        + f": {_timestamp(decision.cutoff)}; "
        + label(language, "separate from report creation time", "khác thời điểm tạo báo cáo")
    ]
    for interval, close_time in zip(("1d", "4h", "1h"), decision.latest_close_times, strict=True):
        lines.append(
            "- "
            + label(language, "Latest included candle close", "Thời điểm đóng nến cuối được dùng")
            + f" ({interval}): {_timestamp(close_time)}"
        )
    return "\n".join(lines)


def render_watch_details(decision: WatchDecision) -> str:
    observable = _timestamp(decision.observable_at)
    lines = [
        "Hypothetical/watch-only; no executable instructions.",
        f"Evidence cutoff={_timestamp(decision.cutoff)}; observable_at={observable}.",
    ]
    for interval, close, stamp, status in zip(
        ("1d", "4h", "1h"),
        decision.latest_closes,
        decision.latest_close_times,
        decision.statuses,
        strict=True,
    ):
        lines.append(
            f"{interval}: close={_number(close)}; as_of={_timestamp(stamp)}; status={status}"
        )
    for condition in decision.conditions:
        lines.append(
            f"{condition.interval} {condition.name}: {render_watch_condition(condition, 'en')}; "
            f"{'met' if condition.met else 'MISSING'}; as_of={condition.as_of.isoformat()}"
        )
    plan = decision.hypothetical
    if plan is None:
        lines.append("Hypothetical entry: none (waiting). Invalidation: N/A.")
        return "\n".join(lines)
    costs = plan.costs
    lines.extend(
        (
            f"Hypothetical {plan.direction}: pending_entry; {plan.entry_rule}; price pending.",
            f"Hypothetical invalidation: {_number(plan.invalidation)}; {plan.invalidation_rule}; "
            f"swing={plan.swing_start.isoformat()}..{plan.swing_end.isoformat()}; "
            f"confirmed_at={plan.confirmed_at.isoformat()}; decision_as_of={plan.decision_as_of.isoformat()}; "
            f"observable_at={plan.observable_at.isoformat()}.",
            f"Hypothetical outcome rule: {plan.stop_rule}; expiry=168 closed 1h bars; no profit target.",
            f"Hypothetical costs: round_trip_fee={_number(costs.round_trip_fee)}; "
            f"slippage_per_side={_number(costs.slippage_per_side)}; funding_debit_per_8h={_number(costs.funding_debit_per_8h)}; "
            f"{costs.funding_rule}; {costs.provenance}.",
        )
    )
    return "\n".join(lines)


def render_hypothetical_outcome(outcome: HypotheticalOutcome) -> str:
    return (
        f"Hypothetical/watch-only: {outcome.status}; {outcome.reason}; "
        f"evaluated_as_of={outcome.evaluated_as_of.isoformat()}; "
        f"entry={_number(outcome.entry_price)} at {outcome.entry_bar}; "
        f"exit={_number(outcome.exit_price)} at {outcome.outcome_bar}; "
        f"closed_bars={outcome.closed_holding_bars}; gross={_number(outcome.gross_return)}; "
        f"fee+slippage={_number(outcome.fee_slippage_return)}; funding={_number(outcome.funding_return)}; "
        f"total cost={_number(outcome.cost_return)}; net={_number(outcome.net_return)}"
    )
