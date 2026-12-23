"""Offline audit of saved Futures transitions."""

import json
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from itertools import groupby, pairwise
from pathlib import Path
from statistics import mean
from typing import Final, Literal, TypedDict

from tradingagents.dataflows.crypto_watch_models import (
    DURATIONS,
    Direction,
    WatchCandle,
    WatchCondition,
)
from tradingagents.transition_audit_artifacts import (
    SavedReport,
    SavedWatch,
    TimingStatus,
    load_reports,
)

Family = Literal["watch_4h_setup", "ai_wait_flip"]
FAMILIES: Final[tuple[Family, ...]] = ("watch_4h_setup", "ai_wait_flip")
HOUR: Final = DURATIONS["1h"]
MIN_SAMPLE: Final = 5
EvidenceKey = tuple[tuple[datetime | None, ...], tuple[WatchCondition, ...]]


class Stats(TypedDict):
    count: int
    hits: int
    mean_gross_return: Decimal | None


class Summary(TypedDict):
    counts: dict[str, int]
    current_all_selected: Stats
    current_matched_directional_prior: Stats
    prior_matched_directional: Stats
    insufficient_selected_sample: bool
    insufficient_matched_sample: bool


class TimingAudit(TypedDict):
    reports_with_metadata: int
    exclusions: dict[str, int]
    events: dict[Family, dict[str, Summary]]


class SymbolAudit(TypedDict):
    reports_with_metadata: int
    exclusions: dict[str, int]
    by_timing_status: dict[TimingStatus, TimingAudit]


@dataclass(frozen=True, slots=True)
class Transition:
    family: Family
    ordered_at: datetime
    watch: SavedWatch
    prior: Direction
    current: Direction
    before: EvidenceKey
    after: EvidenceKey
    timing_status: TimingStatus = "missing_completion"

    @property
    def entry(self) -> datetime:
        anchor = max(self.ordered_at, self.watch.observable_at).astimezone(UTC)
        floor = anchor.replace(minute=0, second=0, microsecond=0)
        return floor if anchor == floor else floor + HOUR


def _pair_events(previous: SavedReport, current: SavedReport) -> list[Transition]:
    old, new = previous.watch, current.watch
    if old is None or new is None or old.snapshot.symbol != new.snapshot.symbol:
        return []
    prior, now = old.decision, new.decision
    before, after = prior.latest_close_times, now.latest_close_times
    events: list[Transition] = []
    if prior.setup != now.setup:
        events.append(
            Transition(
                "watch_4h_setup",
                current.ordered_at,
                new,
                prior.setup,
                now.setup,
                (before[1:2], tuple(c for c in prior.conditions if c.interval == "4h")),
                (after[1:2], tuple(c for c in now.conditions if c.interval == "4h")),
                current.timing_status,
            )
        )
    if prior.action == now.action == "wait" and previous.outlook and current.outlook:
        directions: dict[str, Direction] = {"long_leaning": "long", "short_leaning": "short"}
        old_lean = directions.get(previous.outlook.leaning)
        new_lean = directions.get(current.outlook.leaning)
        if old_lean and new_lean and old_lean != new_lean:
            events.append(
                Transition(
                    "ai_wait_flip",
                    current.ordered_at,
                    new,
                    old_lean,
                    new_lean,
                    (before, prior.conditions),
                    (after, now.conditions),
                    current.timing_status,
                )
            )
    return events


def collect_transitions(
    reports: Sequence[SavedReport], exclusions: Counter[str]
) -> list[Transition]:
    """Compare adjacent runs within one timing cohort; never bridge timed failures."""
    ordered: list[SavedReport | None] = []
    for _, group in groupby(
        sorted(reports, key=lambda row: row.ordered_at), lambda row: row.ordered_at
    ):
        rows = list(group)
        if len(rows) > 1:
            clock = "created_at" if rows[0].completed_at is None else "completed_at"
            exclusions[f"ambiguous_{clock}"] += len(rows)
            ordered.append(None)
        else:
            ordered.append(rows[0])
    events: list[Transition] = []
    seen: set[tuple[Family, Direction, Direction, EvidenceKey, EvidenceKey]] = set()
    for previous, current in pairwise(ordered):
        if previous is None or current is None:
            continue
        old, new = previous.watch, current.watch
        if old is None or new is None:
            continue
        if old.cutoff > new.cutoff or old.observable_at > new.observable_at:
            exclusions["regressing_watch_pair"] += 1
            continue
        if any(status != "ok" for status in old.decision.statuses + new.decision.statuses):
            exclusions["watch_quality_pair"] += 1
            continue
        for event in _pair_events(previous, current):
            key = (event.family, event.prior, event.current, event.before, event.after)
            if key in seen:
                exclusions[f"duplicate_{event.family}"] += 1
                continue
            seen.add(key)
            events.append(event)
    return events


def window_return(
    event: Transition, hours: int, reports: Sequence[SavedReport]
) -> Decimal | Literal["missing_entry", "incomplete_window", "conflicting_bars"]:
    entry = event.entry
    end = entry + hours * HOUR
    bars: dict[datetime, WatchCandle] = {}
    for report in reports:
        watch = report.watch
        if (
            report.timing_status != event.timing_status
            or report.ordered_at <= event.ordered_at
            or watch is None
            or watch.cutoff <= event.watch.cutoff
            or watch.snapshot.symbol != event.watch.snapshot.symbol
        ):
            continue
        for bar in watch.snapshot.series[2].candles:
            if entry <= bar.open_time < end and bars.setdefault(bar.open_time, bar) != bar:
                return "conflicting_bars"
    first = bars.get(entry)
    if first is None:
        return "missing_entry"
    if len(bars) != hours:
        return "incomplete_window"
    return bars[end - HOUR].close / first.open - 1


def _directional(move: Decimal, direction: Direction) -> Decimal | None:
    return {"long": move, "short": -move, "neutral": None}[direction]


def _stats(values: Sequence[Decimal]) -> Stats:
    return {
        "count": len(values),
        "hits": sum(value > 0 for value in values),
        "mean_gross_return": mean(values) if values else None,
    }


def summarize(events: Sequence[Transition], hours: int, reports: Sequence[SavedReport]) -> Summary:
    """Greedy earliest finish among complete windows, independently for each cohort."""
    counts: Counter[str] = Counter()
    current_returns: list[Decimal] = []
    paired_current: list[Decimal] = []
    paired_prior: list[Decimal] = []
    end: datetime | None = None
    for event in sorted(events, key=lambda row: (row.entry, row.ordered_at)):
        counts["changed"] += 1
        counts[
            "changed_watch_evidence" if event.before != event.after else "same_watch_evidence"
        ] += 1
        if event.current == "neutral":
            counts["new_neutral"] += 1
            continue
        counts["new_directional"] += 1
        move = window_return(event, hours, reports)
        if isinstance(move, str):
            counts[move] += 1
            continue
        counts["complete_before_overlap"] += 1
        if end is not None and event.entry < end:
            counts["overlap"] += 1
            continue
        end = event.entry + hours * HOUR
        new = move if event.current == "long" else -move
        current_returns.append(new)
        old = _directional(move, event.prior)
        if old is None:
            counts["prior_abstain"] += 1
        else:
            paired_current.append(new)
            paired_prior.append(old)
    return {
        "counts": dict.fromkeys(
            (
                "changed",
                "changed_watch_evidence",
                "same_watch_evidence",
                "new_neutral",
                "new_directional",
                "complete_before_overlap",
                "missing_entry",
                "incomplete_window",
                "conflicting_bars",
                "overlap",
                "prior_abstain",
            ),
            0,
        )
        | dict(counts),
        "current_all_selected": _stats(current_returns),
        "current_matched_directional_prior": _stats(paired_current),
        "prior_matched_directional": _stats(paired_prior),
        "insufficient_selected_sample": len(current_returns) < MIN_SAMPLE,
        "insufficient_matched_sample": len(paired_prior) < MIN_SAMPLE,
    }


def _audit_timing(reports: Sequence[SavedReport]) -> TimingAudit:
    exclusions: Counter[str] = Counter()
    events = collect_transitions(reports, exclusions)
    return {
        "reports_with_metadata": len(reports),
        "exclusions": dict(exclusions),
        "events": {
            family: {
                f"{hours}h": summarize(
                    [event for event in events if event.family == family], hours, reports
                )
                for hours in (4, 24)
            }
            for family in FAMILIES
        },
    }


def main(args: Sequence[str]) -> int:
    if len(args) != 1 or not Path(args[0]).is_dir():
        print("Usage: python -m tradingagents.transition_audit REPORTS_DIR", file=sys.stderr)
        return 2
    root = Path(args[0]).resolve()
    output: dict[str, str | SymbolAudit] = {
        "method": (
            "Descriptive only. Recorded-completion runs are ordered by completed_at. "
            "This is local tree completion before the marker write, not an exact public release time. "
            "Missing-completion runs are reported separately using save start (created_at), "
            "which does not establish completion. "
            "Entry is the UTC hourly ceiling of max(group order timestamp, Watch observable_at). "
            "Outcome bars use authenticated snapshots from the same timing group with strictly "
            "later order timestamps and Watch cutoffs; gross open-to-h-th-close return; no execution costs. "
            "Watch evidence compares close timestamps and typed conditions: 4h only for setup, all frames for AI. "
            "Earliest complete nonoverlapping windows per symbol, family and horizon. "
            "Prior neutral abstains, not a hit. Missing metadata has no authenticated chronology. "
            f"Fewer than {MIN_SAMPLE} selected or matched observations is insufficient; not a significance test."
        )
    }
    for asset in ("BTC", "ETH"):
        reports, exclusions = load_reports(root, asset)
        cohorts: dict[TimingStatus, list[SavedReport]] = {
            "recorded_completion": [],
            "missing_completion": [],
        }
        for report in reports:
            cohorts[report.timing_status].append(report)
        output[f"{asset}USDT"] = {
            "reports_with_metadata": len(reports),
            "exclusions": dict(exclusions),
            "by_timing_status": {
                status: _audit_timing(cohort) for status, cohort in cohorts.items()
            },
        }
    print(json.dumps(output, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
