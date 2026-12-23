import json
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

from tests.test_futures_outlook import payload, snapshot
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import (
    WATCH_SAFETY_LAG,
    Direction,
    WatchCandle,
    WatchSeries,
    WatchSnapshot,
)
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook
from tradingagents.report_delta import ReportSnapshot, WatchDetails
from tradingagents.report_runs import ReportRunMetadata
from tradingagents.transition_audit import Transition, collect_transitions, summarize, window_return
from tradingagents.transition_audit_artifacts import SavedReport, SavedWatch, load_reports

MIDNIGHT = datetime(2024, 5, 1, tzinfo=UTC)
HOUR = timedelta(hours=1)
MINUTE = timedelta(minutes=1)


def report(
    minute: int,
    setup: Direction,
    leaning: Literal["long_leaning", "short_leaning"] = "long_leaning",
) -> SavedReport:
    source = snapshot(direction=1)
    created = MIDNIGHT + minute * MINUTE
    cutoff = created - MINUTE
    source = WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        cutoff=cutoff,
        observable_at=created,
        server_time=cutoff + WATCH_SAFETY_LAG,
        as_of=None,
        series=source.series,
    )
    decision = evaluate_watch(source)
    outlook = FuturesReferenceOutlook.model_validate(payload(source, leaning))
    return SavedReport(
        created,
        SavedWatch(
            source,
            decision.model_copy(update={"setup": setup}),
            cutoff,
            created,
        ),
        outlook,
    )


def bar(hour: int, close: int = 100) -> WatchCandle:
    start = MIDNIGHT + hour * HOUR
    return WatchCandle(
        interval="1h",
        open_time=start,
        close_time=start + HOUR - timedelta(milliseconds=1),
        open=Decimal(100),
        high=Decimal(140),
        low=Decimal(80),
        close=Decimal(close),
        volume=Decimal(1),
    )


def later(*bars: WatchCandle) -> SavedReport:
    created = MIDNIGHT + 30 * HOUR
    cutoff = created - MINUTE
    source = WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        as_of=None,
        server_time=cutoff + WATCH_SAFETY_LAG,
        cutoff=cutoff,
        observable_at=created,
        series=(
            WatchSeries(interval="1d"),
            WatchSeries(interval="4h"),
            WatchSeries(interval="1h", candles=bars),
        ),
    )
    return SavedReport(created, SavedWatch(source, evaluate_watch(source), cutoff, created))


def transition_at(minute: int, prior: Direction = "neutral") -> Transition:
    current = report(2, "long")
    assert current.watch is not None
    return Transition(
        "watch_4h_setup",
        MIDNIGHT + minute * MINUTE,
        current.watch,
        prior,
        "long",
        ((), ()),
        ((), ()),
    )


def test_entry_uses_recorded_creation_and_observation_and_never_shifts_missing_open() -> None:
    event = transition_at(61)
    nonlater = replace(later(bar(2)), created_at=event.ordered_at)
    after = later(bar(1), bar(3), bar(4), bar(5, 120))

    assert event.entry == MIDNIGHT + 2 * HOUR
    assert window_return(event, 4, (nonlater, after)) == "missing_entry"
    assert transition_at(0).entry == MIDNIGHT + HOUR
    assert transition_at(60).entry == MIDNIGHT + HOUR


def test_windows_require_contiguous_bars_and_reject_conflicts() -> None:
    event = transition_at(61)
    full = later(*(bar(h, 120 if h == 5 else 130 if h == 25 else 100) for h in range(2, 26)))

    assert window_return(event, 4, (full, later(bar(2)))) == Decimal("0.2")
    assert window_return(event, 24, (full,)) == Decimal("0.3")
    assert window_return(event, 4, (later(bar(2), bar(4), bar(5), bar(6)),)) == "incomplete_window"
    assert window_return(event, 4, (full, later(bar(3, 120)))) == "conflicting_bars"


def test_overlap_prefers_earliest_window_and_neutral_prior_abstains() -> None:
    events = (transition_at(61), transition_at(121, "short"), transition_at(301, "short"))
    prices = later(*(bar(h, {5: 90, 6: 140, 9: 120}.get(h, 100)) for h in range(2, 10)))

    result = summarize(tuple(reversed(events)), 4, (prices,))

    assert result["counts"]["overlap"] == 1
    assert result["counts"]["prior_abstain"] == 1
    assert result["current_all_selected"] == {
        "count": 2,
        "hits": 1,
        "mean_gross_return": Decimal("0.05"),
    }
    assert result["current_matched_directional_prior"]["mean_gross_return"] == Decimal("0.2")
    assert result["prior_matched_directional"] == {
        "count": 1,
        "hits": 0,
        "mean_gross_return": Decimal("-0.2"),
    }


def test_changed_4h_neutral_and_same_candle_wait_flips_are_distinct_and_deduplicated() -> None:
    rows = (
        report(2, "neutral"),
        report(3, "long", "short_leaning"),
        report(4, "neutral"),
        report(5, "long", "short_leaning"),
    )
    exclusions: Counter[str] = Counter()

    events = collect_transitions(tuple(reversed(rows)), exclusions)

    assert [(e.family, e.prior, e.current) for e in events] == [
        ("watch_4h_setup", "neutral", "long"),
        ("ai_wait_flip", "long", "short"),
        ("watch_4h_setup", "long", "neutral"),
        ("ai_wait_flip", "short", "long"),
    ]
    assert exclusions == {"duplicate_ai_wait_flip": 1, "duplicate_watch_4h_setup": 1}
    setup = summarize([event for event in events if event.family == "watch_4h_setup"], 4, ())
    assert setup["counts"]["same_watch_evidence"] == 2
    assert setup["counts"]["new_directional"] == setup["counts"]["new_neutral"] == 1


def test_same_close_times_classify_changes_by_family_relevant_conditions() -> None:
    first, current = report(2, "neutral"), report(3, "long", "short_leaning")
    assert current.watch is not None
    decision = current.watch.decision
    conditions = tuple(
        condition.model_copy(update={"observed": condition.observed + 1})
        if condition.interval == "1h"
        else condition
        for condition in decision.conditions
    )
    current = replace(
        current,
        watch=replace(
            current.watch,
            decision=decision.model_copy(update={"conditions": conditions}),
        ),
    )

    setup, flip = collect_transitions((first, current), Counter())

    assert summarize((setup,), 4, ())["counts"]["same_watch_evidence"] == 1
    assert summarize((flip,), 4, ())["counts"]["changed_watch_evidence"] == 1


def test_wait_flip_does_not_bridge_missing_outlook_or_count_nonwait() -> None:
    first, last = report(2, "long"), report(4, "long", "short_leaning")
    assert first.watch is not None
    nonwait = replace(
        first,
        watch=replace(
            first.watch,
            decision=first.watch.decision.model_copy(update={"action": "consider_long"}),
        ),
    )

    assert not collect_transitions(
        (first, replace(report(3, "long"), outlook=None), last), Counter()
    )
    assert not collect_transitions((nonwait, last), Counter())


def test_loader_requires_matching_completion_sidecar_and_exact_cutoff(tmp_path: Path) -> None:
    source = snapshot()
    decision = evaluate_watch(source)
    facts = ReportSnapshot(
        ticker="BTC-USD",
        trade_date=(MIDNIGHT - HOUR).date(),
        rating="Hold",
        watch_action=decision.action,
        watch_reasons=decision.reasons,
        watch_details=WatchDetails.from_decision(decision),
        outlook_leaning="short_leaning",
    )
    metadata = ReportRunMetadata(
        schema_version=1,
        ticker=facts.ticker,
        trade_date=facts.trade_date,
        created_at=MIDNIGHT + HOUR,
        snapshot=facts,
    )
    (tmp_path / "BTC-USD_legacy").mkdir()
    invalid = tmp_path / "BTC-USD_invalid" / "evidence"
    invalid.mkdir(parents=True)
    (invalid / "report_run.json").write_text(
        metadata.model_copy(update={"completed_at": MIDNIGHT}).model_dump_json(), encoding="utf-8"
    )
    for name, record in (
        ("good", metadata.model_copy(update={"completed_at": MIDNIGHT + 3 * HOUR})),
        (
            "wrong_cutoff",
            metadata.model_copy(
                update={
                    "trade_date": MIDNIGHT.date(),
                    "snapshot": facts.model_copy(update={"trade_date": MIDNIGHT.date()}),
                    "created_at": MIDNIGHT + 2 * HOUR,
                }
            ),
        ),
    ):
        directory = tmp_path / f"BTC-USD_{name}" / "evidence"
        directory.mkdir(parents=True)
        for filename, text in {
            "report_run.json": record.model_dump_json()
            if record.completed_at is not None
            else record.model_dump_json(exclude={"completed_at"}),
            "report_snapshot.json": record.snapshot.model_dump_json(),
            "crypto_futures_watch.json": source.model_dump_json(),
            "crypto_futures_watch_decision.json": decision.model_dump_json(),
            "crypto_futures_outlook.json": json.dumps(payload(source)),
        }.items():
            (directory / filename).write_text(text, encoding="utf-8")

    reports, exclusions = load_reports(tmp_path.resolve(), "BTC")

    assert exclusions == {
        "missing_metadata": 1,
        "invalid_metadata": 1,
        "historical_cutoff_mismatch": 1,
    }
    legacy, modern = reports
    assert (legacy.timing_status, legacy.ordered_at) == ("missing_completion", MIDNIGHT + 2 * HOUR)
    assert legacy.watch is None
    assert (modern.timing_status, modern.ordered_at) == ("recorded_completion", MIDNIGHT + 3 * HOUR)
    assert modern.outlook is not None and modern.outlook.leaning == "short_leaning"

    result = subprocess.run(
        [sys.executable, "-m", "tradingagents.transition_audit", str(tmp_path)],
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    )
    output = json.loads(result.stdout)
    assert output["BTCUSDT"]["exclusions"] == dict(exclusions)
    timing = output["BTCUSDT"]["by_timing_status"]
    assert {status: group["reports_with_metadata"] for status, group in timing.items()} == {
        "missing_completion": 1,
        "recorded_completion": 1,
    }
    assert output["ETHUSDT"]["reports_with_metadata"] == 0
