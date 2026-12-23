import json
from collections import Counter
from dataclasses import replace
from datetime import timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from tests.test_report_runs import metadata
from tests.test_transition_audit import HOUR, MIDNIGHT, bar, later, report, transition_at
from tradingagents.report_runs import ReportRunMetadata
from tradingagents.transition_audit import collect_transitions, window_return


@pytest.mark.parametrize(
    "stamp",
    ["2024-04-30T23:59:59Z", "2024-05-01T00:00:00", "2024-05-01T01:00:00+01:00", "invalid"],
)
def test_completion_rejects_earlier_naive_nonutc_or_malformed_time(stamp: str) -> None:
    payload = metadata(MIDNIGHT).model_dump(mode="json") | {"completed_at": stamp}

    with pytest.raises(ValidationError):
        ReportRunMetadata.model_validate_json(json.dumps(payload), strict=True)


def test_completion_may_equal_creation() -> None:
    payload = metadata(MIDNIGHT).model_dump(mode="json") | {"completed_at": MIDNIGHT.isoformat()}

    assert (
        ReportRunMetadata.model_validate_json(json.dumps(payload), strict=True).completed_at
        == MIDNIGHT
    )


def test_modern_order_follows_completion_not_start_and_ties_break_adjacency() -> None:
    prior = replace(report(2, "neutral"), completed_at=MIDNIGHT + HOUR)
    current = replace(report(3, "long"), created_at=MIDNIGHT, completed_at=MIDNIGHT + 2 * HOUR)
    exclusions: Counter[str] = Counter()

    (event,) = collect_transitions((current, prior), exclusions)

    assert (event.prior, event.current, event.entry) == ("neutral", "long", MIDNIGHT + 2 * HOUR)
    assert not exclusions
    tied = replace(current, completed_at=prior.completed_at)
    assert not collect_transitions((prior, tied, current), exclusions)
    assert exclusions == {"ambiguous_completed_at": 2}


def test_legacy_and_modern_entries_diverge_and_observation_can_still_dominate() -> None:
    prior, current = report(2, "neutral"), report(3, "long")
    (legacy,) = collect_transitions((prior, current), Counter())
    modern_prior = replace(prior, completed_at=prior.created_at)
    (modern,) = collect_transitions(
        (modern_prior, replace(current, completed_at=MIDNIGHT + HOUR + timedelta(microseconds=1))),
        Counter(),
    )
    observed_later = replace(modern, watch=replace(modern.watch, observable_at=MIDNIGHT + 3 * HOUR))

    assert (legacy.timing_status, legacy.entry) == ("missing_completion", MIDNIGHT + HOUR)
    assert (modern.timing_status, modern.entry) == ("recorded_completion", MIDNIGHT + 2 * HOUR)
    assert observed_later.entry == MIDNIGHT + 3 * HOUR


def test_modern_outcome_requires_later_completion_and_watch_cutoff() -> None:
    event = replace(transition_at(121), timing_status="recorded_completion")
    legacy = later(*(bar(hour, 120) for hour in range(3, 7)))
    same_completion = replace(legacy, created_at=MIDNIGHT, completed_at=event.ordered_at)
    later_completion = replace(same_completion, completed_at=MIDNIGHT + 30 * HOUR)
    assert later_completion.watch is not None
    same_cutoff = replace(
        later_completion, watch=replace(later_completion.watch, cutoff=event.watch.cutoff)
    )

    assert window_return(event, 4, (legacy, same_completion, same_cutoff)) == "missing_entry"
    assert window_return(event, 4, (later_completion,)) == Decimal("0.2")
