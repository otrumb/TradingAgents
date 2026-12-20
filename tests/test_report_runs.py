import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tests.test_forecast_integration import state
from tests.test_futures_outlook import snapshot
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchSeries
from tradingagents.graph.run_reports import RunReports
from tradingagents.memory import TradingMemoryLog
from tradingagents.report_delta import ReportSnapshot, WatchDetails
from tradingagents.report_measurements import report_context
from tradingagents.report_prior_levels import observe_prior_levels
from tradingagents.report_runs import (
    ReportRunMetadata,
    latest_prior_run,
    latest_saved_run,
    write_run_metadata,
)


class Reports(RunReports):
    def __init__(self, root: Path) -> None:
        self.config = {"results_dir": str(root)}
        self.memory_log = TradingMemoryLog({"memory_log_path": str(root / "journal.md")})
        self.selected_analysts = ()


def test_same_day_rerun_compares_report_without_journal_samples(tmp_path: Path) -> None:
    reports = Reports(tmp_path)
    first = tmp_path / "reports/BTCUSDT_first"
    second = tmp_path / "reports/BTCUSDT_second"
    reports.save_reports(state(), "BTCUSDT", first, html=False)
    current = state() | {"final_rating": "Buy"}

    reports.save_reports(current, "BTCUSDT", second, html=False)

    context = json.loads((second / "evidence/report_measurements.json").read_text())
    prior = ReportRunMetadata.model_validate_json((first / "evidence/report_run.json").read_bytes())
    assert context["delta_scope"] == "same_trade_date"
    assert context["prior_run_created_at"] == prior.model_dump(mode="json")["created_at"]
    rendered = (second / "9_measurements/measurements.md").read_text(encoding="utf-8")
    assert prior.created_at.isoformat() in rendered
    assert context["delta_scope"] in rendered
    assert (
        f"- Comparison baseline: saved report; analysis date={prior.trade_date}; "
        f"created at={prior.created_at.isoformat()} (UTC)"
    ) in rendered
    assert "Comparison baseline: journal" not in rendered
    assert context["delta"]["rating"] == {"previous": "Hold", "current": "Buy"}
    assert reports.memory_log.load_entries() == []
    assert context["scores"] == []
    assert context["aggregate"]["total_count"] == 0


def metadata(stamp: datetime, rating: str = "Hold") -> ReportRunMetadata:
    return ReportRunMetadata.model_validate_json(
        json.dumps(
            {
                "schema_version": 1,
                "ticker": "BTCUSDT",
                "trade_date": "2026-01-08",
                "created_at": stamp.isoformat(),
                "snapshot": {"ticker": "BTCUSDT", "trade_date": "2026-01-08", "rating": rating},
            }
        ),
        strict=True,
    )


def test_latest_saved_run_uses_latest_prior_date_and_strict_watch_cutoff(tmp_path: Path) -> None:
    current = metadata(datetime(2026, 1, 9, tzinfo=UTC)).model_copy(
        update={
            "trade_date": date(2026, 1, 9),
            "snapshot": metadata(datetime(2026, 1, 9, tzinfo=UTC)).snapshot.model_copy(
                update={"trade_date": date(2026, 1, 9)}
            ),
        }
    )
    source = snapshot()
    prior = metadata(datetime(2026, 1, 8, 12, tzinfo=UTC), "Buy")
    directory = tmp_path / "BTCUSDT_prior_date"
    directory.mkdir()
    write_run_metadata(directory, prior)
    evidence = directory / "evidence"
    decision = evaluate_watch(source)
    prior_snapshot = prior.snapshot.model_copy(
        update={
            "watch_action": decision.action,
            "watch_details": WatchDetails.from_decision(decision),
            "watch_reasons": decision.reasons,
        }
    )
    write_run_metadata(directory, prior.model_copy(update={"snapshot": prior_snapshot}))
    (evidence / "report_snapshot.json").write_text(prior_snapshot.model_dump_json())
    (evidence / "crypto_futures_watch_decision.json").write_text(decision.model_dump_json())
    (evidence / "crypto_futures_watch.json").write_text(source.model_dump_json())
    current_watch = source.model_copy(
        update={
            "cutoff": source.cutoff + timedelta(hours=1),
            "as_of": source.as_of + timedelta(hours=1),
            "observable_at": source.observable_at + timedelta(hours=1),
        }
    )

    selected = latest_saved_run(tmp_path, tmp_path / "BTCUSDT_current", current, current_watch)

    assert selected is not None
    assert selected.metadata.trade_date == date(2026, 1, 8)
    assert selected.metadata.snapshot.rating == "Buy"
    assert selected.watch == source


def test_latest_saved_run_excludes_future_trade_date_and_equal_creation(tmp_path: Path) -> None:
    now = datetime(2026, 1, 9, tzinfo=UTC)
    current = metadata(now).model_copy(
        update={
            "trade_date": date(2026, 1, 9),
            "snapshot": metadata(now).snapshot.model_copy(update={"trade_date": date(2026, 1, 9)}),
        }
    )
    for name, trade_date, stamp in (
        ("BTCUSDT_future_date", date(2026, 1, 10), now - timedelta(hours=1)),
        ("BTCUSDT_equal_time", date(2026, 1, 8), now),
    ):
        directory = tmp_path / name
        directory.mkdir()
        candidate = metadata(stamp).model_copy(
            update={
                "trade_date": trade_date,
                "snapshot": metadata(stamp).snapshot.model_copy(update={"trade_date": trade_date}),
            }
        )
        write_run_metadata(directory, candidate)

    assert latest_saved_run(tmp_path, tmp_path / "BTCUSDT_current", current, None) is None


def test_latest_saved_run_does_not_authenticate_or_substitute_older_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 1, 9, tzinfo=UTC)
    current = metadata(now).model_copy(
        update={
            "trade_date": date(2026, 1, 9),
            "snapshot": metadata(now).snapshot.model_copy(update={"trade_date": date(2026, 1, 9)}),
        }
    )
    for name, stamp, rating in (
        ("BTCUSDT_older", now - timedelta(hours=2), "Buy"),
        ("BTCUSDT_winner", now - timedelta(hours=1), "Sell"),
    ):
        directory = tmp_path / name
        directory.mkdir()
        write_run_metadata(directory, metadata(stamp, rating))
    calls = []

    def record(directory: Path, root: Path, *, require_evidence: bool):
        calls.append((directory.name, require_evidence))
        return None

    monkeypatch.setattr("tradingagents.report_runs._watch_artifacts", record)

    selected = latest_saved_run(tmp_path, tmp_path / "BTCUSDT_current", current, None)

    assert selected is not None
    assert selected.metadata.snapshot.rating == "Sell"
    assert selected.watch is None
    assert calls == [("BTCUSDT_winner", True)]


def test_latest_prior_run_recovers_only_selected_candidate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = datetime(2026, 2, 1, tzinfo=UTC)
    for name, stamp, rating in (
        ("BTCUSDT_older", now - timedelta(hours=2), "Buy"),
        ("BTCUSDT_winner", now - timedelta(hours=1), "Sell"),
    ):
        directory = tmp_path / name
        directory.mkdir()
        write_run_metadata(directory, metadata(stamp, rating))
    calls = []

    def record(directory: Path, root: Path, *, require_evidence: bool):
        calls.append((directory.name, require_evidence))
        return None

    monkeypatch.setattr("tradingagents.report_runs._watch_artifacts", record)

    selected = latest_prior_run(tmp_path, tmp_path / "BTCUSDT_current", metadata(now))

    assert selected is not None
    assert selected.snapshot.rating == "Sell"
    assert calls == [("BTCUSDT_winner", False)]


def test_untrusted_prior_watch_keeps_spot_delta_but_marks_watch_unavailable(tmp_path: Path) -> None:
    source = metadata(datetime(2026, 1, 8, tzinfo=UTC), "Buy")
    prior = source.model_copy(
        update={
            "snapshot": source.snapshot.model_copy(
                update={"spot_action": "NO TRADE", "watch_action": "wait"}
            )
        }
    )

    context = report_context(
        Reports(tmp_path).memory_log,
        state(),
        saved_run=prior,
        saved_watch_comparable=False,
    )

    assert context is not None
    assert context.delta is None
    assert context.saved_delta is not None
    assert context.saved_delta.spot_action.previous == "NO TRADE"
    assert context.saved_delta.watch_action.previous is None
    assert context.saved_watch_delta_status == "unavailable_missing_comparable_watch_details"


def test_old_levels_differ_from_current_rolling_and_record_touch_return() -> None:
    prior = snapshot()
    one_hour = prior.series[2]
    latest = one_hour.candles[-1]
    first = latest.model_copy(
        update={
            "open_time": latest.open_time + timedelta(hours=1),
            "close_time": latest.close_time + timedelta(hours=1),
            "open": Decimal(200),
            "high": Decimal(205),
            "low": Decimal(200),
            "close": Decimal(200),
        }
    )
    second = first.model_copy(
        update={
            "open_time": first.open_time + timedelta(hours=1),
            "close_time": first.close_time + timedelta(hours=1),
            "open": Decimal(200),
            "high": Decimal(250),
            "low": Decimal(199),
            "close": Decimal(201),
        }
    )
    current = prior.model_copy(
        update={
            "cutoff": prior.cutoff + timedelta(hours=3),
            "as_of": prior.as_of + timedelta(hours=3),
            "observable_at": prior.observable_at + timedelta(hours=3),
            "series": (
                *prior.series[:2],
                WatchSeries(interval="1h", candles=(*one_hour.candles, first, second)),
            ),
        }
    )

    result = observe_prior_levels(prior, current)

    assert result.status == "available"
    assert result.resistance is not None
    assert result.resistance.level == Decimal(201)
    assert result.resistance.status == "touched_returned"
    assert result.resistance.touch_time == first.close_time
    assert result.resistance.touch_extreme == Decimal(205)
    assert max(c.high for c in current.series[2].candles[-21:-1]) == Decimal(205)
    assert result.retest_lifecycle == "not_assessed"


def test_old_levels_mark_two_boundary_candle_ambiguous_without_return_claim() -> None:
    prior = snapshot()
    hourly = prior.series[2]
    latest = hourly.candles[-1]
    both = latest.model_copy(
        update={
            "open_time": latest.open_time + timedelta(hours=1),
            "close_time": latest.close_time + timedelta(hours=1),
            "open": Decimal(200),
            "high": Decimal(202),
            "low": Decimal(198),
            "close": Decimal(200),
        }
    )
    current = prior.model_copy(
        update={
            "cutoff": prior.cutoff + timedelta(hours=2),
            "as_of": prior.as_of + timedelta(hours=2),
            "observable_at": prior.observable_at + timedelta(hours=2),
            "series": (
                *prior.series[:2],
                WatchSeries(interval="1h", candles=(*hourly.candles, both)),
            ),
        }
    )

    result = observe_prior_levels(prior, current)

    assert result.support is not None and result.resistance is not None
    assert result.support.status == result.resistance.status == "two_boundaries_ambiguous"
    assert result.support.touch_extreme == Decimal(198)
    assert result.resistance.touch_extreme == Decimal(202)
    assert result.support.touch_close == result.resistance.touch_close == Decimal(200)
    assert result.support.return_time is None and result.resistance.return_time is None


@pytest.mark.parametrize("case", ["gap", "missing"])
def test_old_levels_are_explicitly_unavailable_for_uncertain_history(case: str) -> None:
    prior = snapshot()
    current = None
    if case == "gap":
        hourly = prior.series[2]
        latest = hourly.candles[-1]
        next_bar = latest.model_copy(
            update={
                "open_time": latest.open_time + timedelta(hours=2),
                "close_time": latest.close_time + timedelta(hours=2),
            }
        )
        current = prior.model_copy(
            update={
                "cutoff": prior.cutoff + timedelta(hours=3),
                "as_of": prior.as_of + timedelta(hours=3),
                "observable_at": prior.observable_at + timedelta(hours=3),
                "series": (
                    *prior.series[:2],
                    WatchSeries(interval="1h", candles=(*hourly.candles, next_bar)),
                ),
            }
        )

    result = observe_prior_levels(prior, current)

    assert result.status == "unavailable"
    assert result.reason == (
        "non_contiguous_1h_history" if case == "gap" else "missing_authenticated_watch"
    )
    assert result.retest_lifecycle == "not_assessed"


def test_first_run_publishes_utc_metadata_and_unavailable_delta(tmp_path: Path) -> None:
    destination = tmp_path / "reports/BTCUSDT_first"
    reports = Reports(tmp_path)

    reports.save_reports(state(), "BTCUSDT", destination, html=False)

    run = ReportRunMetadata.model_validate_json(
        (destination / "evidence/report_run.json").read_bytes()
    )
    context = json.loads((destination / "evidence/report_measurements.json").read_text())
    assert run.created_at.utcoffset() == timedelta(0)
    assert run.snapshot.rating == "Hold"
    assert context["delta_scope"] == "unavailable"
    assert context["prior_run_created_at"] is None
    assert context["delta"] is None
    rendered = (destination / "9_measurements/measurements.md").read_text(encoding="utf-8")
    assert "- Comparison baseline: unavailable" in rendered
    assert "Comparison baseline: saved report" not in rendered
    assert "Comparison baseline: journal" not in rendered
    assert "analysis date=" not in rendered


def test_prior_date_journal_fallback_has_no_run_timestamp(tmp_path: Path) -> None:
    reports = Reports(tmp_path)
    reports.memory_log.store_decision(
        "BTCUSDT",
        "2026-01-07",
        "Rating: Buy",
        extensions={
            "report_snapshot": ReportSnapshot(
                ticker="BTCUSDT",
                trade_date=date(2026, 1, 7),
                rating="Buy",
            ).model_dump(mode="json"),
        },
    )
    before = (tmp_path / "journal.md").read_bytes()
    destination = tmp_path / "reports/BTCUSDT_current"

    reports.save_reports(state(), "BTCUSDT", destination, html=False)

    context = json.loads((destination / "evidence/report_measurements.json").read_text())
    assert context["delta_scope"] == "prior_trade_date"
    assert context["prior_run_created_at"] is None
    assert context["delta"]["rating"] == {"previous": "Buy", "current": "Hold"}
    rendered = (destination / "9_measurements/measurements.md").read_text(encoding="utf-8")
    assert (
        "- Comparison baseline: journal; analysis date=2026-01-07; no run time recorded"
    ) in rendered
    assert "Comparison baseline: saved report" not in rendered
    assert (tmp_path / "journal.md").read_bytes() == before


@pytest.mark.parametrize(
    "invalid",
    [
        "malformed",
        "future",
        "equal",
        "naive",
        "wrong_ticker",
        "wrong_date",
        "schema",
        "extra",
        "stale",
        "missing_schema",
    ],
)
def test_invalid_sidecars_do_not_hide_older_valid_run(tmp_path: Path, invalid: str) -> None:
    now = datetime(2026, 2, 1, tzinfo=UTC)
    current = metadata(now)
    old = metadata(now - timedelta(days=30), "Buy")
    write_run_metadata(tmp_path, old)
    valid_dir = tmp_path / "BTCUSDT_old"
    valid_dir.mkdir()
    write_run_metadata(valid_dir, old)
    bad_dir = tmp_path / "BTCUSDT_bad"
    (bad_dir / "evidence").mkdir(parents=True)
    document = metadata(now - timedelta(hours=1)).model_dump(mode="json")
    changes = {
        "future": {"created_at": (now + timedelta(seconds=1)).isoformat()},
        "equal": {"created_at": now.isoformat()},
        "naive": {"created_at": "2026-01-31T23:00:00"},
        "wrong_ticker": {"ticker": "ETHUSDT"},
        "wrong_date": {"trade_date": "2026-01-07"},
        "schema": {"schema_version": 2},
        "extra": {"unknown": True},
    }
    document.update(changes.get(invalid, {}))
    if invalid == "stale":
        document = document["snapshot"]
    if invalid == "missing_schema":
        del document["schema_version"]
    (bad_dir / "evidence/report_run.json").write_text(
        "{" if invalid == "malformed" else json.dumps(document),
        encoding="utf-8",
    )

    assert latest_prior_run(tmp_path, tmp_path / "BTCUSDT_current", current) == old


def test_timestamp_then_path_name_selects_prior_and_excludes_destination(tmp_path: Path) -> None:
    now = datetime(2026, 2, 1, tzinfo=UTC)
    for name, stamp, rating in (
        ("BTCUSDT_z_old", now - timedelta(days=2), "Sell"),
        ("BTCUSDT_a", now - timedelta(days=1), "Hold"),
        ("BTCUSDT_b", now - timedelta(days=1), "Buy"),
        ("BTCUSDT_current", now - timedelta(seconds=1), "Sell"),
        ("ETHUSDT_other", now - timedelta(seconds=1), "Sell"),
    ):
        directory = tmp_path / name
        directory.mkdir()
        write_run_metadata(directory, metadata(stamp, rating))

    selected = latest_prior_run(tmp_path, tmp_path / "BTCUSDT_current", metadata(now))

    assert selected is not None
    assert selected.snapshot.rating == "Buy"


def test_failed_tree_has_no_completion_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "reports/BTCUSDT_current"
    reports = Reports(tmp_path)
    reports.save_reports(state(), "BTCUSDT", destination, html=False)

    def fail(*args, **kwargs):
        raise OSError("report tree failed")

    monkeypatch.setattr("tradingagents.graph.run_reports.write_report_tree", fail)
    with pytest.raises(OSError, match="report tree failed"):
        reports.save_reports(state(), "BTCUSDT", destination, html=False)

    assert not (destination / "evidence/report_run.json").exists()


def test_sidecar_normalized_ticker_takes_priority_over_journal(tmp_path: Path) -> None:
    reports = Reports(tmp_path)
    reports.memory_log.store_decision(
        "BTCUSDT",
        "2026-01-07",
        "Rating: Buy",
        extensions={
            "report_snapshot": ReportSnapshot(
                ticker="BTCUSDT",
                trade_date=date(2026, 1, 7),
                rating="Buy",
            ).model_dump(mode="json"),
        },
    )
    directory = tmp_path / "reports/BTCUSDT_prior"
    directory.mkdir(parents=True)
    prior = metadata(datetime(2026, 1, 1, tzinfo=UTC), "Sell")
    prior = prior.model_copy(
        update={
            "ticker": "BTC-USD",
            "snapshot": prior.snapshot.model_copy(update={"ticker": "BTC-USD"}),
        }
    )
    write_run_metadata(directory, prior)
    before = (tmp_path / "journal.md").read_bytes()
    destination = tmp_path / "reports/BTCUSDT_current"

    reports.save_reports(state(), "BTCUSDT", destination, html=False)

    context = json.loads((destination / "evidence/report_measurements.json").read_text())
    assert context["delta"]["rating"] == {"previous": "Sell", "current": "Hold"}
    assert (tmp_path / "journal.md").read_bytes() == before


@pytest.mark.parametrize(
    ("mismatch", "expected"),
    [
        (None, ("missing_trigger",)),
        ("decision_identity", None),
        ("decision_details", None),
        ("evidence", None),
        ("snapshot", None),
    ],
)
def test_prior_run_recovers_reasons_only_from_matching_typed_watch_artifacts(
    tmp_path: Path, mismatch: str | None, expected: tuple[str, ...] | None
) -> None:
    source = snapshot()
    decision = evaluate_watch(source)
    previous = ReportSnapshot(
        ticker="BTCUSDT",
        trade_date=date(2026, 1, 8),
        rating="Hold",
        watch_action=decision.action,
        watch_details=WatchDetails.from_decision(decision),
    )
    prior = ReportRunMetadata(
        schema_version=1,
        ticker="BTCUSDT",
        trade_date=previous.trade_date,
        created_at=datetime(2026, 1, 8, tzinfo=UTC),
        snapshot=previous,
    )
    directory = tmp_path / "BTCUSDT_prior"
    directory.mkdir()
    write_run_metadata(directory, prior)
    evidence = directory / "evidence"
    (evidence / "report_snapshot.json").write_text(
        previous.model_copy(update={"outlook_leaning": "long_leaning"}).model_dump_json()
        if mismatch == "snapshot"
        else previous.model_dump_json(),
        encoding="utf-8",
    )
    artifact = decision
    if mismatch == "decision_identity":
        artifact = decision.model_copy(update={"asset": "ETH", "symbol": "ETHUSDT"})
    elif mismatch == "decision_details":
        artifact = decision.model_copy(
            update={"latest_closes": (*decision.latest_closes[:2], Decimal(1))}
        )
    (evidence / "crypto_futures_watch_decision.json").write_text(
        artifact.model_dump_json(), encoding="utf-8"
    )
    if mismatch == "evidence":
        mismatched_source = source.model_copy(update={"asset": "ETH", "symbol": "ETHUSDT"})
        (evidence / "crypto_futures_watch.json").write_text(
            mismatched_source.model_dump_json(), encoding="utf-8"
        )

    selected = latest_prior_run(
        tmp_path,
        tmp_path / "BTCUSDT_current",
        prior.model_copy(update={"created_at": prior.created_at + timedelta(hours=1)}),
    )

    assert selected is not None
    assert selected.snapshot.watch_reasons == expected
