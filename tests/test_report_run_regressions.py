import errno
import json
from datetime import UTC, date, datetime, timedelta, tzinfo
from pathlib import Path

import pytest

from tests.test_forecast_integration import state
from tests.test_futures_outlook import snapshot
from tests.test_report_runs import Reports, metadata
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.graph import run_reports
from tradingagents.report_delta import ReportSnapshot, WatchDetails, compare_report
from tradingagents.report_measurements import report_context
from tradingagents.report_runs import ReportRunMetadata, latest_prior_run, write_run_metadata
from tradingagents.report_summary_context import saved_comparison_summary
from tradingagents.reporting import write_report_tree


def test_save_samples_completion_after_real_tree_and_before_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "reports/BTCUSDT_current"
    marker = destination / "evidence/report_run.json"
    started = datetime(2026, 1, 9, tzinfo=UTC)
    finished = started + timedelta(seconds=5)
    tree_finished = False

    class Clock:
        @staticmethod
        def now(tz: tzinfo) -> datetime:
            assert tz == UTC and not marker.exists()
            return finished if tree_finished else started

    def write_tree(*args, **kwargs) -> Path:
        nonlocal tree_finished
        result = write_report_tree(*args, **kwargs)
        assert result.is_file() and not marker.exists()
        tree_finished = True
        return result

    monkeypatch.setattr(run_reports, "datetime", Clock)
    monkeypatch.setattr(run_reports, "write_report_tree", write_tree)

    Reports(tmp_path).save_reports(state(), "BTCUSDT", destination, html=False)

    run = ReportRunMetadata.model_validate_json(marker.read_bytes(), strict=True)
    assert (run.created_at, run.completed_at) == (started, finished)


@pytest.mark.parametrize("fail", [False, True])
def test_direct_rewrite_clears_completion_marker_before_composition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    write_run_metadata(tmp_path, metadata(datetime(2026, 1, 8, tzinfo=UTC)))
    marker = tmp_path / "evidence/report_run.json"
    if fail:

        def fail_composition(*args, **kwargs):
            assert not marker.exists()
            raise OSError("composition failed")

        monkeypatch.setattr("tradingagents.reporting._report_parts", fail_composition)
        with pytest.raises(OSError, match="composition failed"):
            write_report_tree(state(), "BTCUSDT", tmp_path, html=False)
    else:
        write_report_tree(state(), "BTCUSDT", tmp_path, html=False)
    assert not marker.exists()


@pytest.mark.parametrize("link_kind", ["sidecar", "evidence_inside", "evidence_outside"])
def test_symlink_sidecar_or_escaped_evidence_cannot_be_prior(
    tmp_path: Path, link_kind: str
) -> None:
    root = tmp_path / "reports"
    root.mkdir()
    candidate = root / "BTCUSDT_linked"
    candidate.mkdir()
    target = (tmp_path if link_kind == "evidence_outside" else root) / "source"
    target.mkdir()
    now = datetime(2026, 1, 8, tzinfo=UTC)
    write_run_metadata(target, metadata(now - timedelta(hours=1), "Sell"))
    if link_kind == "sidecar":
        (candidate / "evidence").mkdir()
        link = candidate / "evidence/report_run.json"
        source = target / "evidence/report_run.json"
    else:
        link = candidate / "evidence"
        source = target / "evidence"
    try:
        link.symlink_to(source, target_is_directory=link_kind != "sidecar")
    except OSError as exc:
        if exc.errno in {errno.EACCES, errno.EPERM} or getattr(exc, "winerror", None) == 1314:
            pytest.skip(f"OS denied symlink creation: {exc}")
        raise

    assert latest_prior_run(root, root / "BTCUSDT_current", metadata(now)) is None


@pytest.mark.parametrize("failure", [OSError("unreadable path"), RuntimeError("symlink loop")])
def test_sidecar_resolution_failure_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: Exception
) -> None:
    candidate = tmp_path / "BTCUSDT_prior"
    candidate.mkdir()
    now = datetime(2026, 1, 8, tzinfo=UTC)
    write_run_metadata(candidate, metadata(now - timedelta(hours=1)))
    sidecar = candidate / "evidence/report_run.json"
    resolve = Path.resolve

    def resolve_path(path: Path, *args, **kwargs) -> Path:
        if path == sidecar:
            raise failure
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve_path)
    assert latest_prior_run(tmp_path, tmp_path / "BTCUSDT_current", metadata(now)) is None


def test_older_date_sidecar_yields_to_newer_journal_snapshot(tmp_path: Path) -> None:
    reports = Reports(tmp_path)
    reports.memory_log.store_decision(
        "BTCUSDT",
        "2026-01-07",
        "Rating: Buy",
        extensions={
            "report_snapshot": ReportSnapshot(
                ticker="BTCUSDT", trade_date=date(2026, 1, 7), rating="Buy"
            ).model_dump(mode="json")
        },
    )
    prior = metadata(datetime(2026, 1, 8, tzinfo=UTC), "Sell")
    prior = prior.model_copy(
        update={
            "trade_date": date(2026, 1, 6),
            "snapshot": prior.snapshot.model_copy(update={"trade_date": date(2026, 1, 6)}),
        }
    )
    directory = tmp_path / "reports/BTCUSDT_old"
    directory.mkdir(parents=True)
    write_run_metadata(directory, prior)
    before = (tmp_path / "journal.md").read_bytes()
    destination = tmp_path / "reports/BTCUSDT_current"

    reports.save_reports(state(), "BTCUSDT", destination, html=False)

    context = json.loads((destination / "evidence/report_measurements.json").read_bytes())
    assert context["delta"]["rating"] == {"previous": "Buy", "current": "Hold"}
    assert context["delta_scope"] == "prior_trade_date"
    assert context["prior_run_created_at"] is None
    rendered = (destination / "9_measurements/measurements.md").read_text(encoding="utf-8")
    assert (
        "- Comparison baseline: journal; analysis date=2026-01-07; no run time recorded"
    ) in rendered
    assert "Comparison baseline: saved report" not in rendered
    assert prior.created_at.isoformat() not in rendered
    assert (tmp_path / "journal.md").read_bytes() == before


def test_equal_date_journal_and_saved_run_remain_distinct_baselines(tmp_path: Path) -> None:
    reports = Reports(tmp_path)
    reports.memory_log.store_decision(
        "BTCUSDT",
        "2026-01-07",
        "Rating: Underweight",
        extensions={
            "report_snapshot": ReportSnapshot(
                ticker="BTCUSDT", trade_date=date(2026, 1, 7), rating="Underweight"
            ).model_dump(mode="json")
        },
    )
    prior = metadata(datetime(2026, 1, 7, 12, tzinfo=UTC), "Hold").model_copy(
        update={
            "trade_date": date(2026, 1, 7),
            "snapshot": metadata(datetime(2026, 1, 7, 12, tzinfo=UTC), "Hold").snapshot.model_copy(
                update={"trade_date": date(2026, 1, 7), "watch_action": "wait"}
            ),
        }
    )
    directory = tmp_path / "reports/BTCUSDT_saved"
    directory.mkdir(parents=True)
    write_run_metadata(directory, prior)
    destination = tmp_path / "reports/BTCUSDT_current"

    reports.save_reports(state(), "BTCUSDT", destination, html=False)

    context = json.loads((destination / "evidence/report_measurements.json").read_bytes())
    summary = (destination / "0_summary/decision.md").read_text(encoding="utf-8")
    assert context["delta"]["rating"] == {"previous": "Underweight", "current": "Hold"}
    assert context["delta_scope"] == "prior_trade_date"
    assert context["prior_run_created_at"] is None
    assert context["saved_delta"]["rating"] == {"previous": "Hold", "current": "Hold"}
    assert context["saved_run_created_at"] == prior.created_at.isoformat().replace("+00:00", "Z")
    assert context["saved_delta"]["watch_action"] == {
        "previous": None,
        "current": "wait",
    }
    assert "Comparison baseline: journal; analysis date=2026-01-07" in summary
    assert "Latest saved comparison: analysis date=2026-01-07" in summary
    assert "Market Bias Hold -> Hold" in summary
    assert "Futures Watch unavailable -> wait" in summary


def test_saved_comparison_renders_authenticated_watch_detail_transitions(tmp_path: Path) -> None:
    current_watch = evaluate_watch(snapshot())
    previous_watch = current_watch.model_copy(
        update={
            "setup": "long",
            "reasons": ("timeframe_conflict",),
        }
    )
    current_watch = current_watch.model_copy(
        update={"setup": "neutral", "reasons": ("missing_setup",)}
    )
    previous = ReportSnapshot(
        ticker="BTCUSDT",
        trade_date=date(2026, 1, 7),
        rating="Hold",
        watch_action="wait",
        watch_details=WatchDetails.from_decision(previous_watch),
        watch_reasons=previous_watch.reasons,
    )
    current = previous.model_copy(
        update={
            "trade_date": date(2026, 1, 8),
            "watch_details": WatchDetails.from_decision(current_watch),
            "watch_reasons": current_watch.reasons,
        }
    )
    context = report_context(Reports(tmp_path).memory_log, state())
    assert context is not None
    context = context.model_copy(
        update={
            "saved_delta": compare_report(current, previous),
            "saved_run_created_at": datetime(2026, 1, 7, 12, tzinfo=UTC),
            "saved_watch_delta_status": "available",
        }
    )

    rendered = saved_comparison_summary(context, "en")
    assert "Saved Watch changes: 4h long -> neutral" in rendered
    assert "WAIT reason timeframe_conflict -> missing_setup" in rendered
    assert "Changes vs baseline" not in rendered
