import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from tests.test_forecast_integration import state
from tests.test_report_runs import Reports
from tradingagents.dataflows.crypto_watch_models import WatchSnapshot
from tradingagents.report_delta import ReportSnapshot
from tradingagents.report_runs import ReportRunMetadata, latest_saved_prior_date, write_run_metadata


@pytest.mark.parametrize("same_day", [True, False])
def test_prior_date_journal_comparison_only_supplements_same_day_saved_run(
    tmp_path: Path, same_day: bool
) -> None:
    reports = Reports(tmp_path)
    today = date(2026, 1, 8)
    yesterday = today - timedelta(days=1)
    previous_date = today if same_day else yesterday
    latest = tmp_path / "reports/BTCUSDT_latest"
    latest.mkdir(parents=True)
    write_run_metadata(
        latest,
        ReportRunMetadata(
            schema_version=1,
            ticker="BTCUSDT",
            trade_date=previous_date,
            created_at=datetime(2026, 1, 8, tzinfo=UTC),
            snapshot=ReportSnapshot(ticker="BTCUSDT", trade_date=previous_date, rating="Sell"),
        ),
    )
    reports.memory_log.store_decision(
        "BTCUSDT",
        yesterday.isoformat(),
        "Rating: Buy",
        extensions={
            "report_snapshot": ReportSnapshot(
                ticker="BTCUSDT", trade_date=yesterday, rating="Buy"
            ).model_dump(mode="json"),
        },
    )
    journal = tmp_path / "journal.md"
    before = journal.read_bytes()
    destination = tmp_path / "reports/BTCUSDT_current"

    reports.save_reports(state(), "BTCUSDT", destination, html=False)

    context = json.loads((destination / "evidence/report_measurements.json").read_bytes())
    summary = (destination / "complete_report.md").read_text(encoding="utf-8")
    assert context["saved_delta"]["rating"] == {"previous": "Sell", "current": "Hold"}
    if same_day:
        extra = context.get("prior_date_comparison")
        assert extra is not None
        assert extra["source"] == "journal"
        assert extra["delta"]["previous_date"] == yesterday.isoformat()
        assert extra["delta"]["rating"] == {"previous": "Buy", "current": "Hold"}
        assert context["delta_scope"] == "same_trade_date"
        assert "Previous analysis date: 2026-01-07 (journal); Spot rating Buy → Hold" in summary
    else:
        assert context.get("prior_date_comparison") is None
        assert context["delta_scope"] == "prior_trade_date"
        assert "Previous analysis date:" not in summary
    assert context["scores"] == []
    assert journal.read_bytes() == before


def test_saved_prior_date_ignores_unverified_or_late_reports(tmp_path: Path) -> None:
    watch = WatchSnapshot.model_validate_json(state()["crypto_futures_watch_evidence"])
    assert watch.observable_at is not None
    now = watch.observable_at
    today = date(2026, 1, 8)
    current = ReportRunMetadata(
        schema_version=1,
        ticker="BTCUSDT",
        trade_date=today,
        created_at=now + timedelta(hours=1),
        snapshot=ReportSnapshot(ticker="BTCUSDT", trade_date=today, rating="Hold"),
    )
    for name, days, rating, verified, complete in (
        ("authenticated", 2, "Buy", True, now - timedelta(hours=1)),
        ("forged", 1, "Sell", False, now - timedelta(minutes=5)),
        ("late", 1, "Sell", True, now),
        ("same_day", 0, "Sell", True, now - timedelta(minutes=5)),
    ):
        folder = tmp_path / f"BTCUSDT_{name}"
        folder.mkdir()
        previous_date = today - timedelta(days=days)
        prior = ReportSnapshot(
            ticker="BTCUSDT",
            trade_date=previous_date,
            rating=rating,
            outlook_leaning="long_leaning",
        )
        write_run_metadata(
            folder,
            ReportRunMetadata(
                schema_version=1,
                ticker="BTCUSDT",
                trade_date=previous_date,
                created_at=complete - timedelta(seconds=1),
                completed_at=complete,
                snapshot=prior,
            ),
        )
        artifact = (
            prior
            if verified
            else ReportSnapshot(ticker="BTCUSDT", trade_date=previous_date, rating="Hold")
        )
        (folder / "evidence/report_snapshot.json").write_text(artifact.model_dump_json())

    selected = latest_saved_prior_date(tmp_path, tmp_path / "BTCUSDT_current", current, watch)

    assert selected is not None
    assert selected.trade_date == date(2026, 1, 6)
    assert selected.rating == "Buy"
    assert selected.outlook_leaning is None
