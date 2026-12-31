import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tests.test_forecast_integration import state
from tests.test_report_futures_mark import _snapshot, _state
from tests.test_report_runs import Reports
from tradingagents.agents.schemas import PortfolioRating, SpotAdvisor
from tradingagents.dataflows.crypto_watch_models import WatchSnapshot
from tradingagents.forecast_journal import run_facts
from tradingagents.memory import TradingMemoryLog
from tradingagents.report_delta import ReportSnapshot, compare_report
from tradingagents.report_measurements import report_context
from tradingagents.report_prior_call import PriorCallReview, PriorDateComparison
from tradingagents.report_runs import ReportRunMetadata, latest_saved_prior_date, write_run_metadata
from tradingagents.reporting import write_report_tree
from tradingagents.spot_decision import SpotAction, SpotAllocation, derive_spot_action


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


@pytest.mark.parametrize(
    ("matching_review", "include_prior_date"), [(True, True), (False, True), (False, False)]
)
def test_compact_advisor_keeps_same_day_and_prior_date_facts_without_repeating_stages(
    tmp_path: Path, matching_review: bool, include_prior_date: bool
) -> None:
    current_state = _state(_snapshot("BTC"), None)
    current_state.update(trade_date="2026-12-31", final_rating="Hold")
    allocation = SpotAllocation(ticker="BTC-USD", held_quantity=0)
    current_state["spot_allocation_data"] = allocation.model_dump_json()
    current_state["spot_action_data"] = derive_spot_action(
        allocation, PortfolioRating.HOLD
    ).model_dump_json()
    current_state["spot_advisor_data"] = SpotAdvisor(rationale="Range holds.").model_dump_json()
    current, _ = run_facts(current_state)
    watch = current.watch_details
    assert watch is not None
    daily, four, hourly = watch.timeframes
    conditions = tuple(
        condition.model_copy(update={"threshold": condition.threshold + 1})
        if condition.name == "long:close_above_previous_high"
        else condition
        for condition in watch.conditions
    )
    saved = current.model_copy(
        update={
            "watch_details": watch.model_copy(
                update={
                    "timeframes": (
                        daily,
                        four.model_copy(update={"signal": "long", "latest_close": Decimal(1)}),
                        hourly,
                    ),
                    "conditions": conditions,
                }
            ),
            "watch_reasons": ("missing_setup",),
            "spot_action": current.spot_action if matching_review else SpotAction.SELL,
        }
    )
    previous_day = current.model_copy(
        update={
            "trade_date": date(2026, 12, 30),
            "watch_details": watch.model_copy(
                update={"timeframes": (daily.model_copy(update={"signal": "short"}), four, hourly)}
            ),
        }
    )
    stamp = datetime(2026, 12, 31, 8, 23, tzinfo=UTC)
    context = report_context(
        TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")}),
        current_state,
        saved_run=ReportRunMetadata(
            schema_version=1,
            ticker=saved.ticker,
            trade_date=saved.trade_date,
            snapshot=saved,
            created_at=stamp,
        ),
    )
    assert context is not None and context.saved_delta is not None
    details = context.saved_delta.watch_details
    assert details is not None
    context = context.model_copy(
        update={
            "prior_date_comparison": (
                PriorDateComparison(source="journal", delta=compare_report(current, previous_day))
                if include_prior_date
                else None
            ),
            "prior_call_review": PriorCallReview(
                symbol="BTCUSDT",
                created_at=stamp if matching_review else stamp - timedelta(hours=1),
                completed_at=stamp + timedelta(minutes=1),
                previous="short_leaning",
                current=None,
                review_point=None,
                prices=None,
                watch_changes=(details.timeframes[1],),
            ),
        }
    )

    write_report_tree(
        current_state,
        "BTCUSDT",
        tmp_path,
        {"output_language": "English"},
        html=False,
        report_context=context,
    )

    advisor = (tmp_path / "0_summary/decision.md").read_text(encoding="utf-8")
    assert "analysis date=2026-12-31; created at=2026-12-31T08:23:00+00:00" in advisor
    if include_prior_date:
        assert (
            "Previous analysis date: 2026-12-30 (journal); Futures Watch 1d bias short → neutral"
            in advisor
        )
    else:
        assert "Previous analysis date:" not in advisor
        assert advisor.count("Latest saved comparison:") == 1
    assert "4h setup long → neutral" in advisor
    assert ("4h long -> neutral" in advisor) is not matching_review
    assert "close price changed" in advisor
    assert "threshold changed" in advisor
    assert "missing_setup -> neutral_bias" in advisor
    assert "Hold -> Hold" not in advisor
    assert "NO TRADE -> NO TRADE" not in advisor
    assert "wait -> wait" not in advisor
    assert ("SELL -> NO TRADE" in advisor) is not matching_review
    evidence = json.loads((tmp_path / "evidence/report_measurements.json").read_bytes())
    assert evidence["saved_delta"]["watch_details"]["timeframes"][1]["previous"]["signal"] == "long"
    if include_prior_date:
        assert evidence["prior_date_comparison"]["delta"]["previous_date"] == "2026-12-30"
    else:
        assert evidence["prior_date_comparison"] is None
