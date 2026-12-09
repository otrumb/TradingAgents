import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_crypto_forecast import STAMP, bar, forecast, series
from tests.test_crypto_forecast_cohorts import row
from tests.test_forecast_integration import state
from tradingagents.dataflows.crypto_entry_worth import classify_entry_worth
from tradingagents.dataflows.crypto_forecast_cohorts import CohortRow
from tradingagents.dataflows.crypto_forecast_models import ForecastScore, FuturesForecast
from tradingagents.dataflows.crypto_forecast_scoring import score_forecast
from tradingagents.dataflows.crypto_models import SourceFailure
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchSeries, WatchSnapshot
from tradingagents.graph.run_reports import RunReports
from tradingagents.journal_audit import AuditQuery, audit_journal
from tradingagents.memory import TradingMemoryLog, journal_records as codec
from tradingagents.report_measurements import report_context
from tradingagents.reporting import _report_parts


def persist(path: Path, rows: tuple[CohortRow, ...]) -> TradingMemoryLog:
    documents = []
    for index, item in enumerate(rows):
        extensions = {}
        for name, value in (
            ("futures_forecast", item.forecast),
            ("futures_entry_assessment", item.entry),
            ("futures_entry_worth", item.entry_worth),
            ("futures_outcome", item.outcome),
        ):
            if value is not None:
                extensions[name] = value.model_dump(mode="json")
        stamp = item.forecast.decision.as_of if item.forecast is not None else STAMP
        documents.append(
            codec.encode(
                codec.pending_document(
                    stamp.date().isoformat(), item.symbol, "Buy", str(index), extensions=extensions
                )
            )
        )
    path.write_bytes(b"".join(documents))
    return TradingMemoryLog({"memory_log_path": str(path)})


def eth_row() -> CohortRow:
    btc = row()
    payload = btc.forecast.model_dump()
    payload["decision"].update(asset="ETH", symbol="ETHUSDT")
    payload["decision"]["hypothetical"]["target_candidate"]["symbol"] = "ETHUSDT"
    item = FuturesForecast.model_validate(payload)
    score = score_forecast(item, series(), STAMP + timedelta(hours=168))
    return CohortRow("ETHUSDT", item, score.entry, classify_entry_worth(item, score.entry), score)


def set_cutoff(current: dict, cutoff: datetime) -> None:
    snapshot = WatchSnapshot.model_validate_json(current["crypto_futures_watch_evidence"])
    snapshot = WatchSnapshot.model_validate(
        snapshot.model_dump()
        | {"cutoff": cutoff, "as_of": cutoff, "observable_at": cutoff + timedelta(seconds=4)}
    )
    current["crypto_futures_watch_evidence"] = snapshot.model_dump_json()
    current["crypto_futures_watch_data"] = evaluate_watch(snapshot).model_dump_json()


@pytest.mark.parametrize("count,minimum", [(4, 5), (5, 5), (4, 4)])
def test_report_and_audit_thresholds_keep_counts_and_null_small_samples(
    tmp_path: Path, count: int, minimum: int
) -> None:
    rows = tuple(row(STAMP + timedelta(hours=168 * i)) for i in range(count))
    stopped = score_forecast(
        rows[0].forecast,
        WatchSeries(
            interval="1h",
            candles=(bar(STAMP, ("100", "120", "90", "120")), *series().candles[1:]),
        ),
        STAMP + timedelta(hours=168),
    )
    rows = (replace(rows[0], outcome=stopped), *rows[1:])
    journal = persist(tmp_path / "journal.md", (*rows, eth_row()))
    current = state()
    current["trade_date"] = "2026-03-01"
    set_cutoff(current, datetime(2026, 3, 1, tzinfo=UTC))
    before = (tmp_path / "journal.md").read_bytes()
    summary = _report_parts(current)[0]
    graph = SimpleNamespace(
        memory_log=journal,
        config={"forecast_cohort_min_sample": minimum},
        run_settings=lambda: {},
    )

    RunReports.save_reports(graph, current, "BTCUSDT", tmp_path / "report", html=False)
    report = json.loads((tmp_path / "report/evidence/report_measurements.json").read_text())
    audit = audit_journal(tmp_path / "journal.md", AuditQuery(min_sample=minimum))
    document = json.loads(audit.render_json())

    comparisons = {c["symbol"]: c for c in document["forecast_worth_comparisons"]}
    assert report["forecast_worth_comparisons"] == [comparisons["BTCUSDT"]]
    assert comparisons["ETHUSDT"]["all_ready"]["sample"] == 1
    for name in ("all_ready", "worthwhile"):
        metrics = comparisons["BTCUSDT"][name]
        assert metrics["sample"] == count
        assert metrics["min_sample"] == minimum
        assert metrics["status"] == ("sufficient" if count >= minimum else "insufficient")
        assert metrics["stopped_count"] == 1
        assert metrics["stopped_fraction"] == (
            str(Decimal(1) / count) if count >= minimum else None
        )
        assert metrics["horizon_mean_net_return"] == ("0.108" if count >= minimum else None)
        assert metrics["strategy_mean_net_return"] == (
            str((Decimal("0.108") * (count - 1) - Decimal("0.1085")) / count)
            if count >= minimum
            else None
        )
        assert metrics["horizon_net_win_fraction"] == ("1" if count >= minimum else None)
        assert metrics["strategy_net_win_fraction"] == (
            str(Decimal(count - 1) / count) if count >= minimum else None
        )
    assert document["version"] == 1 and document["schema"] == "tradingagents.journal-audit"
    assert document["inventory"]["recognized"] == count + 1
    assert document["cohorts"] == [] and document["relative_comparison"] is not None
    assert (tmp_path / "journal.md").read_bytes() == before
    assert _report_parts(current)[0] == summary
    assert report["authority"] == "measurement-only"
    assert not {"action", "quantity", "order", "leverage"}.intersection(
        key for c in comparisons.values() for key in c
    )
    markdown = (tmp_path / "report/9_measurements/measurements.md").read_text()
    assert f"sample={count}; min_sample={minimum}" in markdown
    assert f"sample={count}; min_sample={minimum}" in audit.render()


def test_persisted_coverage_excludes_legacy_and_selects_worthwhile_from_parent(
    tmp_path: Path,
) -> None:
    first = row(target=Decimal(110))
    overlap = row(STAMP + timedelta(hours=1))
    next_row = row(STAMP + timedelta(hours=168))
    waiting = forecast("wait")
    wait_score = score_forecast(waiting, series(), STAMP + timedelta(hours=168))
    invalid_forecast = row(STAMP + timedelta(hours=672)).forecast
    invalid = score_forecast(
        invalid_forecast,
        WatchSeries(
            interval="1h",
            candles=(bar(STAMP + timedelta(hours=672), ("90", "100", "80", "95")),),
        ),
        STAMP + timedelta(hours=673),
    )
    rows = (
        first,
        overlap,
        next_row,
        replace(row(STAMP + timedelta(hours=336)), entry_worth=None),
        replace(row(STAMP + timedelta(hours=504)), outcome=None),
        CohortRow("BTCUSDT"),
        CohortRow("BTCUSDT", waiting, wait_score.entry, outcome=wait_score),
        CohortRow("BTCUSDT", row(STAMP + timedelta(hours=840)).forecast),
        CohortRow("BTCUSDT", invalid_forecast, invalid.entry, outcome=invalid),
    )
    journal = persist(tmp_path / "journal.md", rows)
    current = state()
    current["trade_date"] = "2026-03-01"
    set_cutoff(current, datetime(2026, 3, 1, tzinfo=UTC))
    before = (tmp_path / "journal.md").read_bytes()

    context = report_context(journal, current)

    comparison = context.forecast_worth_comparisons[0]
    assert comparison.coverage.total_count == 9
    assert comparison.coverage.wait_count == comparison.coverage.missing_forecast_count == 1
    assert comparison.coverage.missing_entry_count == comparison.coverage.invalid_entry_count == 1
    assert comparison.coverage.unfrozen_count == comparison.coverage.pending_count == 1
    assert comparison.coverage.eligible_count == 3
    assert comparison.coverage.excluded_overlap_count == 1
    assert comparison.selected == (first.outcome, next_row.outcome)
    assert comparison.all_ready.sample == 2
    assert comparison.worthwhile.sample == 1
    assert comparison.all_ready.min_sample == 5
    assert comparison.all_ready.horizon_mean_net_return is None
    assert (tmp_path / "journal.md").read_bytes() == before


@pytest.mark.parametrize("evidence", ["exact", "future", "missing", "empty", "no_cutoff"])
def test_report_cohort_outcome_cutoff_keeps_audit_latest_known_read_only(
    tmp_path: Path, evidence: str
) -> None:
    current = state()
    snapshot = WatchSnapshot.model_validate_json(current["crypto_futures_watch_evidence"])
    assert snapshot.cutoff is not None
    item = row()
    assert item.outcome is not None
    outcome = ForecastScore.model_validate(
        item.outcome.model_dump()
        | {
            "evaluated_as_of": snapshot.cutoff
            + (timedelta(microseconds=1) if evidence == "future" else timedelta(0))
        }
    )
    item = replace(item, outcome=outcome)
    path = tmp_path / "journal.md"
    journal = persist(path, (item,))
    if evidence == "missing":
        current.pop("crypto_futures_watch_evidence")
    elif evidence == "empty":
        current["crypto_futures_watch_evidence"] = ""
    elif evidence == "no_cutoff":
        snapshot = WatchSnapshot(
            asset="BTC",
            symbol="BTCUSDT",
            cutoff=None,
            observable_at=None,
            server_time=None,
            as_of=None,
            series=tuple(WatchSeries(interval=s.interval) for s in snapshot.series),
            clock_failure=SourceFailure(kind="unavailable", detail="clock unavailable"),
        )
        current["crypto_futures_watch_evidence"] = snapshot.model_dump_json()
    current.pop("crypto_futures_watch_data")
    before = path.read_bytes()

    context = report_context(journal, current, forecast_cohort_min_sample=1)
    audit = audit_journal(path, AuditQuery(assets=("BTCUSDT",), min_sample=1))

    assert context is not None
    comparison = context.forecast_worth_comparisons[0]
    visible = evidence == "exact"
    assert comparison.coverage.total_count == 1
    assert comparison.coverage.pending_count == (0 if visible else 1)
    assert comparison.coverage.eligible_count == (1 if visible else 0)
    assert comparison.selected == ((outcome,) if visible else ())
    assert comparison.all_ready.sample == comparison.worthwhile.sample == int(visible)
    assert context.scores == ((outcome,) if visible else ())
    assert audit.forecast_worth_comparisons[0].selected == (outcome,)
    assert audit.forecast_worth_comparisons[0].worthwhile.sample == 1
    assert path.read_bytes() == before
