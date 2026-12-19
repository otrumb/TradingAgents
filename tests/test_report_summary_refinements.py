import json
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from tests.test_futures_outlook import snapshot
from tradingagents.dataflows.crypto_forecast_models import FuturesForecast
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchCondition
from tradingagents.forecast_journal import run_facts
from tradingagents.memory import TradingMemoryLog
from tradingagents.report_delta import ReportSnapshot, WatchDetails, compare_report
from tradingagents.report_language import ReportLanguage
from tradingagents.report_measurements import report_context
from tradingagents.report_runs import ReportRunMetadata
from tradingagents.report_summary_context import baseline_summary, missing_setup_explanation
from tradingagents.reporting import write_report_tree


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("baseline", ["typed", "frozen", "unknown", "saved_unknown"])
def test_wait_reason_transition_uses_selected_known_baseline(
    tmp_path: Path, language: ReportLanguage, baseline: str
) -> None:
    source = snapshot()
    watch = evaluate_watch(source)
    assert watch.reasons == ("missing_trigger",)
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTCUSDT",
        "trade_date": "2024-05-02",
        "final_rating": "Hold",
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": watch.model_dump_json(),
    }
    prior_watch = watch.model_copy(update={"reasons": ("missing_setup",)})
    previous = ReportSnapshot(
        ticker="BTCUSDT",
        trade_date=date(2024, 5, 1),
        rating="Hold",
        watch_action="wait",
        watch_details=WatchDetails.from_decision(prior_watch),
    ).model_dump(mode="json")
    if baseline == "typed":
        previous["watch_reasons"] = ["missing_setup"]
    extensions = {"report_snapshot": previous}
    if baseline in {"frozen", "saved_unknown"}:
        extensions["futures_forecast"] = FuturesForecast(decision=prior_watch).model_dump(
            mode="json"
        )
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    journal.store_decision(
        "BTCUSDT", "2024-05-01", "Rating: Hold; missing_setup", extensions=extensions
    )
    journal_before = (tmp_path / "journal.md").read_bytes()
    prior = (
        ReportRunMetadata(
            schema_version=1,
            ticker="BTCUSDT",
            trade_date=date(2024, 5, 1),
            created_at=datetime(2024, 5, 1, tzinfo=UTC),
            snapshot=ReportSnapshot.model_validate_json(json.dumps(previous)),
        )
        if baseline == "saved_unknown"
        else None
    )

    context = report_context(journal, state, prior_run=prior)
    write_report_tree(
        state,
        "BTCUSDT",
        tmp_path / "report",
        html=False,
        settings={"output_language": "Vietnamese" if language == "vi" else "English"},
        report_context=context,
    )

    summary = (tmp_path / "report/0_summary/decision.md").read_text(encoding="utf-8")
    assert ("missing_setup -> missing_trigger" in summary) == (baseline in {"typed", "frozen"})
    assert (
        "WAIT reason: previous=unavailable; current=missing_trigger" in summary
        or "Lý do WAIT: trước đó=unavailable; hiện tại=missing_trigger" in summary
    ) == (baseline in {"unknown", "saved_unknown"})
    assert "1d:" not in baseline_summary(context, language)
    assert "4h:" not in baseline_summary(context, language)
    assert context.snapshot.watch_reasons == ("missing_trigger",)
    assert (tmp_path / "journal.md").read_bytes() == journal_before


def test_reason_only_delta_survives_snapshot_round_trip_for_btc_dec18() -> None:
    previous = ReportSnapshot.model_validate_json(
        json.dumps(
            {
                "ticker": "BTCUSDT",
                "trade_date": "2026-12-17",
                "rating": "Hold",
                "watch_action": "wait",
                "watch_reasons": ["missing_setup"],
            }
        )
    )
    current = previous.model_copy(
        update={
            "trade_date": date(2026, 12, 18),
            "watch_reasons": ("missing_trigger",),
        }
    )

    delta = compare_report(ReportSnapshot.model_validate_json(current.model_dump_json()), previous)

    assert not delta.rating.changed and not delta.watch_action.changed
    assert delta.watch_reasons.previous == ("missing_setup",)
    assert delta.watch_reasons.current == ("missing_trigger",)
    assert delta.watch_reasons.changed


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("direction", ["short", "long"])
@pytest.mark.parametrize(
    ("gap", "display"),
    [
        ("19.80", "19.80"),
        ("19.80123456789", "19.80"),
        ("0.004", "<0.01"),
        ("0.005", "0.01"),
        ("0", "0.00"),
    ],
)
def test_failed_close_ema_gap_preserves_exact_evidence_and_direction(
    language: ReportLanguage, direction: str, gap: str, display: str
) -> None:
    watch = evaluate_watch(snapshot())
    threshold = Decimal("1417.20")
    observed = threshold + Decimal(gap) * (1 if direction == "short" else -1)
    condition = WatchCondition(
        interval="4h",
        name=f"{direction}:close_{'below' if direction == 'short' else 'above'}_ema20",
        observed=observed,
        threshold=threshold,
        comparison="<" if direction == "short" else ">",
        met=False,
        as_of=datetime(2026, 12, 18, tzinfo=UTC),
    )
    watch = watch.model_copy(
        update={
            "asset": "ETH",
            "symbol": "ETHUSDT",
            "bias": direction,
            "reasons": ("missing_setup",),
            "conditions": (condition,),
        }
    )
    before = watch.model_dump_json()

    text = "\n".join(missing_setup_explanation(watch, language))

    relation = (
        ("bằng" if language == "vi" else "equal to")
        if gap == "0"
        else {
            ("vi", "short"): "trên",
            ("vi", "long"): "dưới",
            ("en", "short"): "above",
            ("en", "long"): "below",
        }[language, direction]
    )
    assert f"{observed:.2f} {relation} EMA20 1417.20" in text
    assert f"{display} USDT" in text
    assert f"close {condition.comparison} EMA20" in text
    assert ("quan sát=" if language == "vi" else "observed=") not in text
    if observed != observed.quantize(Decimal("0.01")):
        assert str(observed) not in text
        assert ("giá làm tròn" if language == "vi" else "prices rounded") in text
    assert watch.model_dump_json() == before


def test_run_facts_captures_authenticated_watch_reasons() -> None:
    source = snapshot()
    watch = evaluate_watch(source)
    state = {
        "company_of_interest": "BTCUSDT",
        "trade_date": "2026-12-18",
        "final_rating": "Hold",
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": watch.model_dump_json(),
    }

    result, _ = run_facts(state)

    assert result.watch_reasons == ("missing_trigger",)


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("direction", [-1, 1])
def test_rendered_ema_summary_omits_exact_decimals_but_preserves_evidence_json(
    tmp_path: Path, language: ReportLanguage, direction: int
) -> None:
    source = snapshot(direction=direction, wait=False)
    four = source.series[1]
    candles = [
        candle.model_copy(
            update={
                "open": Decimal(200),
                "close": Decimal(200),
                "high": Decimal(201),
                "low": Decimal(199),
            }
        )
        for candle in four.candles
    ]
    candles[-1] = candles[-1].model_copy(
        update={"close": Decimal(200) - direction * Decimal("0.123456789")}
    )
    candles[-2] = candles[-2].model_copy(
        update={
            "open": Decimal(200 - direction),
            "close": Decimal(200 - direction),
            "high": Decimal("199.5") if direction > 0 else Decimal(202),
            "low": Decimal(198) if direction > 0 else Decimal("200.5"),
        }
    )
    source = source.model_copy(
        update={
            "series": (
                source.series[0],
                four.model_copy(update={"candles": tuple(candles)}),
                source.series[2],
            )
        }
    )
    watch = evaluate_watch(source)
    bias = "short" if direction < 0 else "long"
    condition = next(
        c
        for c in watch.conditions
        if c.interval == "4h"
        and c.name == f"{bias}:close_{'below' if direction < 0 else 'above'}_ema20"
    )
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTCUSDT",
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": watch.model_dump_json(),
    }

    write_report_tree(
        state,
        "BTCUSDT",
        tmp_path,
        html=False,
        settings={"output_language": "Vietnamese" if language == "vi" else "English"},
    )

    heading = "- Thiết lập còn thiếu:" if language == "vi" else "- Missing setup:"
    summary = next(
        line
        for line in (tmp_path / "0_summary/decision.md").read_text(encoding="utf-8").splitlines()
        if line.startswith(heading)
    )
    assert str(condition.observed) not in summary
    assert str(condition.threshold) not in summary
    assert f"close {condition.comparison} EMA20" in summary
    for key, filename in (
        ("crypto_futures_watch_evidence", "crypto_futures_watch.json"),
        ("crypto_futures_watch_data", "crypto_futures_watch_decision.json"),
    ):
        assert (tmp_path / "evidence" / filename).read_text(encoding="utf-8") == json.dumps(
            json.loads(state[key]),
            sort_keys=True,
            indent=2,
        )
