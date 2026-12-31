import json
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

import pytest

from tests.test_futures_outlook import payload, snapshot
from tests.test_report_futures_mark import _state
from tests.test_report_runs import metadata
from tests.test_report_watch_history import (
    HOUR,
    MIDNIGHT,
    _breakout_series,
    _snapshot,
    _timeline_series,
)
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook
from tradingagents.dataflows.symbols import safe_ticker_component
from tradingagents.forecast_journal import run_facts
from tradingagents.memory import TradingMemoryLog
from tradingagents.report_composition import structured_parts
from tradingagents.report_delta import WatchDetails
from tradingagents.report_measurements import report_context
from tradingagents.report_prior_call import render_prior_call_review, review_prior_call
from tradingagents.report_prior_levels import observe_prior_levels
from tradingagents.report_runs import ReportRunMetadata, latest_saved_run, write_run_metadata
from tradingagents.report_watch_history import observe_watch_history


@pytest.mark.parametrize("matches", [True, False])
def test_saved_review_point_requires_matching_typed_outlook(tmp_path: Path, matches: bool) -> None:
    watch = snapshot()
    decision = evaluate_watch(watch)
    saved = metadata(MIDNIGHT - HOUR)
    facts = saved.snapshot.model_copy(
        update={
            "watch_action": decision.action,
            "watch_details": WatchDetails.from_decision(decision),
            "outlook_leaning": "short_leaning" if matches else "long_leaning",
        }
    )
    directory = tmp_path / "BTCUSDT_saved"
    directory.mkdir()
    write_run_metadata(directory, saved.model_copy(update={"snapshot": facts}))
    evidence = directory / "evidence"
    (evidence / "report_snapshot.json").write_text(facts.model_dump_json(), encoding="utf-8")
    (evidence / "crypto_futures_watch.json").write_text(watch.model_dump_json(), encoding="utf-8")
    (evidence / "crypto_futures_watch_decision.json").write_text(
        decision.model_dump_json(), encoding="utf-8"
    )
    (evidence / "crypto_futures_outlook.json").write_text(
        json.dumps(payload(watch)), encoding="utf-8"
    )

    selection = latest_saved_run(tmp_path, tmp_path / "BTCUSDT_current", metadata(MIDNIGHT), None)

    assert selection is not None and selection.watch == watch
    assert selection.review_point == ("next_1h_close" if matches else None)
    assert (selection.outlook.rationale if selection.outlook else None) == (
        "Closed candles support reference scenario." if matches else None
    )


@pytest.mark.parametrize(
    ("current_leaning", "close", "status"),
    [("long_leaning", "100", "lost"), (None, "102", "held")],
)
@pytest.mark.parametrize("blocked_kind", ["price", "cross-run clock", "malformed link", "order"])
def test_prior_call_keeps_evidence_separate_from_stated_rationale(
    tmp_path: Path,
    current_leaning: Literal["long_leaning"] | None,
    close: str,
    status: str,
    blocked_kind: str,
) -> None:
    latest_close = Decimal(close)
    daily, four, _ = _timeline_series()
    _, _, hourly = _breakout_series(Decimal(101), "long", latest_close)
    series = (daily, four, hourly)
    prior = _snapshot("BTC", MIDNIGHT - HOUR + timedelta(minutes=5), series)
    current = _snapshot("BTC", MIDNIGHT + HOUR + timedelta(minutes=5), series)
    prior_state, state = _state(prior, None), _state(current, None)
    prior_state["trade_date"], state["trade_date"] = "2026-12-28", "2026-12-29"
    previous_raw = payload(prior)
    prior_clock = f"{(prior.series[2].candles[-1].close_time + timedelta(milliseconds=1)):%H:%M}"
    current_clock = (
        f"{(current.series[2].candles[-1].close_time + timedelta(milliseconds=1)):%H:%M}"
    )
    assert prior_clock != current_clock
    prior_lead = f"The prior setup favored downside. The 1h candle closed at {prior_clock} UTC."
    blocked = {
        "price": "Only if price exceeds 999999 USDT.",
        "cross-run clock": f"The 1h bar closed at {current_clock} UTC.",
        "malformed link": "See https :/example.invalid.",
        "order": "Vào Long ngay.",
    }[blocked_kind]
    tail = "Then favor the upside."
    previous_raw["rationale"] = f"{prior_lead} {blocked} {tail}"
    prior_state["crypto_futures_outlook_data"] = json.dumps(previous_raw)
    current_lead = f"Khung ngày nghiêng tăng & nến 1h đóng lúc {current_clock} UTC."
    current_blocked = f"Nến 1h đóng lúc {prior_clock} UTC."
    if current_leaning is not None:
        current_raw = payload(current, current_leaning)
        current_raw["rationale"] = f"{current_lead} {current_blocked} {tail}"
        state["crypto_futures_outlook_data"] = json.dumps(current_raw)
    prior_facts, _ = run_facts(prior_state)
    completed = MIDNIGHT - HOUR + timedelta(minutes=10)
    saved = ReportRunMetadata(
        schema_version=1,
        ticker=prior_facts.ticker,
        trade_date=prior_facts.trade_date,
        snapshot=prior_facts,
        created_at=completed,
        completed_at=completed,
    )
    directory = tmp_path / f"{safe_ticker_component(saved.ticker)}_saved"
    directory.mkdir()
    write_run_metadata(directory, saved)
    evidence = directory / "evidence"
    (evidence / "report_snapshot.json").write_text(prior_facts.model_dump_json(), encoding="utf-8")
    for filename, key in (
        ("crypto_futures_watch.json", "crypto_futures_watch_evidence"),
        ("crypto_futures_watch_decision.json", "crypto_futures_watch_data"),
        ("crypto_futures_outlook.json", "crypto_futures_outlook_data"),
    ):
        (evidence / filename).write_text(prior_state[key], encoding="utf-8")
    current_facts, _ = run_facts(state)
    current_run = ReportRunMetadata(
        schema_version=1,
        ticker=current_facts.ticker,
        trade_date=current_facts.trade_date,
        snapshot=current_facts,
        created_at=MIDNIGHT + 2 * HOUR,
    )
    selection = latest_saved_run(tmp_path, tmp_path / "BTCUSDT_current", current_run, current)
    assert selection is not None
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})

    context = report_context(
        journal,
        state,
        saved_run=selection.metadata,
        prior_watch=selection.watch,
        saved_outlook=selection.outlook,
    )

    assert context is not None and context.prior_call_review is not None
    review = context.prior_call_review
    assert (review.previous, review.current) == ("short_leaning", current_leaning)
    assert review.breakout is not None and review.breakout.status == status
    assert (review.breakout.condition.threshold, review.breakout.latest_close) == (
        101,
        latest_close,
    )
    assert review.prices is not None and review.prices.latest_close == latest_close
    assert review.watch_changes is not None
    assert [frame.interval for frame in review.watch_changes] == ["1d", "4h"]
    summary = render_prior_call_review(review, "en")
    escaped_current = current_lead.replace("&", "&amp;")
    assert prior_lead in summary and blocked not in summary and tail not in summary
    assert (escaped_current in summary) == (current_leaning is not None)
    for language in ("en", "vi"):
        rendered = str(structured_parts(state, language, context=context))
        assert prior_lead in rendered and blocked not in rendered and tail not in rendered
        assert "999999 USDT" not in rendered
        assert current_blocked not in rendered
        assert rendered.count(escaped_current) == (1 if current_leaning is not None else 0)
        if current_leaning is not None:
            assert "AI Market Advisor" not in rendered and "Cố vấn thị trường AI" not in rendered
            enriched = current_raw | {
                "horizons": {"near_1_4h": "Range holds.", "session_4_24h": None, "swing_1_7d": None}
            }
            advisor_state = state | {"crypto_futures_outlook_data": json.dumps(enriched)}
            advisor = str(structured_parts(advisor_state, language, context=context))
            heading = "Futures view" if language == "en" else "Nhận định Futures"
            assert f"{heading}: {escaped_current}" in advisor
            assert advisor.count(escaped_current) == 1
    evidence_line = next(line for line in summary.splitlines() if "101 USDT" in line)
    assert status in evidence_line and "causation not established" in evidence_line
    assert ("comparison: changed" in summary) == (current_leaning is not None)


@pytest.mark.parametrize("legacy", [False, True])
def test_review_excludes_partial_hour_and_never_inherits_current_leaning(legacy: bool) -> None:
    series = _timeline_series()
    prior = _snapshot("BTC", MIDNIGHT - 8 * HOUR + timedelta(minutes=17), series)
    current = _snapshot("BTC", MIDNIGHT + HOUR + timedelta(minutes=50), series)
    run = metadata(MIDNIGHT - 7 * HOUR)
    snapshot = run.snapshot.model_copy(
        update={"outlook_leaning": "short_leaning", "watch_action": "wait"}
    )
    saved = run.model_copy(
        update={
            "snapshot": snapshot,
            "completed_at": None if legacy else MIDNIGHT - 2 * HOUR + timedelta(minutes=1),
        }
    )
    history = observe_watch_history(prior, current)
    levels = observe_prior_levels(prior, current)
    prior_boundary = prior.series[2].candles[-1].close_time + timedelta(milliseconds=1)
    unverified_clock = f"The 1h bar closed at {prior_boundary:%H:%M} UTC."
    previous_outlook = FuturesReferenceOutlook.model_validate(
        payload(prior) | {"rationale": f"Range held. {unverified_clock} Confirmation followed."}
    )
    review = review_prior_call(
        saved,
        run.snapshot,
        current,
        history=history,
        levels=levels,
        previous_outlook=previous_outlook,
    )
    assert review is not None
    assert review.current is None
    if legacy:
        assert review.prices is None
    else:
        assert review.prices is not None
        assert review.prices.start == MIDNIGHT - HOUR
        assert review.prices.latest_close == current.series[2].candles[-1].close
    standalone = render_prior_call_review(review, "en")
    assert "not a forecast verdict" in standalone
    assert "Range held." in standalone and unverified_clock not in standalone
    assert "Confirmation followed." not in standalone
    assert "nghiêng giảm" in render_prior_call_review(review, "vi")
    for missing in (None, run):
        assert (
            review_prior_call(missing, run.snapshot, current, history=history, levels=levels)
            is None
        )
    assert (
        review_prior_call(
            saved,
            run.snapshot,
            current,
            history=observe_watch_history(None, current),
            levels=levels,
        )
        is None
    )
