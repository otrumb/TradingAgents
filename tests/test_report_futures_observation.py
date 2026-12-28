from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

import pytest

from tests.double_turn_fixtures import FLAT, TOP, Row, inputs, reflect
from tests.test_report_futures_mark import _context, _snapshot, _state
from tradingagents.dataflows.crypto_pattern_models import (
    CryptoPatternEvidence,
    PatternCatalogEvidence,
)
from tradingagents.dataflows.crypto_pattern_runtime import evaluate_stream, watch_stream
from tradingagents.dataflows.crypto_watch_models import WATCH_SAFETY_LAG, WatchSnapshot
from tradingagents.forecast_journal import run_facts
from tradingagents.memory import TradingMemoryLog
from tradingagents.report_composition import structured_parts
from tradingagents.report_decision import decision_summary
from tradingagents.report_futures_observation import nearest_neckline
from tradingagents.report_language import ReportLanguage
from tradingagents.report_measurements import report_context
from tradingagents.report_runs import ReportRunMetadata


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("pattern", ["confirmed", "missing", "wrong_endpoint", "later"])
def test_compact_observation_uses_confirmed_same_run_pattern_or_frozen_level(
    tmp_path: Path,
    language: ReportLanguage,
    pattern: Literal["confirmed", "missing", "wrong_endpoint", "later"],
) -> None:
    source = _snapshot("BTC")
    breakout = ("111", "112", "109", "111")
    candles = inputs((*reflect((FLAT,) * 147 + TOP), breakout, breakout), "1h").candles

    def snapshot_at(bar_count: int) -> WatchSnapshot:
        window = candles[:bar_count]
        server = window[-1].close_time + timedelta(minutes=21)
        return WatchSnapshot(
            asset="BTC",
            symbol="BTCUSDT",
            as_of=None,
            server_time=server,
            cutoff=server - WATCH_SAFETY_LAG,
            observable_at=server,
            series=tuple(
                series.model_copy(update={"candles": window if series.interval == "1h" else ()})
                for series in source.series
            ),
        )

    current = snapshot_at(len(candles))
    prior = snapshot_at(147)
    assert current.observable_at is not None and prior.observable_at is not None
    context = _context(current)
    row = context.snapshots[0]
    mark = row.metrics[0].model_copy(update={"value": Decimal("109.50")})
    context = context.model_copy(
        update={"snapshots": (row.model_copy(update={"metrics": (mark,)}),)}
    )
    state = _state(current, context)
    state["trade_date"] = current.observable_at.date().isoformat()
    if pattern != "missing":
        stream = evaluate_stream(watch_stream("BTC", current.series[2], current.observable_at))
        if pattern == "wrong_endpoint":
            stream = stream.model_copy(
                update={
                    "provenance": stream.provenance.model_copy(
                        update={"endpoint": "/api/v3/klines"}
                    )
                }
            )
        if pattern == "later":
            later = current.observable_at + timedelta(seconds=1)
            stream = evaluate_stream(watch_stream("BTC", current.series[2], later))
        evidence = CryptoPatternEvidence(
            asset="BTC",
            run_date=current.observable_at.date(),
            catalog=PatternCatalogEvidence(),
            streams=(stream,),
        )
        state["crypto_pattern_evidence"] = evidence.model_dump_json()
        state["crypto_pattern_report"] = evidence.summary().model_dump_json()
    prior_state = _state(prior, None)
    prior_state["trade_date"] = prior.observable_at.date().isoformat()
    saved = ReportRunMetadata(
        schema_version=1,
        ticker="BTC-USD",
        trade_date=prior.observable_at.date(),
        created_at=prior.observable_at,
        snapshot=run_facts(prior_state)[0],
    )
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    report = report_context(journal, state, saved_run=saved, prior_watch=prior)

    summary = structured_parts(state, language, context=report)[0][2][0][2]

    observation = next(line for line in summary.splitlines() if "109.50 (premiumIndex;" in line)
    if pattern == "confirmed":
        assert "1h" in observation and " 110;" in observation
        assert "(+1 USDT)" in observation and "(−0.50 USDT)" in observation
    else:
        assert " 106;" in observation
        assert "(+5 USDT)" in observation and "(+3.50 USDT)" in observation
    assert "Long > 112; Short < 100." in summary


@pytest.mark.parametrize("language", ["en", "vi"])
def test_neutral_daily_bias_still_reports_both_typed_4h_counts(language: ReportLanguage) -> None:
    source = _snapshot("ETH")
    daily, four, hour = source.series
    last = four.candles[-1].model_copy(update={"close": Decimal(201)})
    four = four.model_copy(update={"candles": (*four.candles[:-1], last)})
    state = _state(source.model_copy(update={"series": (daily, four, hour)}), None)

    report = decision_summary(state, language)

    long = next(line for line in report.splitlines() if line.startswith("- 4h Long:"))
    short = next(line for line in report.splitlines() if line.startswith("- 4h Short:"))
    assert "neutral_bias" in report
    assert "2/3" in long and "1/3" in short
    assert ("đỉnh nến trước" if language == "vi" else "previous candle high") in long
    assert ("đáy nến trước" if language == "vi" else "previous candle low") in short
    assert "201" in long and "> 201" in long and "EMA20" not in long


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("coverage", ["waiting", "confirming_4h", "bounded", "gap", "zero"])
def test_neckline_reactions_use_contiguous_hours_after_4h_close(
    language: ReportLanguage,
    coverage: Literal["waiting", "confirming_4h", "bounded", "gap", "zero"],
) -> None:
    source = _snapshot("BTC")
    four_bars = inputs((*reflect((FLAT,) * 147 + TOP), ("110", "115", "105", "111")), "4h").candles
    rejection: Row = ("109", "112", "107", "109")
    touch: Row = ("109", "110", "107", "109")
    quiet: Row = ("109", "109", "107", "109")
    through_confirmation = (quiet,) * (4 * len(four_bars) - 2) + (
        rejection,
        ("111", "115", "111", "111"),
    )
    after = (
        (rejection, touch)
        if coverage == "confirming_4h"
        else (rejection, quiet, quiet, rejection, touch)
    )
    if coverage == "waiting":
        after = ()
    if coverage == "zero":
        after = (quiet, quiet)
    if coverage == "gap":
        after = (quiet,) * 101 + after
    hour_bars = inputs(through_confirmation + after, "1h").candles
    if coverage == "gap":
        end = len(through_confirmation)
        hour_bars = (*hour_bars[:end], *hour_bars[end + 1 :])
    server = hour_bars[-1].close_time + timedelta(minutes=21)
    four = source.series[1].model_copy(update={"candles": four_bars})
    current = WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        as_of=None,
        server_time=server,
        cutoff=server - WATCH_SAFETY_LAG,
        observable_at=server,
        series=(
            source.series[0].model_copy(update={"candles": ()}),
            four,
            source.series[2].model_copy(update={"candles": hour_bars}),
        ),
    )
    state = _state(current, None)
    state["trade_date"] = server.date().isoformat()
    evidence = CryptoPatternEvidence(
        asset="BTC",
        run_date=server.date(),
        catalog=PatternCatalogEvidence(),
        streams=(evaluate_stream(watch_stream("BTC", four, server)),),
    )
    state["crypto_pattern_evidence"] = evidence.model_dump_json()
    state["crypto_pattern_report"] = evidence.summary().model_dump_json()

    report = structured_parts(state, language)[0][2][0][2]

    assert (
        "4h double-bottom neckline 110" in report or "đường cổ hai đáy 4h đã xác nhận 110" in report
    )
    heading = "Phản ứng gần đây" if language == "vi" else "Recent reactions"
    (line,) = [line for line in report.splitlines() if heading in line]
    zero = "ghi nhận 0 sự kiện" if language == "vi" else "0 events observed"
    assert (zero in line) == (coverage == "zero")
    if coverage == "gap":
        assert ("không có dữ liệu" if language == "vi" else "data unavailable") in line
        return
    if coverage == "waiting":
        assert (
            "đang chờ nến 1h" if language == "vi" else "waiting for the first finalized 1h"
        ) in line
        return
    assert ("0 lần" if language == "vi" else "; 0 ") not in line
    if coverage == "zero":
        assert ("sự kiện mới nhất" if language == "vi" else "latest event") not in line
        return
    assert ("1 lần bị từ chối" if language == "vi" else "1 rejection") in line
    assert ("1 lần chạm đúng mốc" if language == "vi" else "1 exact touch") in line
    assert ("đóng dưới mốc" if language == "vi" else "closed below level") in line
    latest = "T05:00+07:00" if coverage == "confirming_4h" else "T08:00+07:00"
    assert f"{latest} ICT," in line
    hours = 2 if coverage == "confirming_4h" else 4
    assert (f"{hours} nến 1h" if language == "vi" else f"last {hours} finalized 1h") in line


@pytest.mark.parametrize(
    ("case", "close", "native_level", "report_level"),
    [
        ("valid", "99", 90, 90),
        ("valid", "101", 110, 110),
        ("valid", "100", 90, 90),
        ("gap", "99", 110, 110),
        ("recross", "99", 90, 110),
        ("wrong_peak", "99", 90, 110),
    ],
)
def test_native_and_report_rank_both_kinds_but_report_authenticates_top(
    case: str, close: str, native_level: int, report_level: int
) -> None:
    source = _snapshot("BTC")
    down: Row = ("90", "91", "88", "89")
    four_bars = inputs((FLAT,) * 147 + TOP + (down, ("91", "92", "90", "91"), down), "4h").candles
    up = reflect((down,))[0]
    hour_bars = inputs(
        (*reflect((FLAT,) * (4 * len(four_bars) - len(TOP) - 2) + TOP), up, (close,) * 4),
        "1h",
    ).candles
    server = hour_bars[-1].close_time + timedelta(minutes=21)
    four = source.series[1].model_copy(update={"candles": four_bars})
    hour = source.series[2].model_copy(update={"candles": hour_bars})
    top_stream = evaluate_stream(watch_stream("BTC", four, server))
    if case == "gap":
        four = four.model_copy(update={"candles": (*four_bars[:2], *four_bars[3:])})
    if case in {"recross", "wrong_peak"}:
        events = []
        for event in top_stream.events:
            if event.event_type == "chart" and event.pattern_id == "chart.double_top":
                if case == "recross" and event.status == "confirmed":
                    recross = four_bars[-1].close_time
                    event = event.model_copy(
                        update={"signal_at": recross, "confirmation_at": recross}
                    )
                if case == "wrong_peak":
                    event = event.model_copy(update={"first_price": Decimal(99)})
            events.append(event)
        top_stream = top_stream.model_copy(update={"events": tuple(events)})
    snapshot = WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        as_of=None,
        server_time=server,
        cutoff=server - WATCH_SAFETY_LAG,
        observable_at=server,
        series=(source.series[0].model_copy(update={"candles": ()}), four, hour),
    )
    evidence = CryptoPatternEvidence(
        asset="BTC",
        run_date=server.date(),
        catalog=PatternCatalogEvidence(),
        streams=(top_stream, evaluate_stream(watch_stream("BTC", hour, server))),
    )
    state = _state(snapshot, None)
    state["trade_date"] = server.date().isoformat()
    state["crypto_pattern_evidence"] = evidence.model_dump_json()
    state["crypto_pattern_report"] = evidence.summary().model_dump_json()

    reference = nearest_neckline(snapshot, "en")
    report = structured_parts(state, "en")[0][2][0][2]

    assert reference is not None and reference.level == native_level
    if native_level == 90:
        assert reference.reaction_start == four_bars[-3].close_time + timedelta(milliseconds=1)
    kind = "4h double-top" if report_level == 90 else "1h double-bottom"
    assert f"{kind} neckline {report_level}; Finalized 1h close {close}" in report
