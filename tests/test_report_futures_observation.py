from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

import pytest

from tests.double_turn_fixtures import FLAT, TOP, inputs, reflect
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
