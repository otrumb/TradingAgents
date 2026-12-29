from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tests.test_report_futures_mark import _context, _snapshot, _state
from tradingagents.dataflows.crypto_models import Asset
from tradingagents.dataflows.crypto_watch_models import WATCH_SAFETY_LAG, WatchCandle, WatchSnapshot
from tradingagents.forecast_journal import run_facts
from tradingagents.memory import TradingMemoryLog
from tradingagents.report_composition import structured_parts
from tradingagents.report_decision import decision_summary
from tradingagents.report_futures_scenarios import scenario_heading
from tradingagents.report_language import ReportLanguage
from tradingagents.report_measurements import report_context
from tradingagents.report_prior_levels import observe_prior_levels, render_prior_levels
from tradingagents.report_runs import ReportRunMetadata


@pytest.mark.parametrize(
    ("language", "closes", "mark_price", "gap", "latest_side", "count", "distance"),
    [
        ("en", ("46147.10", "45968.20"), "45935.37714393", False, "below", 1, "146.72285607"),
        ("vi", ("46147.10", "45968.20"), "45935.37714393", False, "dưới", 1, "146.72285607"),
        ("en", ("45968.20", "46082.10"), "46082.10", False, "equal to", 0, "0.00"),
        ("en", ("46480.00",) * 4, "46429.77667391", False, "below", 4, "126.62332609"),
        ("en", ("45968.20",), None, False, "below", 1, None),
        ("vi", ("45968.20",), None, False, "dưới", 1, None),
        ("en", ("46147.10", "45968.20"), "45935.37714393", True, None, None, None),
        ("en", (), None, False, None, None, None),
    ],
)
def test_frozen_level_summary_uses_current_close_streak_and_eligible_mark(
    tmp_path: Path,
    language: ReportLanguage,
    closes: tuple[str, ...],
    mark_price: str | None,
    gap: bool,
    latest_side: str | None,
    count: int | None,
    distance: str | None,
) -> None:
    source = _snapshot("BTC")
    hourly = source.series[2]
    old_support = "46556.40" if count == 4 else "46082.10"
    source_level = hourly.candles[-2].model_copy(update={"low": Decimal(old_support)})
    history = (*hourly.candles[:-2], source_level, hourly.candles[-1])
    prior = source.model_copy(
        update={"series": (*source.series[:2], hourly.model_copy(update={"candles": history}))}
    )
    last = history[-1]
    bars = tuple(
        WatchCandle(
            interval="1h",
            open_time=last.open_time + timedelta(hours=index + int(gap and index > 1)),
            close_time=last.close_time + timedelta(hours=index + int(gap and index > 1)),
            open=Decimal(close),
            high=Decimal("46500"),
            low=Decimal("45677.20"),
            close=Decimal(close),
            volume=Decimal(20),
        )
        for index, close in enumerate(closes, start=1)
    )
    server = (bars or history)[-1].close_time + timedelta(minutes=30)
    current = WatchSnapshot(
        asset=source.asset,
        symbol=source.symbol,
        as_of=None,
        server_time=server,
        cutoff=server - WATCH_SAFETY_LAG,
        observable_at=server,
        series=(*source.series[:2], hourly.model_copy(update={"candles": (*history, *bars)})),
    )
    crypto = None
    if mark_price is not None:
        crypto = _context(current)
        row = crypto.snapshots[0]
        metric = row.metrics[0].model_copy(update={"value": Decimal(mark_price)})
        crypto = crypto.model_copy(
            update={"snapshots": (row.model_copy(update={"metrics": (metric,)}),)}
        )
    state = _state(current, crypto)
    saved = ReportRunMetadata(
        schema_version=1,
        ticker="BTC-USD",
        trade_date=date(2024, 5, 1),
        created_at=datetime(2024, 5, 1, 1, 22, tzinfo=UTC),
        snapshot=run_facts(_state(prior, None))[0],
    )
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    context = report_context(journal, state, saved_run=saved, prior_watch=prior)
    assert context is not None
    baseline = decision_summary(state, language)

    summary = structured_parts(state, language, context=context)[0][2][0][2]
    reaction_heading = "Phản ứng gần đây" if language == "vi" else "Recent reactions"

    heading = scenario_heading(language) + "\n"
    before, rolling = baseline.split(heading, 1)
    prefix, reference = summary.split(heading, 1)
    assert prefix.endswith(before)
    assert reference.endswith(rolling)
    timeline = "Watch state timeline" if language == "en" else "Diễn biến trạng thái Watch"
    assert timeline in prefix.removesuffix(before)
    assert timeline not in reference
    if latest_side is None:
        assert reaction_heading not in summary
        old = prefix.removesuffix(before)
        assert "non_contiguous_1h_history" in old
        assert old_support not in old
        assert "45935.37714393" not in old
        assert "premiumIndex" not in old
        observation = reference.removesuffix(rolling)
        if closes:
            assert not observation
        else:
            assert "Futures observation (reference only)" in observation
            assert f"Finalized 1h close {last.close:f}." in observation
            assert "Previous frozen 1h reference: unavailable." in observation
            assert f"Short < {old_support}." in observation
            assert "premiumIndex" not in observation
        return
    old = reference[: -len(rolling)].split("\n\n", 1)[-1]
    nearest = old.splitlines()[0]
    assert old_support in nearest
    assert latest_side in nearest
    assert f": {count};" in nearest
    support = next(line for line in old.splitlines() if f"{old_support}:" in line)
    assert "touched" in support
    resistance = next(line for line in old.splitlines() if "47470.60:" in line)
    assert ("dưới" if language == "vi" else "below") in resistance
    assert f": {len(closes)}." in resistance
    assert closes[-1] in old and bars[-1].close_time.astimezone(UTC).isoformat() in old
    if closes[0] == "46147.10":
        reaction = next(line for line in summary.splitlines() if reaction_heading in line)
        assert ("1 lần bật lên" if language == "vi" else "1 bounce") in reaction
        assert ("1 lần bị từ chối" if language == "vi" else "1 rejection") in reaction
        assert "touched_returned" in support
        assert "46147.10" in old.split(support, 1)[1].split("47470.60:", 1)[0]
        assert ("trên hỗ trợ" if language == "vi" else "above support") + " 45677.20" in baseline
        assert ("trên" if language == "vi" else "above") in next(
            line for line in rolling.splitlines() if "Long reaction /" in line
        )
    possible_reclaim = (
        "lấy lại mốc hoặc bị từ chối" if language == "vi" else "possible reclaim/rejection"
    )
    assert (possible_reclaim in support) == (latest_side in ("below", "dưới"))
    if distance is None:
        assert nearest.endswith("chưa có dữ liệu." if language == "vi" else "unavailable.")
        assert (
            "Mark sau nến đóng so với mốc cũ: chưa có dữ liệu"
            if language == "vi"
            else "Later mark vs old levels: unavailable"
        ) in old
    else:
        display = {
            "146.72285607": "≈146.72",
            "126.62332609": "≈126.62",
            "0.00": "0.00",
        }[distance]
        assert nearest.endswith(f"{display} USDT.")
        mark = next(line for line in old.splitlines() if f"= {distance} USDT" in line)
        level_name = "hỗ trợ" if language == "vi" else "support"
        assert f"{latest_side} {level_name} {old_support}" in mark
        assert mark_price is not None and mark_price in mark


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize(
    ("asset", "level", "close", "mark_price", "distance"),
    [
        ("BTC", "45677.20", "45000.00", "44939.50000000", "737.70"),
        ("ETH", "1507.77", "1490.00", "1481.01000000", "26.76"),
    ],
)
def test_nearest_frozen_level_summarizes_seventeen_validated_closes(
    language: ReportLanguage,
    asset: Asset,
    level: str,
    close: str,
    mark_price: str,
    distance: str,
) -> None:
    source = _snapshot(asset)
    hourly = source.series[2]
    history = tuple(candle.model_copy(update={"low": Decimal(level)}) for candle in hourly.candles)
    prior = source.model_copy(
        update={"series": (*source.series[:2], hourly.model_copy(update={"candles": history}))}
    )
    bars = tuple(
        history[-1].model_copy(
            update={
                "open_time": history[-1].open_time + timedelta(hours=index),
                "close_time": history[-1].close_time + timedelta(hours=index),
                "close": Decimal(close),
                "low": Decimal(close),
            }
        )
        for index in range(1, 18)
    )
    current = prior.model_copy(
        update={
            "cutoff": bars[-1].close_time + timedelta(minutes=1),
            "series": (*prior.series[:2], hourly.model_copy(update={"candles": bars})),
        }
    )
    mark = (
        _context(current)
        .snapshots[0]
        .metrics[0]
        .model_copy(
            update={
                "value": Decimal(mark_price),
                "observed_at": bars[-1].close_time + timedelta(seconds=1),
            }
        )
    )

    rendered = render_prior_levels(observe_prior_levels(prior, current), language, bars, mark=mark)

    nearest = rendered.splitlines()[0]
    assert level in nearest
    assert ("below" if language == "en" else "dưới") in nearest
    assert ": 17;" in nearest
    assert nearest.endswith(f"{distance} USDT.")
    assert "premiumIndex" in nearest
    assert ("observation only" if language == "en" else "chỉ quan sát") in nearest
