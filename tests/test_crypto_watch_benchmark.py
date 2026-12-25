import json
import sys
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tests.crypto_watch_fixtures import CUTOFF, MS, wire_rows
from tests.test_crypto_watch_archive import archive_path, rows_for, write_archive
from tradingagents.dataflows.crypto_watch_benchmark import Window, main, replay
from tradingagents.dataflows.crypto_watch_benchmark_scoring import score_entry, summarize
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import (
    EPOCH,
    INTERVALS,
    WatchCandle,
    WatchSeries,
    WatchSnapshot,
)
from tradingagents.dataflows.crypto_watch_scenario_models import HypotheticalPlan

HOUR = timedelta(hours=1)
STAMP = CUTOFF + timedelta(seconds=9)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("case", ["baseline", "pullback", "two_failures", "opposite"])
def test_replay_keeps_exact_baseline_and_requires_one_nonconflicting_gate(
    direction: int, case: str
) -> None:
    series = []
    for interval in INTERVALS:
        rows = wire_rows(
            interval, -direction if interval == "1h" and case == "opposite" else direction
        )
        if interval == "4h" and case in ("pullback", "two_failures"):
            rows[-2][3 if direction > 0 else 2] = str(200 + direction * 43)
        if interval == "1h" and case == "two_failures":
            rows[-1][1:5] = rows[-2][1:5]
        series.append(
            WatchSeries(
                interval=interval,
                candles=tuple(
                    WatchCandle(
                        interval=interval,
                        open_time=EPOCH + row[0] * MS,
                        close_time=EPOCH + row[6] * MS,
                        open=Decimal(row[1]),
                        high=Decimal(row[2]),
                        low=Decimal(row[3]),
                        close=Decimal(row[4]),
                        volume=Decimal(row[5]),
                    )
                    for row in rows
                ),
            )
        )
    prefix = WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        as_of=CUTOFF,
        cutoff=CUTOFF,
        observable_at=STAMP,
        server_time=None,
        series=tuple(series),
    )
    end = CUTOFF + HOUR
    daily, four, hourly = prefix.series
    future_bar = WatchCandle(
        interval="1h",
        open_time=CUTOFF,
        close_time=end - MS,
        open=Decimal(999),
        high=Decimal(999),
        low=Decimal(999),
        close=Decimal(999),
        volume=Decimal(1),
    )
    archive = WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        as_of=end,
        cutoff=end,
        observable_at=end,
        server_time=None,
        series=(daily, four, WatchSeries(interval="1h", candles=(*hourly.candles, future_bar))),
    )

    (row,) = replay(archive, Window(CUTOFF, end))

    assert row.baseline == evaluate_watch(prefix)
    assert row.baseline.observable_at == STAMP
    side = "long" if direction > 0 else "short"
    if case in ("baseline", "two_failures"):
        assert row.near_misses == ()
        assert row.baseline.action == (f"consider_{side}" if case == "baseline" else "wait")
        if case == "two_failures":
            assert (
                sum(c.name.startswith(f"{side}:") and not c.met for c in row.baseline.conditions)
                == 2
            )
    else:
        (miss,) = row.near_misses
        assert row.baseline.action == "wait" and row.baseline.hypothetical is None
        assert miss.side == side and not miss.failed.met
        assert miss.failed in row.baseline.conditions
        if case == "opposite":
            assert miss.failed.interval == "1h" and miss.eligible_plan is None
        else:
            assert miss.failed.interval == "4h" and miss.eligible_plan is not None
            assert miss.eligible_plan.invalidation == Decimal(239 if direction > 0 else 161)


@pytest.mark.parametrize(
    "case",
    ["full", "gap", "missing_entry", "invalid_level", "close_at_cutoff", "expiry", "inclusive"],
)
def test_exact_entry_contiguous_marks_and_frozen_costs(case: str) -> None:
    plan = HypotheticalPlan(
        direction="long",
        decision_as_of=CUTOFF,
        observable_at=STAMP,
        invalidation=Decimal(100 if case == "invalid_level" else 95),
        swing_start=CUTOFF - 16 * HOUR,
        swing_end=CUTOFF - 4 * HOUR - MS,
        confirmed_at=CUTOFF - MS,
    )
    bars = tuple(
        WatchCandle(
            interval="1h",
            open_time=CUTOFF + i * HOUR,
            close_time=CUTOFF + (i + 1) * HOUR - MS,
            open=Decimal(
                90 if i == 2 and case not in ("expiry", "inclusive") else 100 if i else 110
            ),
            high=Decimal(112),
            low=Decimal(
                95 if i == 2 and case == "inclusive" else 89 if i == 2 and case != "expiry" else 99
            ),
            close=Decimal(110),
            volume=Decimal(1),
        )
        for i in range(169)
        if not (case == "gap" and i == 5 or case == "missing_entry" and i == 1)
    )
    cutoff = CUTOFF + 169 * HOUR - (MS if case == "close_at_cutoff" else timedelta(0))

    score = score_entry(plan, WatchSeries(interval="1h", candles=bars), cutoff)

    assert score.start == CUTOFF + HOUR
    assert len(score.fixed) == {
        "gap": 1,
        "missing_entry": 0,
        "invalid_level": 0,
        "close_at_cutoff": 2,
    }.get(case, 3)
    if case in ("missing_entry", "invalid_level"):
        assert score.status == ("missing_entry" if case == "missing_entry" else "invalid_geometry")
        return
    assert score.fixed[0].end == CUTOFF + 5 * HOUR - MS
    assert score.fixed[0].result.gross == Decimal("0.10")
    assert score.fixed[0].result.net == Decimal("0.09795")
    if case in ("full", "expiry", "inclusive"):
        assert score.fixed[1].result.net == Decimal("0.0977")
        assert score.fixed[2].result.net == Decimal("0.0959")
        assert score.stopped == (case != "expiry")
        assert score.stop_or_expiry is not None
        assert score.stop_or_expiry.net == Decimal(
            {"full": "-0.102025", "inclusive": "-0.052025", "expiry": "0.0959"}[case]
        )
        if case == "full":
            assert score.fixed[0].mae == Decimal("-0.11")
            assert score.fixed[0].mfe == Decimal("0.12")
            future = WatchSeries(interval="1h", candles=bars)
            adjacent = score_entry(
                plan.model_copy(update={"observable_at": STAMP + 4 * HOUR}), future, cutoff
            )
            overlap = score_entry(
                plan.model_copy(update={"observable_at": STAMP + 2 * HOUR}), future, cutoff
            )
            cohort = summarize([adjacent, overlap, score])
            assert cohort.horizons[4].selected_stamps == (STAMP, STAMP + 4 * HOUR)
            assert cohort.horizons[168].selected_stamps == (STAMP,)
            assert cohort.horizons[168].stop_rate == 1
    else:
        assert score.stop_or_expiry is None


def test_cli_reads_local_mirror_and_reports_wait_without_scoring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for interval, hours in (("1d", 24), ("4h", 4), ("1h", 1)):
        write_archive(archive_path(tmp_path, interval), rows_for(hours))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark",
            "--archive-root",
            str(tmp_path),
            "--asset",
            "BTC",
            "--start",
            "2024-01-02",
            "--end",
            "2024-01-02T02:00Z",
        ],
    )

    main()

    (symbol,) = json.loads(capsys.readouterr().out)["symbols"]
    assert symbol["decision_count"] == symbol["wait_count"] == 2
    assert symbol["wait_reasons"] == {"insufficient_history": 2}
    assert symbol["baseline"]["directional_count"] == 0
    assert symbol["baseline"]["horizons"]["4"]["fixed"]["net"]["expectancy"] is None
