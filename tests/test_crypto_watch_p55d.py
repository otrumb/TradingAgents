import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

import pytest

from tests.crypto_watch_fixtures import CUTOFF, MS, wire_rows
from tests.test_crypto_watch_archive import write_archive
from tradingagents.dataflows.crypto_p55d_paths import HourlyPaths, describe
from tradingagents.dataflows.crypto_p55d_strategy import gate, research_plan, summarize
from tradingagents.dataflows.crypto_watch_benchmark import Side
from tradingagents.dataflows.crypto_watch_funding import FundingHistory, FundingSettlement
from tradingagents.dataflows.crypto_watch_models import (
    EPOCH,
    INTERVALS,
    Direction,
    WaitReason,
    WatchCandle,
    WatchDecision,
    WatchSeries,
    WatchSnapshot,
)
from tradingagents.dataflows.crypto_watch_p55d import main
from tradingagents.dataflows.crypto_watch_scenario_models import HypotheticalPlan

H = timedelta(hours=1)
LAG = timedelta(seconds=9)
OHLC = tuple[int, int, int, int]
Health = Literal["ok", "unavailable", "insufficient_history", "stale"]


def _plan(hour: int, side: Side = "long") -> HypotheticalPlan:
    boundary = CUTOFF + hour * H
    return HypotheticalPlan(
        direction=side,
        decision_as_of=boundary,
        observable_at=boundary + LAG,
        invalidation=Decimal(90 if side == "long" else 110),
        swing_start=CUTOFF - 16 * H,
        swing_end=CUTOFF - 4 * H - MS,
        confirmed_at=CUTOFF - MS,
    )


def _paths(hours: int, edits: dict[int, OHLC | None], cutoff: datetime) -> HourlyPaths:
    bars = []
    for i in range(hours):
        prices = edits.get(i, (100, 111, 99, 110))
        if prices is None:
            continue
        opened, high, low, close = map(Decimal, prices)
        bars.append(
            WatchCandle(
                interval="1h",
                open_time=CUTOFF + i * H,
                close_time=CUTOFF + (i + 1) * H - MS,
                open=opened,
                high=high,
                low=low,
                close=close,
                volume=Decimal(1),
            )
        )
    return HourlyPaths.index(WatchSeries(interval="1h", candles=tuple(bars)), cutoff)


@pytest.mark.parametrize(
    "reasons,signals,health,expected",
    [
        (("neutral_bias",), ("neutral", "long", "long"), "ok", ("B_neutral_bias", "long")),
        (("missing_trigger",), ("short", "short", "neutral"), "ok", ("C_missing_trigger", "short")),
        (("missing_setup",), ("long", "neutral", "long"), "ok", ("D_missing_setup", "long")),
        (("missing_setup",), ("long", "neutral", "neutral"), "ok", "not_eligible"),
        (("neutral_bias",), ("neutral", "long", "short"), "ok", "conflict"),
        (("timeframe_conflict",), ("long", "long", "short"), "ok", "conflict"),
        (("missing_trigger",), ("long", "long", "neutral"), "stale", "unhealthy"),
        (("missing_setup", "neutral_bias"), ("long", "neutral", "long"), "ok", "ambiguous_reasons"),
    ],
)
def test_gate_requires_one_healthy_aligned_wait_reason(
    reasons: tuple[WaitReason, ...],
    signals: tuple[Direction, Direction, Direction],
    health: Health,
    expected: str | tuple[str, str],
) -> None:
    bias, setup, trigger = signals
    decision = WatchDecision(
        asset="BTC",
        symbol="BTCUSDT",
        as_of=CUTOFF,
        cutoff=CUTOFF,
        observable_at=CUTOFF + LAG,
        bias=bias,
        setup=setup,
        trigger=trigger,
        statuses=("ok", "ok", health),
        reasons=reasons,
    )

    assert gate(decision) == expected


def test_descriptive_horizons_use_exact_open_and_never_bridge_gap_or_cutoff() -> None:
    paths = _paths(190, {0: (40, 40, 40, 40), 5: None}, CUTOFF + 100 * H)
    stamps = [CUTOFF + i * H + LAG for i in (0, 1, 4, 5, 6, 96, 99)]

    report = describe(stamps, paths)

    four = report[4]
    assert (four.missing_entry_count, four.incomplete_path_count, four.complete_path_count) == (
        2,
        2,
        3,
    )
    assert four.selected_stamps == (stamps[0], stamps[3])
    assert four.overlap_excluded_count == 1
    assert four.price.mean_return == Decimal("0.1")
    assert four.price.mean_down_excursion == Decimal("-0.01")
    assert four.price.mean_up_excursion == Decimal("0.11")
    assert report[24].selected_stamps == report[72].selected_stamps == (stamps[3],)
    assert report[168].complete_path_count == 0
    assert report[168].price.mean_return is None


@pytest.mark.parametrize(("side", "stop"), [("long", 90), ("short", 110)])
def test_research_stop_uses_three_prior_bars_not_latest(side: Side, stop: int) -> None:
    four = tuple(
        WatchCandle(
            interval="4h",
            open_time=CUTOFF + i * 4 * H,
            close_time=CUTOFF + (i + 1) * 4 * H - MS,
            open=Decimal(100),
            high=Decimal(high),
            low=Decimal(low),
            close=Decimal(100),
            volume=Decimal(1),
        )
        for i, (low, high) in enumerate(((94, 107), (90, 107), (93, 110), (50, 150)), -4)
    )
    prefix = WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        as_of=CUTOFF,
        cutoff=CUTOFF,
        observable_at=CUTOFF + LAG,
        server_time=None,
        series=(
            WatchSeries(interval="1d"),
            WatchSeries(interval="4h", candles=four),
            WatchSeries(interval="1h"),
        ),
    )

    assert research_plan(prefix, side).invalidation == stop


@pytest.mark.parametrize(
    "edits,status",
    [
        ({1: None}, "missing_entry"),
        ({1: (90, 100, 89, 100)}, "invalid_geometry"),
        ({1: (100, 101, 90, 100), 55: None}, "incomplete_path"),
    ],
)
def test_unresolved_reservation_does_not_backfill_or_score_abstain(
    edits: dict[int, OHLC | None],
    status: str,
) -> None:
    paths = _paths(180, edits, CUTOFF + 180 * H)

    report = summarize([_plan(1, "short"), _plan(0)], paths, None)

    assert report.selected_stamps == (CUTOFF + LAG,)
    assert report.overlap_excluded_count == 1
    assert report.unresolved_counts[status] == 1
    assert report.proxy_full["nominal"].comparable_count == 0
    assert report.proxy_full["nominal"].abstain_return_per_case is None


def test_gap_stop_and_signed_funding_compare_same_rows_with_cost_stress() -> None:
    edits: dict[int, OHLC | None] = dict.fromkeys(range(1, 10), (100, 109, 99, 101))
    edits[10] = (115, 117, 112, 114)
    paths = _paths(337, edits, CUTOFF + 337 * H)
    at = CUTOFF + 8 * H
    history = FundingHistory("BTCUSDT", {at: FundingSettlement(at, Decimal("0.01"), Decimal(200))})

    report = summarize([_plan(168), _plan(0, "short")], paths, history)

    assert report.funding_covered_stamps == (CUTOFF + LAG,)
    assert report.funding_missing_stamps == (CUTOFF + 168 * H + LAG,)
    assert report.proxy_matched["nominal"].expectancy_vs_abstain == Decimal("-0.152125")
    assert report.signed_matched["nominal"].expectancy_vs_abstain == Decimal("-0.132")
    assert report.signed_matched["double"].expectancy_vs_abstain == Decimal("-0.134")
    full = report.proxy_full["nominal"]
    assert (full.comparable_count, full.wins_vs_abstain, full.losses_vs_abstain) == (2, 1, 1)
    assert full.stop_rate == Decimal("0.5")
    assert full.leave_best_out_expectancy == Decimal("-0.152125")


def test_stop_bar_slot_is_excluded_but_proxy_still_pays_closed_hours() -> None:
    paths = _paths(169, {8: (85, 100, 82, 99)}, CUTOFF + 169 * H)

    report = summarize([_plan(0)], paths, FundingHistory("BTCUSDT", {}))

    assert report.funding_covered_count == 1
    assert report.signed_matched["nominal"].expectancy_vs_abstain == Decimal("-0.152")
    assert report.proxy_matched["nominal"].expectancy_vs_abstain == Decimal("-0.1521")


def test_cli_reports_unavailable_and_censors_after_last_directional_signal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for interval in INTERVALS:
        months: dict[str, list[list[str]]] = defaultdict(list)
        rows = wire_rows(interval)
        if interval == "1h":
            last = rows[-1]
            for offset in (0, 1, 2, 4):
                row = last.copy()
                row[0] = (CUTOFF + offset * H - EPOCH) // MS
                row[6] = (CUTOFF + (offset + 1) * H - EPOCH) // MS - 1
                rows.append(row)
        for row in rows:
            month = (EPOCH + int(row[0]) * MS).strftime("%Y-%m")
            months[month].append(list(map(str, row)))
        for month, values in months.items():
            write_archive(
                tmp_path
                / "monthly"
                / "klines"
                / "BTCUSDT"
                / interval
                / f"BTCUSDT-{interval}-{month}.zip",
                values,
            )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p55d",
            "--archive-root",
            str(tmp_path),
            "--asset",
            "BTC",
            "ETH",
            "--start",
            (CUTOFF - H).isoformat(),
            "--end",
            (CUTOFF + 5 * H).isoformat(),
        ],
    )

    main()

    btc, eth = json.loads(capsys.readouterr().out)["symbols"]
    assert btc["directional_count"] == 1
    reasons = btc["descriptive_by_wait_reason"]
    early = reasons["insufficient_history"]
    assert early["next_directional_observed_count"] == 1
    assert early["median_hours_to_next_observed"] == 1
    trigger = reasons["missing_trigger"]
    assert trigger["right_censored_count"] == 4
    four = trigger["horizons"]["4"]
    assert (four["missing_entry_count"], four["incomplete_path_count"]) == (2, 2)
    cohort = btc["strategy_168h_by_cohort"]["C_missing_trigger"]
    assert cohort["selected_stamps"] == [(CUTOFF + H + LAG).isoformat()]
    assert cohort["unresolved_counts"]["incomplete_path"] == 1
    missing = eth["descriptive_by_wait_reason"]["unavailable"]
    assert missing["wait_count"] == missing["right_censored_count"] == 6
    assert missing["horizons"]["4"]["missing_entry_count"] == 6
