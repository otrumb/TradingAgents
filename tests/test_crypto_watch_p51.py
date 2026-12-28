import json
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tests.crypto_watch_fixtures import CUTOFF, MS, wire_rows
from tests.test_crypto_watch_archive import write_archive
from tradingagents.dataflows.crypto_watch_benchmark import Side
from tradingagents.dataflows.crypto_watch_funding import FundingHistory, FundingSettlement
from tradingagents.dataflows.crypto_watch_models import (
    EPOCH,
    INTERVALS,
    WatchCandle,
    WatchCondition,
    WatchSeries,
)
from tradingagents.dataflows.crypto_watch_p51 import main
from tradingagents.dataflows.crypto_watch_p51_metrics import summarize_pairs
from tradingagents.dataflows.crypto_watch_p51_replay import Opportunity, ReplayClock, select
from tradingagents.dataflows.crypto_watch_scenario_models import HypotheticalPlan

H = timedelta(hours=1)
LAG = timedelta(seconds=9)


def signal(side: Side = "long", at: datetime = CUTOFF) -> Opportunity:
    long = side == "long"
    return Opportunity(
        HypotheticalPlan(
            direction=side,
            decision_as_of=at,
            observable_at=at + LAG,
            invalidation=Decimal(90 if long else 110),
            swing_start=at - 16 * H,
            swing_end=at - 4 * H - MS,
            confirmed_at=at - MS,
        ),
        WatchCondition(
            interval="1h",
            name="long:close_above_prior_20_high" if long else "short:close_below_prior_20_low",
            observed=Decimal(105 if long else 95),
            threshold=Decimal(100),
            comparison=">" if long else "<",
            met=True,
            as_of=at - MS,
        ),
    )


def candle(at: datetime, prices: tuple[int, int, int, int], side: Side = "long") -> WatchCandle:
    opened, high, low, close = prices
    if side == "short":
        opened, high, low, close = 200 - opened, 200 - low, 200 - high, 200 - close
    return WatchCandle(
        interval="1h",
        open_time=at,
        close_time=at + H - MS,
        open=Decimal(opened),
        high=Decimal(high),
        low=Decimal(low),
        close=Decimal(close),
        volume=Decimal(1),
    )


def replay_clock(
    opportunity: Opportunity,
    edits: dict[int, tuple[int, int, int, int] | None],
    cutoff: datetime | None = None,
) -> ReplayClock:
    at = opportunity.first_observation_open
    bars = []
    for i in range(172):
        values = edits.get(i, (105, 108, 104, 107))
        if values is not None:
            bars.append(candle(at + i * H, values, opportunity.plan.direction))
    return ReplayClock(WatchSeries(interval="1h", candles=tuple(bars)), cutoff or at + 172 * H)


@pytest.mark.parametrize("side", ["long", "short"])
def test_first_confirmation_ignores_intervening_bar_and_enters_at_exact_open(side: Side) -> None:
    opportunity = signal(side)
    clock = replay_clock(
        opportunity,
        {
            0: (106, 110, 100, 106),
            1: (105, 109, 89, 108),
            2: (102, 106, 101, 105),
        },
    )

    pair = clock.pair(opportunity)

    assert pair.baseline.expected_open == CUTOFF + H
    assert pair.baseline.status == "stopped"
    assert pair.retest.observation_close == CUTOFF + H - MS
    assert pair.retest.observation_available_at == CUTOFF + H + LAG
    assert pair.retest.status == "expired"
    assert pair.retest.outcome is not None
    assert pair.retest.outcome.entry_bar == CUTOFF + 2 * H
    assert pair.retest.outcome.entry_price == Decimal(102 if side == "long" else 98)
    assert pair.retest.outcome.outcome_bar == CUTOFF + 170 * H - MS


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize(
    "case,status",
    [
        ("stop_tie", "observation_stop"),
        ("gap", "pending_observation"),
        ("nonfinal", "pending_observation"),
        ("latency", "pending_observation"),
        ("expiry", "no_retest"),
        ("missing_open", "pending_entry"),
        ("invalid_open", "invalid_geometry"),
        ("path_gap_after_stop", "pending_path"),
        ("entry_bar_stop", "stopped"),
    ],
)
def test_retest_status_is_causal_and_mirrored(side: Side, case: str, status: str) -> None:
    opportunity = signal(side)
    edits: dict[int, tuple[int, int, int, int] | None] = {
        0: (100, 106, 99, 105),
        1: (105, 107, 99, 100),
        2: (105, 108, 100, 106),
    }
    cutoff = None
    if case == "stop_tie":
        edits[2] = (105, 108, 90, 107)
    if case == "gap":
        edits[1] = None
    if case in ("nonfinal", "latency"):
        cutoff = CUTOFF + (2 * H + timedelta(minutes=30) if case == "nonfinal" else 3 * H + LAG)
    if case == "expiry":
        edits[3] = edits[2]
        edits[2] = (105, 108, 101, 107)
    if case == "missing_open":
        edits[4] = None
    if case == "invalid_open":
        edits[4] = (90, 108, 90, 107)
    if case in ("path_gap_after_stop", "entry_bar_stop"):
        edits[4] = (102, 103, 90, 102)
    if case == "path_gap_after_stop":
        edits[100] = None

    arm = replay_clock(opportunity, edits, cutoff).pair(opportunity).retest

    assert arm.status == status
    if case in ("missing_open", "invalid_open", "path_gap_after_stop", "entry_bar_stop"):
        assert arm.expected_open == CUTOFF + 4 * H
    if case == "entry_bar_stop":
        assert arm.outcome is not None
        assert arm.outcome.closed_holding_bars == 1


def test_fixed_reservation_never_backfills_on_pending_and_includes_adjacent_boundary() -> None:
    first = signal()
    inside = signal(at=CUTOFF + 170 * H)
    adjacent = signal(at=CUTOFF + 171 * H)

    selection = select([adjacent, inside, first])

    assert selection.selected == (first, adjacent)
    assert replay_clock(first, {0: None, 1: None}).pair(first).baseline.status == "pending_entry"


def test_matched_metrics_keep_skipped_wins_and_losses_but_not_unknowns() -> None:
    winner, loser, filled, pending = (signal(at=CUTOFF + i * 200 * H) for i in range(4))
    selection = select([winner, loser, filled, pending])
    pairs = (
        replay_clock(winner, {1: (100, 110, 95, 100), 168: (105, 110, 104, 110)}).pair(winner),
        replay_clock(loser, {1: (100, 110, 90, 100)}).pair(loser),
        replay_clock(
            filled,
            {
                0: (106, 110, 100, 106),
                1: (110, 112, 104, 108),
                2: (100, 106, 99, 105),
                168: (105, 110, 104, 110),
                169: (105, 110, 104, 110),
            },
        ).pair(filled),
        replay_clock(pending, {0: None}).pair(pending),
    )

    cohort = summarize_pairs(selection, pairs, None)

    assert cohort.pair_exclusion_counts == {"retest:pending_observation": 1}
    assert cohort.rows[-1].returns == {}
    assert cohort.proxy.paired_stamps == tuple(
        row.plan.observable_at for row in (winner, loser, filled)
    )
    assert cohort.proxy.retest_fill_count == 1
    assert cohort.proxy.mean_entry_improvement == Decimal(10) / 110
    gross = cohort.proxy.costs["gross"]
    assert (gross.baseline_wins_skipped, gross.baseline_losses_skipped) == (1, 1)
    assert gross.paired_retest_minus_baseline.expectancy == Decimal("0.1") / 3
    assert gross.paired_leave_best_out_expectancy == 0
    assert gross.retest_per_opportunity.expectancy == Decimal("0.1") / 3
    assert gross.retest_per_fill.expectancy == Decimal("0.1")
    assert cohort.rows[0].returns["proxy_double"].retest == 0


def test_signed_funding_requires_both_paths_and_credits_short_with_recorded_mark() -> None:
    opportunity = signal("short")
    selection = select([opportunity])
    pair = replay_clock(opportunity, {0: (105, 106, 100, 105), 8: (105, 106, 90, 105)}).pair(
        opportunity
    )
    at = CUTOFF + 8 * H
    retest_alone_holds_slot = replay_clock(
        opportunity, {0: (105, 106, 100, 105), 1: (105, 106, 90, 105), 9: (105, 106, 90, 105)}
    ).pair(opportunity)
    history = FundingHistory("BTCUSDT", {at: FundingSettlement(at, Decimal("0.01"), Decimal(190))})

    matched = summarize_pairs(selection, (retest_alone_holds_slot,), history)
    missing = summarize_pairs(selection, (retest_alone_holds_slot,), FundingHistory("BTCUSDT", {}))
    no_slot = summarize_pairs(selection, (pair,), FundingHistory("BTCUSDT", {}))

    assert (
        matched.matched_signed_funding is not None
        and matched.matched_signed_funding.pair_count == 1
    )
    exact = matched.rows[0].returns["exact_nominal"]
    assert exact.retest - matched.rows[0].returns["gross"].retest == Decimal("0.018")
    assert exact.retest - matched.rows[0].returns["exact_double"].retest == Decimal("0.002")
    assert missing.unmatched_exact_funding_count == 1 and missing.proxy.pair_count == 1
    assert (
        missing.matched_signed_funding is not None
        and missing.matched_signed_funding.pair_count == 0
    )
    assert no_slot.unmatched_exact_funding_count == 0


def test_cli_reads_local_archive_with_missing_hour_and_freezes_watch_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for interval in INTERVALS:
        monthly: dict[str, list[list[str]]] = defaultdict(list)
        rows = wire_rows(interval)
        if interval == "1h":
            for offset in (1, 3):
                rows.append(rows[-1].copy())
                rows[-1][0] = (CUTOFF + offset * H - EPOCH) // MS
                rows[-1][6] = (CUTOFF + (offset + 1) * H - EPOCH) // MS - 1
        for row in rows:
            month = (EPOCH + int(row[0]) * MS).strftime("%Y-%m")
            monthly[month].append(list(map(str, row)))
        for month, values in monthly.items():
            path = (
                tmp_path
                / "monthly"
                / "klines"
                / "BTCUSDT"
                / interval
                / f"BTCUSDT-{interval}-{month}.zip"
            )
            write_archive(path, values)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p51",
            "--archive-root",
            str(tmp_path),
            "--asset",
            "BTC",
            "--start",
            CUTOFF.isoformat(),
            "--end",
            (CUTOFF + 4 * H).isoformat(),
        ],
    )

    main()

    (symbol,) = json.loads(capsys.readouterr().out)["symbols"]
    (row,) = symbol["by_side"]["long"]["rows"]
    assert row["stamp"] == (CUTOFF + LAG).isoformat()
    assert row["breakout_threshold"] == "245"
    assert row["structural_stop"] == "1"
    assert row["baseline"]["expected_open"] == (CUTOFF + H).isoformat()
    assert row["retest"]["status"] == "pending_observation"
    assert row["returns"] == {}
