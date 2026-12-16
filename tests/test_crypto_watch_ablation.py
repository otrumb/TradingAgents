from datetime import timedelta
from decimal import Context, Decimal, localcontext
from typing import Literal

import pytest

from tests.crypto_watch_fixtures import CUTOFF, MS, watch_wire as watch_wire, wire_rows
from tradingagents.dataflows import crypto_watch_ablation as ablation
from tradingagents.dataflows.crypto_forecast_scoring import score_forecast
from tradingagents.dataflows.crypto_watch import collect_watch
from tradingagents.dataflows.crypto_watch_ablation import compare_watch_pullback
from tradingagents.dataflows.crypto_watch_backtest import evaluate_watch_history
from tradingagents.dataflows.crypto_watch_models import DURATIONS, WatchCandle, WatchRequest
from tradingagents.dataflows.crypto_watch_scenario_models import WatchCosts

HOUR = timedelta(hours=1)
STAMP = CUTOFF + timedelta(seconds=9)


@pytest.mark.parametrize("direction", [1, -1], ids=["long", "short"])
@pytest.mark.parametrize("gate", ["pullback", "none", "ema", "previous_extreme"])
def test_pullback_ablation_preserves_other_conditions_and_baseline(
    watch_wire: dict, direction: int, gate: Literal["pullback", "none", "ema", "previous_extreme"]
) -> None:
    rows = {interval: wire_rows(interval, direction) for interval in DURATIONS}
    four = rows["4h"]
    previous = Decimal(200 + direction * 44)
    extreme = 3 if direction > 0 else 2
    pivot = 2 if direction > 0 else 3
    if gate != "none":
        four[-2][extreme] = str(previous - direction)
    if gate == "previous_extreme":
        four[-2][pivot] = str(previous + direction * 3)
    if gate == "ema":
        for candle in four[-4:-1]:
            candle[1:5] = ["200", "201", "199", "200"]
        close = 200 + 5 * direction
        four[-1][1:5] = list(map(str, (close, close + 1, close - 1, close)))
    watch_wire["rows"] = rows
    snapshot = collect_watch(WatchRequest(asset="BTC", as_of=CUTOFF, timeout_seconds=7))
    end = CUTOFF + HOUR
    archive = snapshot.model_copy(update={"as_of": end, "cutoff": end, "observable_at": end})

    comparison = compare_watch_pullback(archive, (STAMP,))

    (row,) = comparison.rows
    (history,) = evaluate_watch_history(archive, (STAMP,))
    baseline, variant = row.baseline.forecast.decision, row.without_pullback.forecast.decision
    assert baseline == history.decision
    assert variant.conditions == baseline.conditions
    action = "consider_long" if direction > 0 else "consider_short"
    assert baseline.action == (action if gate == "none" else "wait")
    assert variant.action == (action if gate in {"none", "pullback"} else "wait")
    assert (
        comparison.changed_decision_count
        == comparison.added_directional_count
        == (1 if gate == "pullback" else 0)
    )
    if gate == "pullback":
        assert baseline.reasons == ("missing_setup",)
        assert (
            variant.model_copy(
                update={
                    "setup": "neutral",
                    "action": "wait",
                    "reasons": baseline.reasons,
                    "hypothetical": None,
                }
            )
            == baseline
        )
    else:
        assert variant == baseline
    side = "long" if direction > 0 else "short"
    other = "short" if direction > 0 else "long"
    for arm in (comparison.baseline, comparison.without_pullback):
        assert arm.by_direction[side].directional_count == arm.directional_count
        assert arm.by_direction[other].directional_count == 0
        for cohort in arm.by_direction.values():
            assert cohort.matured_count == cohort.stopped_count == 0
            assert cohort.selected_stamps == ()
            assert cohort.stopped_rate is None
            assert cohort.fixed_168h.mean_net_return is None
            assert cohort.fixed_168h.net_win_fraction is None
            assert cohort.stop_or_168h.mean_net_return is None
            assert cohort.stop_or_168h.net_win_fraction is None
    assert comparison.added_only[side].directional_count == (gate == "pullback")
    assert comparison.added_only[other].directional_count == 0


@pytest.mark.parametrize("direction", [1, -1], ids=["long", "short"])
def test_ablation_scores_matured_nonoverlapping_axes_without_future_decision_evidence(
    watch_wire: dict,
    direction: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    watch_wire["rows"] = {interval: wire_rows(interval, direction) for interval in DURATIONS}
    watch_wire["rows"]["4h"][-2][3 if direction > 0 else 2] = str(200 + direction * 43)
    snapshot = collect_watch(WatchRequest(asset="BTC", as_of=CUTOFF, timeout_seconds=7))
    daily, four, hourly = snapshot.series
    future = tuple(
        WatchCandle(
            interval="1h",
            open_time=CUTOFF + i * HOUR,
            close_time=CUTOFF + (i + 1) * HOUR - MS,
            open=Decimal(200 + direction * (48 if i == 0 else 50)),
            high=Decimal(248 if i == 0 else 255)
            if direction > 0
            else Decimal(161 if i == 1 else 152),
            low=Decimal(239 if i == 1 else 248)
            if direction > 0
            else Decimal(152 if i == 0 else 145),
            close=Decimal(200 + direction * (48 if i == 0 else 55)),
            volume=Decimal(1),
        )
        for i in range(170)
    )
    end = CUTOFF + 170 * HOUR
    archive = snapshot.model_copy(
        update={
            "as_of": end,
            "cutoff": end,
            "observable_at": end,
            "series": (daily, four, hourly.model_copy(update={"candles": hourly.candles + future})),
        }
    )
    costs = WatchCosts(round_trip_fee=Decimal("0.002"))

    comparison = compare_watch_pullback(archive, (STAMP, STAMP + HOUR), costs)

    assert comparison.baseline.reason_counts == {"missing_setup": 2}
    assert comparison.baseline.fixed_168h.mean_net_return is None
    arm = comparison.without_pullback
    assert arm.directional_count == arm.matured_count == 2
    assert arm.selected_stamps == (STAMP,)
    assert arm.stopped_count == 1
    first = comparison.rows[0].without_pullback
    assert first.entry.expected_open == CUTOFF + HOUR
    assert first.entry.entry_price == Decimal(200 + direction * 50)
    with localcontext(Context(prec=28)):
        assert arm.fixed_168h.mean_net_return == (
            Decimal("0.0149") if direction > 0 else Decimal(5) / 150 - Decimal("0.0051")
        )
        assert arm.stop_or_168h.mean_net_return == (
            Decimal("-0.0470125") if direction > 0 else -Decimal(11) / 150 - Decimal("0.0030125")
        )
    assert arm.fixed_168h.net_win_fraction == 1
    assert arm.stop_or_168h.net_win_fraction == 0
    side = "long" if direction > 0 else "short"
    assert arm.stopped_rate == 1
    assert arm.by_direction[side] == comparison.added_only[side]
    assert arm.by_direction[side].directional_count == 2
    assert arm.by_direction[side].matured_count == 2
    assert arm.by_direction[side].selected_stamps == (STAMP,)
    assert arm.by_direction[side].fixed_168h == arm.fixed_168h
    assert arm.by_direction[side].stop_or_168h == arm.stop_or_168h

    # First baseline signal overlaps the added signal. Added-only selects afresh.
    original_evaluate = ablation.evaluate_watch
    monkeypatch.setattr(
        ablation,
        "evaluate_watch",
        lambda prefix: (
            ablation._evaluate_watch(prefix, require_pullback=False)
            if prefix.observable_at == STAMP
            else original_evaluate(prefix)
        ),
    )
    mixed = compare_watch_pullback(archive, (STAMP, STAMP + HOUR), costs)
    added = mixed.added_only[side]
    assert mixed.baseline.directional_count == 1
    assert mixed.without_pullback.selected_stamps == (STAMP,)
    assert added.directional_count == added.matured_count == 1
    assert added.selected_stamps == (STAMP + HOUR,)
    assert set(added.selected_stamps) - set(mixed.without_pullback.selected_stamps) == {
        STAMP + HOUR
    }
    assert set(mixed.without_pullback.selected_stamps) - set(added.selected_stamps) == {STAMP}
    assert added.stopped_count == 0
    assert added.stopped_rate == 0
    assert added.fixed_168h == added.stop_or_168h
    monkeypatch.setattr(ablation, "evaluate_watch", original_evaluate)

    boundary = STAMP + HOUR - MS
    short_end = CUTOFF + 2 * HOUR
    truncated = archive.model_copy(
        update={
            "as_of": short_end,
            "cutoff": short_end,
            "observable_at": short_end,
            "series": (
                daily,
                four,
                hourly.model_copy(update={"candles": hourly.candles + future[:2]}),
            ),
        }
    )
    early = compare_watch_pullback(truncated, (STAMP, boundary), costs)
    assert early.rows[0].without_pullback.forecast == first.forecast
    assert early.rows[0].without_pullback.invalidation_touch is not None
    assert early.without_pullback.matured_count == 0
    assert early.without_pullback.stop_or_168h.mean_net_return is None
    immature = early.added_only[side]
    assert immature.directional_count == 2
    assert immature.matured_count == immature.stopped_count == 0
    assert immature.selected_stamps == ()
    assert immature.stopped_rate is None
    assert immature.fixed_168h.mean_net_return is None
    assert immature.stop_or_168h.mean_net_return is None
    for side in (early.rows[1].baseline, early.rows[1].without_pullback):
        assert side.forecast.decision.latest_close_times[2] == CUTOFF - MS


def test_directional_cohorts_select_overlapping_sides_independently(watch_wire: dict) -> None:
    scores = []
    for direction in (1, -1):
        watch_wire["rows"] = {interval: wire_rows(interval, direction) for interval in DURATIONS}
        snapshot = collect_watch(WatchRequest(asset="BTC", as_of=CUTOFF, timeout_seconds=7))
        end = CUTOFF + 170 * HOUR
        archive = snapshot.model_copy(update={"as_of": end, "cutoff": end, "observable_at": end})
        forecast = compare_watch_pullback(archive, (STAMP,)).rows[0].baseline.forecast
        hourly = snapshot.series[2]
        future = tuple(
            WatchCandle(
                interval="1h",
                open_time=CUTOFF + i * HOUR,
                close_time=CUTOFF + (i + 1) * HOUR - MS,
                open=Decimal(200),
                high=Decimal(201),
                low=Decimal(199),
                close=Decimal(200),
                volume=Decimal(1),
            )
            for i in range(170)
        )
        scores.append(score_forecast(forecast, hourly.model_copy(update={"candles": future}), end))
    arm = ablation._summarize_arm(tuple(scores))
    assert arm.directional_count == arm.matured_count == 2
    assert arm.selected_stamps == (STAMP,)
    for side in ("long", "short"):
        cohort = arm.by_direction[side]
        assert cohort.directional_count == cohort.matured_count == 1
        assert cohort.selected_stamps == (STAMP,)
        assert cohort.stopped_count == 0
        assert cohort.stopped_rate == 0
        assert cohort.fixed_168h == cohort.stop_or_168h
        assert cohort.fixed_168h.mean_net_return is not None
