from datetime import timedelta
from decimal import Decimal

import pytest

from tests.double_turn_fixtures import FLAT, TOP, inputs, reflect
from tests.test_report_futures_mark import _snapshot
from tradingagents.dataflows.crypto_pattern_models import (
    CryptoPatternEvidence,
    PatternCatalogEvidence,
)
from tradingagents.dataflows.crypto_pattern_runtime import evaluate_stream, watch_stream
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import Interval, WatchSnapshot
from tradingagents.report_futures_observation import (
    ObservationEvidence,
    nearest_neckline,
    render_observation_group,
)


def pattern_snapshot(top: bool = True, interval: Interval = "1h") -> WatchSnapshot:
    rows = (FLAT,) * 147 + TOP + (("89", "91", "88", "89"),)
    bars = inputs(rows if top else reflect(rows), interval).candles
    hours = bars if interval == "1h" else inputs((FLAT,) * (4 * len(bars)), "1h").candles
    source = _snapshot("BTC")
    server = hours[-1].close_time + timedelta(minutes=21)
    return WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        as_of=None,
        server_time=server,
        cutoff=server - timedelta(seconds=5),
        observable_at=server,
        series=tuple(
            series.model_copy(
                update={
                    "candles": hours
                    if series.interval == "1h"
                    else bars
                    if series.interval == interval
                    else ()
                }
            )
            for series in source.series
        ),
    )


def pattern_evidence(snapshot: WatchSnapshot) -> CryptoPatternEvidence:
    assert snapshot.observable_at is not None
    return CryptoPatternEvidence(
        asset=snapshot.asset,
        run_date=snapshot.observable_at.date(),
        catalog=PatternCatalogEvidence(),
        streams=tuple(
            evaluate_stream(watch_stream(snapshot.asset, series, snapshot.observable_at))
            for series in snapshot.series[1:]
            if series.candles
        ),
    )


@pytest.mark.parametrize("top", [True, False])
@pytest.mark.parametrize("interval", ["1h", "4h"])
def test_report_and_native_cli_select_same_confirmed_geometry(
    top: bool, interval: Interval
) -> None:
    snapshot = pattern_snapshot(top, interval)
    evidence = pattern_evidence(snapshot)
    reference = nearest_neckline(snapshot, "en")
    report = render_observation_group(
        snapshot, ObservationEvidence(evaluate_watch(snapshot), evidence, None, None), "en"
    )

    assert reference is not None
    assert reference.level == Decimal(90 if top else 110)
    assert reference.reaction_start == snapshot.series[2].candles[-1].close_time + timedelta(
        milliseconds=1
    )
    assert f"{reference.title} {reference.level:f};" in report


@pytest.mark.parametrize("damage", ["geometry", "confirmation", "endpoint", "retrieval", "state"])
@pytest.mark.parametrize("top", [True, False])
def test_full_report_rejects_evidence_not_bound_to_same_run(top: bool, damage: str) -> None:
    snapshot = pattern_snapshot(top)
    evidence = pattern_evidence(snapshot)
    stream = evidence.streams[0]
    if damage in {"geometry", "confirmation"}:
        events = tuple(
            event.model_copy(
                update=(
                    {"first_price": event.first_price + 1}
                    if damage == "geometry"
                    else {"confirmation_at": event.signal_at - timedelta(hours=1)}
                )
            )
            if event.event_type == "chart" and event.status == "confirmed"
            else event
            for event in stream.events
        )
        stream = stream.model_copy(update={"events": events})
    elif damage == "state":
        stream = stream.model_copy(update={"bar_state": "historical_confirmed"})
    else:
        assert snapshot.observable_at is not None
        updates = (
            {"endpoint": "/api/v3/klines"}
            if damage == "endpoint"
            else {"retrieved_at": snapshot.observable_at + timedelta(seconds=1)}
        )
        stream = stream.model_copy(
            update={"provenance": stream.provenance.model_copy(update=updates)}
        )
    evidence = evidence.model_copy(update={"streams": (stream,)})

    report = render_observation_group(
        snapshot, ObservationEvidence(evaluate_watch(snapshot), evidence, None, None), "en"
    )

    assert "neckline" not in report
    assert "Next projected 1h thresholds" in report


@pytest.mark.parametrize("damage", ["gap", "forming", "cutoff", "finality"])
def test_native_reference_skips_ineligible_stream(damage: str) -> None:
    snapshot = pattern_snapshot()
    hour = snapshot.series[2]
    bars = hour.candles
    if damage == "gap":
        bars = (*bars[:10], *bars[11:])
    elif damage == "forming":
        bars = bars[:-1]
    elif damage == "finality":
        bars = (*bars[:-1], bars[-1].model_copy(update={"finality": "open"}))
    else:
        snapshot = snapshot.model_copy(update={"cutoff": bars[-1].close_time})
    snapshot = snapshot.model_copy(
        update={"series": (*snapshot.series[:2], hour.model_copy(update={"candles": bars}))}
    )

    assert nearest_neckline(snapshot, "en") is None


def test_equal_distance_prefers_4h_before_1h() -> None:
    snapshot = pattern_snapshot(False, "4h")
    count = len(snapshot.series[2].candles)
    rows = (
        (FLAT,) * 147
        + TOP
        + (("89", "91", "88", "89"),)
        + (FLAT,) * (count - 162)
        + (("100", "101", "94", "100"),)
    )
    hours = inputs(rows, "1h").candles
    snapshot = snapshot.model_copy(
        update={
            "series": (
                *snapshot.series[:2],
                snapshot.series[2].model_copy(update={"candles": hours}),
            )
        }
    )

    reference = nearest_neckline(snapshot, "en")

    assert reference is not None and reference.level == Decimal(110)
    assert "4h double-bottom" in reference.title


@pytest.mark.parametrize("corrupt_latest", [False, True])
def test_latest_eligible_confirmation_precedes_distance(corrupt_latest: bool) -> None:
    scaled = tuple(
        (
            str(Decimal(o) * Decimal("0.9")),
            str(Decimal(h) * Decimal("0.9")),
            str(Decimal(low) * Decimal("0.9")),
            str(Decimal(c) * Decimal("0.9")),
        )
        for o, h, low, c in TOP
    )
    rows = (
        (FLAT,) * 147
        + TOP
        + (("89", "91", "88", "89"),)
        + (FLAT,) * 20
        + scaled
        + (("80", "82", "79", "80"), ("89", "91", "88", "89"))
    )
    snapshot = pattern_snapshot()
    bars = inputs(rows, "1h").candles
    server = bars[-1].close_time + timedelta(minutes=21)
    snapshot = snapshot.model_copy(
        update={
            "server_time": server,
            "observable_at": server,
            "cutoff": server - timedelta(seconds=5),
            "series": (
                *snapshot.series[:2],
                snapshot.series[2].model_copy(update={"candles": bars}),
            ),
        }
    )
    evidence = pattern_evidence(snapshot)
    if corrupt_latest:
        stream = evidence.streams[0]
        stream = stream.model_copy(
            update={
                "events": tuple(
                    event.model_copy(update={"first_price": event.first_price + 1})
                    if event.event_type == "chart"
                    and event.status == "confirmed"
                    and event.neckline == 81
                    else event
                    for event in stream.events
                )
            }
        )
        evidence = evidence.model_copy(update={"streams": (stream,)})

    report = render_observation_group(
        snapshot, ObservationEvidence(evaluate_watch(snapshot), evidence, None, None), "en"
    )

    level = "90" if corrupt_latest else "81.0"
    assert f"double-top neckline {level};" in report
