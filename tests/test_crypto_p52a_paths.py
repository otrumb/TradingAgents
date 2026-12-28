from dataclasses import asdict
from decimal import Decimal

import pytest

from tests.test_crypto_watch_p43 import END, MS, Prices, _future, _plan
from tradingagents.dataflows.crypto_p52a_paths import ExitKind, FrozenRow, replay
from tradingagents.dataflows.crypto_watch_benchmark import Side
from tradingagents.dataflows.crypto_watch_funding import FundingReplayError
from tradingagents.dataflows.crypto_watch_models import WatchSeries
from tradingagents.dataflows.crypto_watch_p43_paths import mark_path


def frozen_row(side: Side, series: WatchSeries) -> FrozenRow:
    marks = mark_path(_plan(side), series, END)
    data = asdict(marks)
    for key in ("fixed", "stop_or_horizon"):
        data[key] = {str(h): mark for h, mark in data[key].items()}
    return FrozenRow.model_validate(dict(data, cohorts=("combined", side)))


@pytest.mark.parametrize("side", ["long", "short"])
@pytest.mark.parametrize(
    ("move", "r", "expected", "gross"),
    [
        pytest.param((100, 105, 99, 100), 1, ("target", "target"), "0.05", id="1R-equality"),
        pytest.param((100, 110, 99, 100), 2, ("target", "target"), "0.10", id="2R-equality"),
        pytest.param((100, 115, 99, 100), 3, ("target", "target"), "0.15", id="3R-equality"),
        pytest.param((100, 104, 95, 99), 1, ("stop", "stop"), "-0.05", id="stop-equality"),
        pytest.param((95, 110, 93, 99), 1, ("stop", "stop"), "-0.05", id="stop-open-equality"),
        pytest.param((93, 110, 92, 99), 1, ("stop", "stop"), "-0.07", id="stop-gap"),
        pytest.param(
            (105, 110, 94, 99), 1, ("target", "target"), "0.05", id="target-open-equality"
        ),
        pytest.param((111, 112, 94, 99), 2, ("target", "target"), "0.10", id="target-gap"),
        pytest.param((100, 115, 95, 99), 3, ("stop", "target"), "0.15", id="dual-touch"),
        pytest.param((100, 104, 96, 99), 1, ("expiry", "expiry"), "-0.02", id="expiry"),
    ],
)
def test_locked_fills_mirror_by_side(
    side: Side, move: Prices, r: int, expected: tuple[ExitKind, ExitKind], gross: str
) -> None:
    series = WatchSeries(interval="1h", candles=_future({1: (100, 101, 99, 100), 2: move}))
    if side == "short":
        series = WatchSeries(
            interval="1h",
            candles=tuple(
                bar.model_copy(
                    update={
                        "open": 200 - bar.open,
                        "high": 200 - bar.low,
                        "low": 200 - bar.high,
                        "close": 200 - bar.close,
                    }
                )
                for bar in series.candles
            ),
        )
    row = frozen_row(side, series)

    branch = replay(row, series, END).targets[r]

    assert (branch.stop_first.kind, branch.target_first.kind) == expected
    assert branch.target_first.gross == Decimal(gross)
    assert branch.target_first.hours == (168 if expected[1] == "expiry" else 2)
    assert branch.stop_first.gross == (
        Decimal("-0.05") if expected != (expected[1], expected[1]) else Decimal(gross)
    )


@pytest.mark.parametrize("truncated", [True, False])
def test_early_exit_cannot_hide_gap_or_unfinalized_expiry(truncated: bool) -> None:
    bars = _future({1: (100, 115, 94, 100)})
    row = frozen_row("long", WatchSeries(interval="1h", candles=bars))
    changed = WatchSeries(interval="1h", candles=bars[:50] + bars[51:] if truncated else bars)

    with pytest.raises(FundingReplayError, match="missing mature 168h path"):
        replay(row, changed, END if truncated else END - MS)
