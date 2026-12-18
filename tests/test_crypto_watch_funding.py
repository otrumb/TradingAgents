import json
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal, TypedDict

import pytest

from tests.test_crypto_forecast import COSTS, STAMP, bar, forecast
from tradingagents.dataflows.crypto_forecast_scoring import score_forecast
from tradingagents.dataflows.crypto_watch_ablation import (
    PullbackReplayComparison,
    PullbackReplayRow,
    _by_direction,
    _summarize_arm,
)
from tradingagents.dataflows.crypto_watch_funding import (
    FundingReplayError,
    load_funding_history,
    reprice_pullback_funding,
)
from tradingagents.dataflows.crypto_watch_models import WatchSeries

HOUR = timedelta(hours=1)


class WireRow(TypedDict):
    symbol: str
    fundingTime: int
    fundingRate: str
    markPrice: str | None


def wire(hour: int, rate: str = "0", mark: str | None = "100") -> WireRow:
    return {
        "symbol": "BTCUSDT",
        "fundingTime": int((STAMP + hour * HOUR).timestamp()) * 1000 + 1234,
        "fundingRate": rate,
        "markPrice": mark,
    }


def comparison_for(
    direction: Literal["long", "short"], *, stop_hour: int = 16, added_only: bool = False
) -> PullbackReplayComparison:
    stop_prices = (
        ("100", "100", "90", "100") if direction == "long" else ("100", "110", "100", "100")
    )
    cutoff = STAMP + 169 * HOUR
    future = WatchSeries(
        interval="1h",
        candles=tuple(
            bar(
                STAMP + i * HOUR,
                stop_prices if i == stop_hour else ("100", "100", "100", "100"),
            )
            for i in range(169)
        ),
    )
    later = STAMP + HOUR
    first = score_forecast(forecast(direction), future, cutoff)
    second = score_forecast(forecast(direction, later), future, cutoff)
    later_baseline = (
        score_forecast(forecast("wait", later), future, cutoff) if added_only else second
    )
    return PullbackReplayComparison(
        rows=(
            PullbackReplayRow(stamp=STAMP, baseline=first, without_pullback=first),
            PullbackReplayRow(stamp=later, baseline=later_baseline, without_pullback=second),
        ),
        baseline=_summarize_arm((first, later_baseline)),
        without_pullback=_summarize_arm((first, second)),
        added_only=_by_direction((second,) if added_only else ()),
        changed_decision_count=int(added_only),
        added_directional_count=int(added_only),
        costs=COSTS,
    )


@pytest.mark.parametrize(("direction", "sign"), [("long", 1), ("short", -1)])
def test_reprice_replaces_proxy_with_signed_mark_funding_on_both_axes(
    tmp_path: Path, direction: Literal["long", "short"], sign: int
) -> None:
    path = tmp_path / "funding.json"
    at_expiry = wire(168, "0.9")
    at_expiry["fundingTime"] -= 2468
    path.write_text(
        json.dumps(
            [
                at_expiry,
                wire(16, "-0.04", "50"),
                wire(0, "0.8"),
                wire(8, "0.01", "150"),
                *(wire(hour) for hour in range(24, 168, 8)),
            ]
        ),
        encoding="utf-8",
    )
    comparison = comparison_for(direction)

    funded = reprice_pullback_funding(comparison, load_funding_history(path, "BTCUSDT"))

    assert tuple(funded.baseline) == tuple(funded.without_pullback) == (STAMP,)
    row = funded.without_pullback[STAMP]
    fixed, stopped = row.fixed_168h, row.stop_or_168h
    assert fixed.funding_return == sign * Decimal("-0.005")
    assert fixed.net_return == -Decimal("0.008") - sign * Decimal("-0.005")
    assert stopped.funding_return == sign * Decimal("0.015")
    assert stopped.net_return == -Decimal("0.108") - sign * Decimal("0.015")
    assert tuple(item.observed_at for item in fixed.settlements) == tuple(
        STAMP + hour * HOUR + timedelta(milliseconds=1234) for hour in range(8, 168, 8)
    )
    assert stopped.settlements == fixed.settlements[:1]
    assert comparison.baseline.fixed_168h.mean_net_return == Decimal("-0.092")


def test_added_only_stamp_needs_own_coverage_without_dropping_selected_trade(
    tmp_path: Path,
) -> None:
    path = tmp_path / "funding.json"
    path.write_text(json.dumps([wire(hour) for hour in range(8, 168, 8)]), encoding="utf-8")
    comparison = comparison_for("long", added_only=True)

    with pytest.raises(FundingReplayError, match="2026-01-08T00:00:00"):
        reprice_pullback_funding(comparison, load_funding_history(path, "BTCUSDT"))


def test_same_bar_stop_excludes_entry_slot_and_reprices_added_only_stamp(tmp_path: Path) -> None:
    path = tmp_path / "funding.json"
    path.write_text(json.dumps([wire(hour, "0.01") for hour in range(0, 169, 8)]), encoding="utf-8")
    comparison = comparison_for("long", stop_hour=0, added_only=True)

    funded = reprice_pullback_funding(comparison, load_funding_history(path, "BTCUSDT"))

    assert funded.baseline[STAMP].stop_or_168h.settlements == ()
    assert funded.baseline[STAMP].stop_or_168h.net_return == Decimal("-0.108")
    assert tuple(funded.without_pullback) == (STAMP, STAMP + HOUR)
    added = funded.without_pullback[STAMP + HOUR]
    assert added.fixed_168h == added.stop_or_168h
    assert added.stop_or_168h.funding_return == Decimal("0.21")


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([wire(8), wire(8, "0.01")], "Duplicate"),
        ([wire(9)], "Off-schedule"),
        ([wire(8, mark=None)], "Missing.*mark"),
        ([wire(8, mark="0")], "Invalid.*rate/mark"),
        ([wire(8, "NaN")], "Invalid.*rate/mark"),
        ([{**wire(8), "symbol": "ETHUSDT"}], "Expected BTCUSDT"),
    ],
)
def test_loader_rejects_unusable_settlement_evidence(
    tmp_path: Path, rows: list[WireRow], message: str
) -> None:
    path = tmp_path / "funding.json"
    path.write_text(json.dumps(rows), encoding="utf-8")

    with pytest.raises(FundingReplayError, match=message):
        load_funding_history(path, "BTCUSDT")
