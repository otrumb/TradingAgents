from datetime import timedelta
from decimal import Decimal

import pytest

from tests.test_futures_outlook import snapshot
from tradingagents.dataflows.crypto_watch_models import WatchCandle, WatchSeries, WatchSnapshot
from tradingagents.report_prior_levels import observe_prior_levels, render_prior_levels


def _intervening(
    prior: WatchSnapshot, signed_offsets: tuple[int, ...], missing_tail: int = 0
) -> WatchSnapshot:
    reference = prior.series[2].candles[-1]
    bars = []
    for hour, offset in enumerate(signed_offsets, start=1):
        price = Decimal(200 + offset)
        wick = 20 if hour == 1 else 8 if hour == 4 else 1
        bars.append(
            WatchCandle(
                interval="1h",
                open_time=reference.open_time + timedelta(hours=hour),
                close_time=reference.close_time + timedelta(hours=hour),
                open=price,
                close=price,
                high=price + wick,
                low=price - wick,
                volume=Decimal(20),
            )
        )
    cutoff = bars[-1].close_time + timedelta(hours=missing_tail, milliseconds=1)
    return WatchSnapshot(
        asset=prior.asset,
        symbol=prior.symbol,
        cutoff=cutoff,
        as_of=cutoff,
        observable_at=cutoff,
        server_time=None,
        series=(*prior.series[:2], WatchSeries(interval="1h", candles=tuple(bars))),
    )


@pytest.mark.parametrize(
    ("offsets", "level", "sequence", "count", "extreme", "latest", "streak"),
    [
        ((2, 2, 0, 1, 0, 0), 201, "above, latest below: yes", 2, "209 USDT", "below", 2),
        ((-2, -2, 0, -1, 0, 0), 199, "below, latest above: yes", 2, "191 USDT", "above", 2),
        ((2, 1, 1), 201, "above, latest below: no", 1, "202 USDT", "equal to", 0),
        ((1, 0), 201, "above, latest below: no", 0, "n/a", "below", 1),
        ((2,), 201, "above, latest below: no", 1, "n/a", "above", 1),
    ],
)
def test_strict_close_history_uses_latest_side_and_later_candle_extreme(
    offsets: tuple[int, ...],
    level: int,
    sequence: str,
    count: int,
    extreme: str,
    latest: str,
    streak: int,
) -> None:
    prior = snapshot()
    current = _intervening(prior, offsets)
    bars = current.series[2].candles

    report = render_prior_levels(observe_prior_levels(prior, current), "en", bars)

    boundary = "resistance" if level == 201 else "support"
    direction = "above" if level == 201 else "below"
    extreme_label = "highest high" if level == 201 else "lowest low"
    assert (
        f"Closed {sequence}; strict closes {direction}: {count}; "
        f"{extreme_label} after first such close: {extreme}."
    ) in report
    current = next(
        line
        for line in report.splitlines()
        if f"{boundary} {level}" in line and "latest close vs this level" in line
    )
    assert f"latest close vs this level: {latest};" in current
    assert f"consecutive closes on latest strict side: {streak}" in current


def test_strict_history_is_unavailable_for_missing_finalized_hour_at_cutoff() -> None:
    prior = snapshot()
    current = _intervening(prior, (2, 0), missing_tail=1)

    result = observe_prior_levels(prior, current)

    assert result.reason == "non_contiguous_1h_history"
    assert result.resistance is None
