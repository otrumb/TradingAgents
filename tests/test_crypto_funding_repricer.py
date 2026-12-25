import json
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Literal

import pytest

from tests.test_crypto_forecast import STAMP
from tests.test_crypto_watch_funding import HOUR, comparison_for, wire
from tradingagents.dataflows.crypto_funding_repricer import funding_debit
from tradingagents.dataflows.crypto_watch_funding import (
    FundingReplayError,
    load_funding_history,
    reprice_pullback_funding,
)

TICK = timedelta(milliseconds=1)


@pytest.mark.parametrize(("direction", "expected"), [("long", "-0.005"), ("short", "0.005")])
def test_funding_debit_uses_signed_settlement_marks_and_excludes_nominal_boundaries(
    tmp_path: Path, direction: Literal["long", "short"], expected: str
) -> None:
    path = tmp_path / "funding.json"
    expiry = wire(24, "0.9")
    expiry["fundingTime"] -= 2468
    path.write_text(
        json.dumps([wire(0, "0.8"), wire(8, "0.01", "150"), wire(16, "-0.04", "50"), expiry]),
        encoding="utf-8",
    )

    debit = funding_debit(
        load_funding_history(path, "BTCUSDT"),
        start=STAMP,
        exit_close=STAMP + 24 * HOUR - TICK,
        entry_price=Decimal("100"),
        direction=direction,
        stopped=False,
    )

    assert debit == Decimal(expected)


@pytest.mark.parametrize("stopped", [False, True])
def test_funding_debit_rejects_missing_held_slot(tmp_path: Path, stopped: bool) -> None:
    path = tmp_path / "funding.json"
    path.write_text(json.dumps([wire(16, "0.01")]), encoding="utf-8")

    with pytest.raises(FundingReplayError, match="2026-01-01T08:00:00"):
        funding_debit(
            load_funding_history(path, "BTCUSDT"),
            start=STAMP,
            exit_close=STAMP + 17 * HOUR - TICK,
            entry_price=Decimal("100"),
            direction="long",
            stopped=stopped,
        )


@pytest.mark.parametrize("stop_slot_present", [False, True])
def test_funding_debit_does_not_charge_or_require_stop_bar_open(
    tmp_path: Path, stop_slot_present: bool
) -> None:
    path = tmp_path / "funding.json"
    stop = wire(16, "0.9")
    stop["fundingTime"] -= 2468
    rows = [wire(8, "0.01", "150"), stop] if stop_slot_present else [wire(8, "0.01", "150")]
    path.write_text(json.dumps(rows), encoding="utf-8")

    debit = funding_debit(
        load_funding_history(path, "BTCUSDT"),
        start=STAMP,
        exit_close=STAMP + 17 * HOUR - TICK,
        entry_price=Decimal("100"),
        direction="long",
        stopped=True,
    )

    assert debit == Decimal("0.015")


def test_funding_debit_on_entry_bar_stop_needs_no_settlements(tmp_path: Path) -> None:
    path = tmp_path / "funding.json"
    path.write_text("[]", encoding="utf-8")

    debit = funding_debit(
        load_funding_history(path, "BTCUSDT"),
        start=STAMP,
        exit_close=STAMP + HOUR - TICK,
        entry_price=Decimal("100"),
        direction="long",
        stopped=True,
    )

    assert debit == Decimal(0)


def test_pullback_still_requires_fixed_horizon_funding_after_stop(tmp_path: Path) -> None:
    path = tmp_path / "funding.json"
    path.write_text(
        json.dumps([wire(hour) for hour in range(8, 168, 8) if hour != 24]), encoding="utf-8"
    )
    comparison = comparison_for("long", stop_hour=16)

    with pytest.raises(FundingReplayError, match="2026-01-02T00:00:00"):
        reprice_pullback_funding(comparison, load_funding_history(path, "BTCUSDT"))
