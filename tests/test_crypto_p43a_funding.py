import json
import sys
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tests.test_crypto_forecast import STAMP
from tests.test_crypto_watch_funding import HOUR, wire
from tradingagents.dataflows.crypto_p43a_funding import main
from tradingagents.dataflows.crypto_watch_benchmark_scoring import COSTS
from tradingagents.dataflows.crypto_watch_p43 import PROTOCOL
from tradingagents.dataflows.crypto_watch_p43_paths import HORIZONS


def _marks(offset: int, gross: Decimal) -> dict[str, dict[str, str | int | bool]]:
    return {
        str(h): {
            "exit_bar_close": (STAMP + (offset + h) * HOUR - timedelta(milliseconds=1)).isoformat(),
            "closed_holding_hours": h,
            "stopped": False,
            "gross": str(gross),
            "proxy_net": str(gross - Decimal("0.002") - Decimal("0.0001") * h / 8),
        }
        for h in HORIZONS
    }


@pytest.fixture
def sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    rows = []
    for offset, direction, raw_gross in (
        (0, "long", "0.4"),
        (168, "long", "0.01"),
        (336, "short", "0.01"),
    ):
        stamp = (STAMP + offset * HOUR).isoformat()
        fixed = _marks(offset, Decimal(raw_gross))
        rows.append(
            {
                "stamp": stamp,
                "start": stamp,
                "entry": "100",
                "direction": direction,
                "cohorts": ["combined", direction],
                "fixed": fixed,
                "stop_or_horizon": {
                    h: dict(fixed["4"], stopped=True) if offset == 0 else mark
                    for h, mark in fixed.items()
                },
            }
        )
    cohorts = {}
    for name in ("combined", "long", "short"):
        stamps = [row["stamp"] for row in rows if name in row["cohorts"]]
        cohorts[name] = {
            "selected_count": len(stamps),
            "selected_stamps": stamps,
            "parity_168h": True,
        }
    report = {
        "protocol": PROTOCOL,
        "start_inclusive_utc": STAMP.isoformat(),
        "end_exclusive_utc": (STAMP + 504 * HOUR).isoformat(),
        "horizons_hours": HORIZONS,
        "proxy_costs": COSTS.model_dump(mode="json"),
        "symbols": [{"symbol": "BTCUSDT", "rows": rows, "cohorts": cohorts}],
    }
    source = tmp_path / "p43.json"
    funding = tmp_path / "p43a-BTCUSDT-funding-wire.json"
    source.write_text(json.dumps(report), encoding="utf-8")
    funding.write_text(
        json.dumps([wire(176, "0.01", "150"), wire(344, "0.01", "150")]), encoding="utf-8"
    )
    monkeypatch.setattr(
        sys, "argv", ["p43a", "--p43-json", str(source), "--funding-root", str(tmp_path)]
    )
    return source, funding


def test_mixed_coverage_keeps_four_arms_on_same_frozen_rows(
    sources: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    main()

    result = json.loads(capsys.readouterr().out)
    comparison = result.pop("p43a_exact_funding")["symbols"][0]["cohorts"]
    assert result == json.loads(sources[0].read_bytes())
    combined = comparison["combined"]["fixed"]["12"]
    assert (combined["selected_count"], combined["covered_count"], combined["missing_count"]) == (
        3,
        2,
        1,
    )
    assert combined["missing_stamps"] == [STAMP.isoformat()]
    assert combined["covered_stamps"] == [(STAMP + h * HOUR).isoformat() for h in (168, 336)]
    assert {name: Decimal(stats["expectancy"]) for name, stats in combined["arms"].items()} == {
        "zero": Decimal("0.01"),
        "proxy": Decimal("0.00785"),
        "exact_nominal": Decimal("0.008"),
        "exact_double": Decimal("0.006"),
    }
    for name, nominal, double in (("long", "-0.007", "-0.009"), ("short", "0.023", "0.021")):
        arms = comparison[name]["fixed"]["12"]["arms"]
        assert Decimal(arms["exact_nominal"]["expectancy"]) == Decimal(nominal)
        assert Decimal(arms["exact_double"]["expectancy"]) == Decimal(double)
    stop = comparison["combined"]["stop_or_horizon"]["12"]
    assert stop["covered_count"] == 3 and stop["missing_count"] == 0
    assert all(
        stats["expectancy"] is None
        for stats in comparison["combined"]["fixed"]["24"]["arms"].values()
    )


def test_other_symbol_wire_rejected_without_partial_output(
    sources: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    sources[1].write_text(json.dumps([dict(wire(176), symbol="ETHUSDT")]), encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert "Expected BTCUSDT, got ETHUSDT" in output.err
