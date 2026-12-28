import json
import sys
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tests.test_crypto_forecast import STAMP
from tests.test_crypto_watch_funding import HOUR, wire
from tradingagents.dataflows.crypto_p43a_funding import main
from tradingagents.dataflows.crypto_watch_benchmark import DECISION_OFFSET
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
        start = STAMP + offset * HOUR
        stamp = (start - HOUR + DECISION_OFFSET).isoformat()
        fixed = _marks(offset, Decimal(raw_gross))
        rows.append(
            {
                "stamp": stamp,
                "start": start.isoformat(),
                "entry": "100",
                "direction": direction,
                "cohorts": ["combined", direction],
                "stop_hour": 4 if offset == 0 else None,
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
        "start_inclusive_utc": (STAMP - HOUR).isoformat(),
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
    symbol = result.pop("p43a_exact_funding")["symbols"][0]
    comparison = symbol["cohorts"]
    assert result == json.loads(sources[0].read_bytes())
    combined = comparison["combined"]["fixed"]["12"]
    assert (combined["selected_count"], combined["covered_count"], combined["missing_count"]) == (
        3,
        2,
        1,
    )
    assert combined["missing_stamps"] == [(STAMP - HOUR + DECISION_OFFSET).isoformat()]
    assert combined["covered_stamps"] == [
        (STAMP + (h - 1) * HOUR + DECISION_OFFSET).isoformat() for h in (168, 336)
    ]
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
    common = symbol["common_sample"]["combined"]
    assert common["covered_stamps"] == []
    assert common["missing_stamps"] == [row["stamp"] for row in result["symbols"][0]["rows"]]
    empty = common["paired_stop_minus_fixed"]["12"]["exact_nominal"]
    assert empty["stats"]["expectancy"] is None
    assert empty["leave_best_out_expectancy"] is None


def test_common_sample_pairs_different_returns_on_identical_stamps(
    sources: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    report = json.loads(sources[0].read_bytes())
    rows = report["symbols"][0]["rows"]
    row = rows[1]
    row["stop_hour"] = 9
    stopped = {
        "exit_bar_close": (STAMP + 177 * HOUR - timedelta(milliseconds=1)).isoformat(),
        "closed_holding_hours": 9,
        "stopped": True,
        "gross": "0.04",
        "proxy_net": "0.0378875",
    }
    row["stop_or_horizon"].update({str(h): stopped for h in HORIZONS if h >= 9})
    sources[0].write_text(json.dumps(report), encoding="utf-8")
    slots = [wire(h, "0.01" if h == 176 else "0", "150") for h in range(176, 504, 8)]
    sources[1].write_text(json.dumps(slots), encoding="utf-8")

    main()

    symbol = json.loads(capsys.readouterr().out)["p43a_exact_funding"]["symbols"][0]
    common = symbol["common_sample"]["combined"]
    assert (common["selected_count"], common["covered_count"], common["missing_count"]) == (3, 2, 1)
    assert common["covered_stamps"] == [item["stamp"] for item in rows[1:]]
    assert common["missing_stamps"] == [rows[0]["stamp"]]
    assert common["fixed"]["4"]["zero"]["expectancy"] == "0.01"
    assert common["stop_or_horizon"]["12"]["zero"]["expectancy"] == "0.025"
    assert symbol["cohorts"]["combined"]["stop_or_horizon"]["12"]["covered_count"] == 3
    paired = common["paired_stop_minus_fixed"]["12"]
    assert {arm: Decimal(result["stats"]["expectancy"]) for arm, result in paired.items()} == {
        "zero": Decimal("0.015"),
        "proxy": Decimal("0.01501875"),
        "exact_nominal": Decimal("0.0225"),
        "exact_double": Decimal("0.0225"),
    }
    assert all(Decimal(result["leave_best_out_expectancy"]) == 0 for result in paired.values())
    long = symbol["common_sample"]["long"]
    assert long["covered_stamps"] == [row["stamp"]]
    assert long["paired_stop_minus_fixed"]["12"]["zero"]["leave_best_out_expectancy"] is None


@pytest.mark.parametrize(
    "corruption", ["late_return", "late_stop", "lost_stop", "proxy", "overlap", "clock"]
)
def test_contradictory_lifecycle_evidence_rejected_without_partial_output(
    sources: tuple[Path, Path], capsys: pytest.CaptureFixture[str], corruption: str
) -> None:
    report = json.loads(sources[0].read_bytes())
    symbol = report["symbols"][0]
    row = symbol["rows"][0]
    match corruption:
        case "late_return":
            row["stop_or_horizon"]["168"].update(gross="0.5", proxy_net="0.49795")
        case "late_stop":
            row["stop_or_horizon"]["168"] = dict(row["fixed"]["8"], stopped=True)
        case "lost_stop":
            row["stop_or_horizon"]["168"] = row["fixed"]["168"]
        case "proxy":
            row["fixed"]["168"]["proxy_net"] = "0.5"
        case "overlap":
            second = symbol["rows"][1]
            old_stamp = second["stamp"]
            start = STAMP + 167 * HOUR
            second.update(
                start=start.isoformat(), stamp=(start - HOUR + DECISION_OFFSET).isoformat()
            )
            second["fixed"] = second["stop_or_horizon"] = _marks(167, Decimal("0.01"))
            for cohort in symbol["cohorts"].values():
                cohort["selected_stamps"] = [
                    second["stamp"] if stamp == old_stamp else stamp
                    for stamp in cohort["selected_stamps"]
                ]
        case "clock":
            old_stamp = row["stamp"]
            row["stamp"] = (STAMP - HOUR + 2 * DECISION_OFFSET).isoformat()
            for cohort in symbol["cohorts"].values():
                cohort["selected_stamps"] = [
                    row["stamp"] if stamp == old_stamp else stamp
                    for stamp in cohort["selected_stamps"]
                ]
    sources[0].write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 2
    assert not capsys.readouterr().out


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
