import json
import sys
from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path

import pytest

from tradingagents.dataflows.crypto_p43a_funding_input import Exit
from tradingagents.dataflows.crypto_p52a_paths import FrozenRow
from tradingagents.dataflows.crypto_p54_regime import Regime
from tradingagents.dataflows.crypto_watch_benchmark import DECISION_OFFSET, _json_value
from tradingagents.dataflows.crypto_watch_benchmark_scoring import COSTS, HOUR
from tradingagents.dataflows.crypto_watch_p43 import PROTOCOL
from tradingagents.dataflows.crypto_watch_p43_paths import HORIZONS, PathMarks
from tradingagents.dataflows.crypto_watch_p54 import _Labeled, _performance
from tradingagents.dataflows.crypto_watch_p55 import main


def _mark(start: datetime, hours: int, gross: str, *, stopped: bool = False) -> Exit:
    return Exit(
        exit_bar_close=start + hours * HOUR - timedelta(milliseconds=1),
        closed_holding_hours=hours,
        stopped=stopped,
        gross=Decimal(gross),
        proxy_net=Decimal(gross) - Decimal("0.002") - Decimal("0.0001") * hours / 8,
    )


@pytest.fixture
def audit_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    starts = tuple(datetime(2026, 1, day, tzinfo=UTC) for day in (1, 8, 15))
    rows = []
    regime = Regime()
    for start, stop, gross in zip(starts, (4, 10, None), ("0.4", "0.04", "-0.01"), strict=True):
        stamp = start - HOUR + DECISION_OFFSET
        fixed = {str(h): _mark(start, h, gross) for h in HORIZONS}
        active = {
            str(h): _mark(start, stop, gross, stopped=True)
            if stop is not None and h >= stop
            else fixed[str(h)]
            for h in HORIZONS
        }
        row = FrozenRow(
            stamp=stamp,
            start=start,
            entry=Decimal(100),
            direction="long",
            cohorts=("combined", "long"),
            stop_hour=stop,
            fixed=fixed,
            stop_or_horizon=active,
            stop_level=Decimal(90),
        )
        path = PathMarks(
            stamp,
            start,
            row.entry,
            "long",
            row.stop_level,
            stop,
            None,
            dict.fromkeys((1, 2, 3), "not_reached"),
            {},
            {},
        )
        rows.append(_Labeled(regime, row, path))

    p43, p54 = tmp_path / "p43.json", tmp_path / "p54.json"
    bounds = {"start_inclusive_utc": starts[0] - HOUR, "end_exclusive_utc": starts[-1] + 168 * HOUR}
    costs = COSTS.model_dump(mode="json")
    cohorts = {"combined": rows, "long": rows, "short": []}
    frozen = {
        **bounds,
        "protocol": PROTOCOL,
        "proxy_costs": costs,
        "horizons_hours": HORIZONS,
        "symbols": [
            {
                "symbol": "BTCUSDT",
                "rows": [item.row.model_dump() for item in rows],
                "cohorts": {
                    name: {
                        "selected_count": len(members),
                        "parity_168h": True,
                        "selected_stamps": [item.row.stamp for item in members],
                    }
                    for name, members in cohorts.items()
                },
            }
        ],
    }
    p43.write_text(json.dumps(frozen, default=_json_value), encoding="utf-16")
    exact = {
        rows[0].row.stamp: (Decimal("0.398"), Decimal("0.396")),
        rows[1].row.stamp: (Decimal("0.023"), Decimal("0.021")),
    }
    p54.write_text(
        json.dumps(
            {
                **bounds,
                "protocol": "P5.4-daily-regime-v1",
                "proxy_costs": costs,
                "sources": {"p43_sha256": sha256(p43.read_bytes()).hexdigest()},
                "symbols": {
                    "BTCUSDT": {
                        "funding_wire": {"loaded_slots": 1},
                        "coverage": {group: {"hours": 1} for group in regime.groups()},
                        "cohorts": {
                            name: {group: _performance(members, exact) for group in regime.groups()}
                            for name, members in cohorts.items()
                        },
                    }
                },
            },
            default=_json_value,
        ),
        encoding="utf-16",
    )
    wire = tmp_path / "p43a-BTCUSDT-funding-wire.json"
    wire.write_text(
        json.dumps(
            [
                {
                    "symbol": "BTCUSDT",
                    "fundingTime": int((starts[1] + 8 * HOUR).timestamp()) * 1000,
                    "fundingRate": "0.01",
                    "markPrice": "150",
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["p55", "--p54-json", str(p54), "--p43-json", str(p43), "--funding-root", str(tmp_path)],
    )
    return p43, p54


def test_cli_separates_missing_from_no_held_slots_and_decomposes_matched_expectancy(
    audit_sources: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    with localcontext() as context:
        context.prec = 5
        main()

    btc = json.loads(capsys.readouterr().out)["symbols"]["BTCUSDT"]["cohorts"]
    report = btc["combined"]["all"]["window"]
    assert report["covered_stamps"] == ["2025-12-31T23:00:09+00:00", "2026-01-07T23:00:09+00:00"]
    assert report["missing_stamps"] == ["2026-01-14T23:00:09+00:00"]
    assert report["coverage_ratio"] == "0.6666666666666666666666666667"
    assert report["no_held_settlement_count"] == 1
    assert report["covered_with_held_settlements_count"] == report["covered_settlement_count"] == 1
    for name, fee in (("nominal", Decimal(0)), ("double", Decimal("0.002"))):
        cost = report["costs"][name]
        assert Decimal(cost["selection_effect"]) == Decimal("0.0773375")
        assert Decimal(cost["funding_effect"]) == Decimal("-0.0074125")
        assert Decimal(cost["full_proxy"]["median"]) == Decimal("0.037875") - fee
        assert (
            Decimal(cost["missing_proxy"]["net"]["stats"]["expectancy"]) == Decimal("-0.0141") - fee
        )
        assert Decimal(cost["exact"]["median"]) == Decimal("0.2105") - fee
        assert Decimal(cost["exact"]["net"]["leave_best_out_expectancy"]) == Decimal("0.023") - fee
        assert Decimal(cost["exact"]["leave_worst_out_expectancy"]) == Decimal("0.398") - fee


def test_year_uses_frozen_decision_not_january_entry_or_exit(
    audit_sources: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    main()

    cohorts = json.loads(capsys.readouterr().out)["symbols"]["BTCUSDT"]["cohorts"]
    long = cohorts["long"]["joint:unavailable/unavailable"]["by_utc_decision_year"]
    assert long["2025"]["selected_stamps"] == ["2025-12-31T23:00:09+00:00"]
    assert long["2026"]["selected_count"] == 2
    single = long["2025"]["costs"]["nominal"]["exact"]
    empty = cohorts["short"]["all"]["window"]["costs"]["nominal"]["exact"]
    for arm, count in ((single, 1), (empty, 0)):
        assert arm["net"]["count"] == count
        assert (
            arm["median"]
            is arm["net"]["leave_best_out_expectancy"]
            is arm["leave_worst_out_expectancy"]
            is None
        )


@pytest.mark.parametrize("drift", ["source", "group", "partition", "double"])
def test_cli_rejects_wrong_frozen_lineage_or_parity_without_output(
    audit_sources: tuple[Path, Path], capsys: pytest.CaptureFixture[str], drift: str
) -> None:
    _, p54 = audit_sources
    report = json.loads(p54.read_bytes())
    cells = report["symbols"]["BTCUSDT"]["cohorts"]["long"]
    match drift:
        case "source":
            report["sources"]["p43_sha256"] = "0" * 64
        case "group":
            cells["trend:unavailable"]["selected_stamps"].reverse()
        case "partition":
            cells["all"]["exact_matched"]["covered_stamps"].reverse()
        case "double":
            cells["all"]["exact_matched"]["exact_double"]["stats"]["expectancy"] = "0"
    p54.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 2
    assert not capsys.readouterr().out
