import json
import sys
from collections import defaultdict
from dataclasses import asdict
from datetime import timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

import pytest

from tests.test_crypto_watch_archive import archive_path, write_archive
from tests.test_crypto_watch_p43 import (
    CUTOFF,
    END,
    HOUR,
    MS,
    STAMP,
    replay_fixture as replay_fixture,
)
from tests.test_crypto_watch_p52a import _ms, _wire_bar
from tradingagents.dataflows.crypto_p54_regime import Trend, Volatility, _trend, _volatility
from tradingagents.dataflows.crypto_watch_benchmark import Window, _json_value
from tradingagents.dataflows.crypto_watch_benchmark_scoring import COSTS
from tradingagents.dataflows.crypto_watch_models import WatchCandle, WatchSeries, WatchSnapshot
from tradingagents.dataflows.crypto_watch_p43 import PROTOCOL, FrozenSymbol, replay_symbol
from tradingagents.dataflows.crypto_watch_p43_paths import HORIZONS
from tradingagents.dataflows.crypto_watch_p54 import _decision_hours, main
from tradingagents.dataflows.crypto_watch_p55 import main as audit_main


@pytest.mark.parametrize(
    ("close", "fast", "expected"),
    [
        (103, 102, "uptrend"),
        (102, 102, "pullback"),
        (101, 102, "pullback"),
        (97, 98, "downtrend"),
        (98, 98, "recovery"),
        (99, 98, "recovery"),
        (103, 101, "range"),
        (97, 99, "range"),
    ],
)
def test_trend_is_mirrored_and_equality_is_not_trending(
    close: int, fast: int, expected: Trend
) -> None:
    assert _trend(Decimal(close), Decimal(fast), Decimal(100)) == expected


@pytest.mark.parametrize(
    ("current", "expected"),
    [(39, "low"), (41, "normal"), (77, "normal"), (79, "high"), (118, "normal")],
)
def test_rank_uses_inclusive_thirds_and_ties_are_normal(current: int, expected: Volatility) -> None:
    assert _volatility(list(map(Decimal, range(0, 120, 2))), Decimal(current)) == expected


def test_appended_daily_candle_cannot_change_prior_hour_labels() -> None:
    day = timedelta(days=1)
    daily = tuple(
        WatchCandle(
            interval="1d",
            open_time=CUTOFF + i * day,
            close_time=CUTOFF + (i + 1) * day - MS,
            open=Decimal(100),
            close=Decimal(300 if i == 0 else 100),
            low=Decimal(90 if i == -1 else 99),
            high=Decimal(310 if i == 0 else 101),
            volume=Decimal(1),
        )
        for i in range(-75, 1)
    )
    window = Window(CUTOFF - HOUR, CUTOFF + HOUR)
    results = []
    for bars in (daily[:-1], daily):
        cutoff = CUTOFF + 2 * day
        archive = WatchSnapshot(
            asset="BTC",
            symbol="BTCUSDT",
            as_of=cutoff,
            cutoff=cutoff,
            observable_at=cutoff,
            server_time=None,
            series=(
                WatchSeries(interval="1d", candles=bars),
                WatchSeries(interval="4h"),
                WatchSeries(interval="1h"),
            ),
        )
        coverage, _ = _decision_hours(archive, window, {})
        results.append(
            {key: dict(value) for key, value in coverage.items() if key.startswith("joint:")}
        )
    assert (
        results == [{"joint:range/unavailable": {"wait": 1}, "joint:range/high": {"wait": 1}}] * 2
    )


@pytest.fixture
def sources(
    replay_fixture: tuple[WatchSnapshot, FrozenSymbol],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Path, Path]:
    archive, baseline = replay_fixture
    for series in archive.series:
        monthly: defaultdict[str, list[list[str]]] = defaultdict(list)
        for bar in series.candles:
            monthly[bar.open_time.strftime("%Y-%m")].append(_wire_bar(bar))
        for month, rows in monthly.items():
            path = archive_path(tmp_path, series.interval).with_name(
                f"BTCUSDT-{series.interval}-{month}.zip"
            )
            write_archive(path, rows)
    bounds = {"start_inclusive_utc": CUTOFF, "end_exclusive_utc": END}
    costs = COSTS.model_dump(mode="json")
    p4, p43 = tmp_path / "p4.json", tmp_path / "p43.json"
    p4.write_text(
        json.dumps(
            {**bounds, "protocol": "P4.1/P4.2-v1", "costs": costs, "symbols": [baseline]},
            default=_json_value,
        )
    )
    paths = replay_symbol(archive, Window(CUTOFF, END), baseline)
    p43.write_text(
        json.dumps(
            {
                **bounds,
                "protocol": PROTOCOL,
                "proxy_costs": costs,
                "horizons_hours": HORIZONS,
                "symbols": [asdict(paths)],
            },
            default=_json_value,
        )
    )
    funding = tmp_path / "p43a-BTCUSDT-funding-wire.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p54",
            "--p43-json",
            str(p43),
            "--baseline-json",
            str(p4),
            "--archive-root",
            str(tmp_path),
            "--funding-root",
            str(tmp_path),
        ],
    )
    return p4, funding


@pytest.mark.parametrize("first_slot", [8, 16])
def test_cli_keeps_full_proxy_and_matches_exact_only_on_covered_stamps(
    sources: tuple[Path, Path], capsys: pytest.CaptureFixture[str], first_slot: int
) -> None:
    _, funding = sources
    funding.write_text(
        json.dumps(
            [
                {
                    "symbol": "BTCUSDT",
                    "fundingTime": _ms(CUTOFF + hour * HOUR),
                    "fundingRate": "0.01" if hour == 8 else "0",
                    "markPrice": "125",
                }
                for hour in range(first_slot, 161, 8)
            ]
        )
    )

    main()

    btc = json.loads(capsys.readouterr().out)["symbols"]["BTCUSDT"]
    assert btc["funding_wire"]["sha256"] == sha256(funding.read_bytes()).hexdigest()
    cover = btc["coverage"]["all"]
    assert cover["hours"] == 169
    assert cover["consider_long"] == 2 and cover["wait"] == 167
    cell = btc["cohorts"]["long"]["joint:uptrend/unavailable"]
    assert cell["selected_stamps"] == [STAMP.isoformat()]
    assert btc["cohorts"]["short"]["all"]["selected_stamps"] == []
    assert cell["stopped_count"] == 1
    assert Decimal(cell["proxy_full"]["nominal"]["stats"]["expectancy"]) == Decimal("-1.0000875")
    exact = cell["exact_matched"]
    if first_slot == 8:
        assert (exact["covered_stamps"], exact["missing_count"]) == ([STAMP.isoformat()], 0)
        assert Decimal(exact["exact_nominal"]["stats"]["expectancy"]) == Decimal("-1.003")
        assert Decimal(exact["exact_double"]["stats"]["expectancy"]) == Decimal("-1.005")
    else:
        assert (exact["covered_count"], exact["missing_stamps"]) == (0, [STAMP.isoformat()])
        assert exact["exact_nominal"]["stats"]["expectancy"] is None


def test_cli_rejects_original_p4_aggregate_drift(
    sources: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    p4, _ = sources
    data = json.loads(p4.read_bytes())
    data["symbols"][0]["baseline"]["horizons"]["168"]["stopped_count"] = 0
    p4.write_text(json.dumps(data))

    with pytest.raises(SystemExit) as error:
        main()

    captured = capsys.readouterr()
    assert error.value.code == 2
    assert "P4.1 parity mismatch" in captured.err
    assert not captured.out


@pytest.mark.parametrize("has_wire", [True, False])
def test_audit_checks_wire_provenance_even_when_unused_slot_cannot_change_returns(
    sources: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    has_wire: bool,
) -> None:
    _, wire = sources
    if has_wire:
        wire.write_text(
            json.dumps(
                [
                    {
                        "symbol": "BTCUSDT",
                        "fundingTime": _ms(CUTOFF + 192 * HOUR),
                        "fundingRate": "0.01",
                        "markPrice": "125",
                    }
                ]
            )
        )
    main()
    original = capsys.readouterr().out
    p54 = wire.with_name("p54.json")
    p54.write_text(original)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p55",
            "--p54-json",
            str(p54),
            "--p43-json",
            str(wire.with_name("p43.json")),
            "--funding-root",
            str(wire.parent),
        ],
    )

    audit_main()
    verified = json.loads(capsys.readouterr().out)["symbols"]["BTCUSDT"]
    if not has_wire:
        assert verified["funding_wire"] == {
            "sha256": None,
            "loaded_slots": None,
            "provenance": "absent",
        }
        return

    wire.write_bytes(wire.read_bytes().replace(b'"0.01"', b'"0.02"'))
    with pytest.raises(SystemExit) as error:
        audit_main()
    rejected = capsys.readouterr()
    assert error.value.code == 2
    assert "funding wire SHA-256 mismatch" in rejected.err
    assert not rejected.out
    assert verified["funding_wire"]["provenance"] == "verified"

    legacy = json.loads(original)
    del legacy["symbols"]["BTCUSDT"]["funding_wire"]["sha256"]
    p54.write_text(json.dumps(legacy))
    audit_main()
    unpinned = json.loads(capsys.readouterr().out)["symbols"]["BTCUSDT"]
    assert unpinned["funding_wire"] == {
        "sha256": sha256(wire.read_bytes()).hexdigest(),
        "loaded_slots": 1,
        "provenance": "unpinned",
    }
    assert unpinned["cohorts"] == verified["cohorts"]
