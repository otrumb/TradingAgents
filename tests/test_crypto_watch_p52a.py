import json
import sys
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from tests.test_crypto_p52a_paths import frozen_row
from tests.test_crypto_watch_archive import archive_path, write_archive
from tests.test_crypto_watch_p43 import END, HOUR, MS, STAMP, START, _future
from tradingagents.dataflows.crypto_watch_benchmark import Side, _json_value
from tradingagents.dataflows.crypto_watch_benchmark_scoring import COSTS
from tradingagents.dataflows.crypto_watch_models import EPOCH, WatchCandle, WatchSeries
from tradingagents.dataflows.crypto_watch_p43 import PROTOCOL
from tradingagents.dataflows.crypto_watch_p43_paths import HORIZONS
from tradingagents.dataflows.crypto_watch_p52a import main


def _ms(stamp: datetime) -> int:
    return (stamp - EPOCH) // MS


def _wire_bar(bar: WatchCandle) -> list[str]:
    return [
        str(_ms(bar.open_time)),
        str(bar.open),
        str(bar.high),
        str(bar.low),
        str(bar.close),
        "1",
        str(_ms(bar.close_time)),
        "1",
        "1",
        "0",
        "0",
        "0",
    ]


@pytest.fixture
def sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    flat = dict.fromkeys(range(1, 169), (100, 101, 99, 100))
    paths: tuple[tuple[Side, tuple[WatchCandle, ...]], ...] = (
        ("long", _future(flat | {8: (100, 105, 95, 100)})),
        ("short", _future(flat | {16: (100, 101, 95, 100), 168: (100, 102, 99, 101)})),
        ("long", _future(flat | {1: (100, 115, 99, 100)})),
    )
    rows = []
    candles = []
    for index, (side, bars) in enumerate(paths):
        shift = index * 168 * HOUR
        row = frozen_row(side, WatchSeries(interval="1h", candles=bars))
        data = row.model_dump(mode="python")
        data["stamp"] += shift
        data["start"] += shift
        for key in ("fixed", "stop_or_horizon"):
            for mark in data[key].values():
                mark["exit_bar_close"] += shift
        rows.append(data)
        candles.extend(
            _wire_bar(
                bar.model_copy(
                    update={
                        "open_time": bar.open_time + shift,
                        "close_time": bar.close_time + shift,
                    }
                )
            )
            for bar in bars
        )
    cohorts = {}
    for name in ("combined", "long", "short"):
        stamps = [row["stamp"] for row in rows if name in row["cohorts"]]
        cohorts[name] = {
            "selected_count": len(stamps),
            "selected_stamps": stamps,
            "parity_168h": True,
        }
    source = tmp_path / "paths.json"
    source.write_text(
        json.dumps(
            {
                "protocol": PROTOCOL,
                "start_inclusive_utc": START - HOUR,
                "end_exclusive_utc": END + 336 * HOUR,
                "proxy_costs": COSTS.model_dump(mode="json"),
                "horizons_hours": HORIZONS,
                "symbols": [{"symbol": "BTCUSDT", "cohorts": cohorts, "rows": rows}],
            },
            default=_json_value,
        ),
        encoding="utf-8",
    )
    write_archive(archive_path(tmp_path).with_name("BTCUSDT-1h-2024-05.zip"), candles)
    for interval, hours in (("4h", 4), ("1d", 24)):
        start = datetime(2024, 5, 1, tzinfo=UTC)
        opened, closed = _ms(start), _ms(start + hours * HOUR - MS)
        write_archive(
            archive_path(tmp_path, interval).with_name(f"BTCUSDT-{interval}-2024-05.zip"),
            [[str(opened), "100", "101", "99", "100", "1", str(closed), "1", "1", "0", "0", "0"]],
        )
    funding = tmp_path / "p43a-BTCUSDT-funding-wire.json"
    funding.write_text(
        json.dumps(
            [
                {
                    "symbol": "BTCUSDT",
                    "fundingTime": _ms(START + (168 + hour) * HOUR),
                    "fundingRate": {7: "0.01", 15: "-0.01", 167: "-0.01"}.get(hour, "0"),
                    "markPrice": "150" if hour == 7 else "100",
                }
                for hour in range(7, 168, 8)
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "p52a",
            "--p43-json",
            str(source),
            "--archive-root",
            str(tmp_path),
            "--funding-root",
            str(tmp_path),
        ],
    )
    return source, funding


def test_cli_compares_all_frozen_proxy_rows_and_only_common_exact_rows(
    sources: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    main()

    cohorts = json.loads(capsys.readouterr().out)["symbols"][0]["cohorts"]
    combined = cohorts["combined"]
    proxy, exact = combined["proxy"], combined["common_exact"]
    assert (proxy["count"], exact["count"], combined["exact_missing_count"]) == (3, 2, 1)
    assert exact["stamps"] == [STAMP.isoformat(), (STAMP + 168 * HOUR).isoformat()]
    assert combined["exact_missing_stamps"] == [(STAMP + 336 * HOUR).isoformat()]
    assert (proxy["ambiguous_counts"], exact["ambiguous_counts"]) == ({"1": 1, "2": 0, "3": 0},) * 2
    assert proxy["arms"]["3R_target_first"]["target_count"] == 1
    assert exact["arms"]["3R_target_first"]["target_count"] == 0
    assert Decimal(proxy["arms"]["stop_or_expiry"]["net"]["nominal"]["total"]) == Decimal("-0.0703")
    baseline = exact["arms"]["stop_or_expiry"]["net"]["nominal"]
    assert Decimal(baseline["stats"]["fixed_capital_drawdown"]) == Decimal("0.069")
    assert Decimal(
        cohorts["long"]["common_exact"]["arms"]["stop_or_expiry"]["net"]["nominal"]["total"]
    ) == Decimal("-0.052")
    short_target = cohorts["short"]["common_exact"]["arms"]["1R_target_first"]["net"]
    assert (
        Decimal(short_target["nominal"]["total"]),
        Decimal(short_target["doubled"]["total"]),
    ) == (Decimal("0.063"), Decimal("0.061"))
    paired = exact["arms"]["1R_target_first"]["paired_minus_baseline"]["nominal"]
    assert Decimal(paired["stats"]["expectancy"]) == Decimal("0.09")
    assert Decimal(paired["leave_best_out_expectancy"]) == Decimal("0.08")


def test_cli_missing_funding_is_unavailable_without_dropping_proxy(
    sources: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    sources[1].unlink()

    main()

    combined = json.loads(capsys.readouterr().out)["symbols"][0]["cohorts"]["combined"]
    assert (combined["proxy"]["count"], combined["common_exact"]["count"]) == (3, 0)
    assert combined["common_exact"]["arms"]["stop_or_expiry"]["net"]["nominal"]["total"] is None


@pytest.mark.parametrize("case", ["protocol", "selection", "stop", "expiry", "checksum", "funding"])
def test_cli_rejects_contradictory_artifacts_without_partial_json(
    sources: tuple[Path, Path], capsys: pytest.CaptureFixture[str], case: str
) -> None:
    source, funding = sources
    report = json.loads(source.read_bytes())
    selection = report["symbols"][0]
    row = selection["rows"][0]
    if case == "protocol":
        report["protocol"] = "unknown"
    if case == "selection":
        selection["cohorts"]["combined"]["selected_stamps"].pop()
    if case == "stop":
        row["stop_level"] = "94"
    if case == "expiry":
        row["fixed"]["168"].update(gross="0.5", proxy_net="0.4959")
    if case == "checksum":
        path = archive_path(source.parent).with_name("BTCUSDT-1h-2024-05.zip.CHECKSUM")
        path.write_text(f"{'0' * 64}  BTCUSDT-1h-2024-05.zip\n", encoding="ascii")
    if case == "funding":
        funding.write_text(
            '[{"symbol":"ETHUSDT","fundingTime":0,"fundingRate":"0","markPrice":"100"}]',
            encoding="utf-8",
        )
    source.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        main()

    assert error.value.code == 2
    assert not capsys.readouterr().out
