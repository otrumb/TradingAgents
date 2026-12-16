import csv
import hashlib
import io
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

import pytest
from pydantic import ValidationError

from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_watch_archive import load_watch_archive
from tradingagents.dataflows.crypto_watch_models import WatchSnapshot

START = datetime(2024, 1, 1, tzinfo=UTC)
OPEN_MS = 1704067200000
HEADER = (
    "open_time,open,high,low,close,volume,close_time,quote_volume,count,"
    "taker_buy_volume,taker_buy_quote_volume,ignore\n"
)


def rows_for(hours: int) -> list[list[str]]:
    return [
        [
            str(OPEN_MS + index * hours * 3600000),
            "100.12345678901234567890123456789",
            "102",
            "99",
            "101",
            "12.3400",
            str(OPEN_MS + (index + 1) * hours * 3600000 - 1),
            "1234",
            "5",
            "6",
            "600",
            "0",
        ]
        for index in range(2)
    ]


def write_archive(path: Path, rows: list[list[str]], member: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = io.StringIO(newline="")
    csv.writer(text).writerows(rows)
    with ZipFile(path, "w") as archive:
        archive.writestr(member or path.with_suffix(".csv").name, text.getvalue())
    path.with_suffix(".zip.CHECKSUM").write_text(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n", encoding="ascii"
    )


def archive_path(root: Path, interval: str = "1h") -> Path:
    return root / "monthly" / "klines" / "BTCUSDT" / interval / f"BTCUSDT-{interval}-2024-01.zip"


@pytest.fixture
def mirror(tmp_path: Path) -> Path:
    for interval, hours in (("1d", 24), ("4h", 4), ("1h", 1)):
        write_archive(archive_path(tmp_path, interval), rows_for(hours))
    return tmp_path


@pytest.mark.parametrize("asset", ["BTC", "ETH"])
@pytest.mark.parametrize("frequency,period", [("daily", "2024-01-01"), ("monthly", "2024-01")])
@pytest.mark.parametrize("header", [False, True])
def test_load_official_layout_exact_decimals_and_historical_scope(
    tmp_path: Path, asset: str, frequency: str, period: str, header: bool
) -> None:
    for interval, hours in (("1d", 24), ("4h", 4), ("1h", 1)):
        path = (
            tmp_path
            / frequency
            / "klines"
            / f"{asset}USDT"
            / interval
            / f"{asset}USDT-{interval}-{period}.zip"
        )
        rows = rows_for(hours)[:1]
        if header:
            rows.insert(0, next(csv.reader(io.StringIO(HEADER))))
        write_archive(path, rows)
    cutoff = START + timedelta(days=1, hours=7)

    snapshot = load_watch_archive(tmp_path, asset, cutoff)

    assert isinstance(snapshot, WatchSnapshot)
    assert snapshot.asset == asset and snapshot.symbol == f"{asset}USDT"
    assert snapshot.cutoff == snapshot.as_of == snapshot.observable_at == cutoff
    assert snapshot.server_time is snapshot.clock_failure is None
    assert tuple(s.interval for s in snapshot.series) == ("1d", "4h", "1h")
    for series in snapshot.series:
        (candle,) = series.candles
        assert candle.open_time == START
        assert candle.open == Decimal("100.12345678901234567890123456789")
        assert candle.volume == Decimal("12.3400")


@pytest.mark.parametrize("microseconds,count", [(0, 0), (1, 1), (1000, 1)])
def test_cutoff_excludes_equal_close_and_unfinished_bars(
    mirror: Path, microseconds: int, count: int
) -> None:
    cutoff = START + timedelta(hours=1, milliseconds=-1, microseconds=microseconds)

    snapshot = load_watch_archive(mirror, "BTC", cutoff)

    assert tuple(len(s.candles) for s in snapshot.series) == (0, 0, count)


@pytest.mark.parametrize(
    "column,value",
    [
        (0, "1704067200000.1"),
        (0, "1704067200"),
        (0, "1704067200000000"),
        (0, "NaN"),
        (0, "-1"),
        (0, "1704067200001"),
        (6, "1704070799998"),
        (1, "NaN"),
        (1, "Infinity"),
        (2, "100"),
        (5, "-1"),
        (8, "1.5"),
        (7, "NaN"),
        (11, "bad"),
    ],
)
def test_rejects_invalid_csv_clocks_and_candles_even_beyond_cutoff(
    mirror: Path, column: int, value: str
) -> None:
    rows = rows_for(1)
    rows[0][column] = value
    write_archive(archive_path(mirror), rows)

    with pytest.raises((ContextContractError, ValidationError)):
        load_watch_archive(mirror, "BTC", START)


@pytest.mark.parametrize("kind", ["missing", "mismatch", "identity", "malformed"])
def test_checksum_required_and_verified_before_zip_read(mirror: Path, kind: str) -> None:
    path = archive_path(mirror)
    sidecar = path.with_suffix(".zip.CHECKSUM")
    path.write_bytes(b"not a ZIP: checksum failure must precede ZIP parsing")
    payloads = {
        "mismatch": f"{'0' * 64}  {path.name}",
        "identity": f"{'0' * 64}  ETHUSDT-1h-2024-01.zip",
        "malformed": f"xyz  {path.name}",
    }
    if kind == "missing":
        sidecar.unlink()
    else:
        sidecar.write_text(payloads[kind], encoding="ascii")

    with pytest.raises((ContextContractError, FileNotFoundError)):
        load_watch_archive(mirror, "BTC", START)


@pytest.mark.parametrize(
    "member",
    [
        "ETHUSDT-1h-2024-01.csv",
        "BTCUSDT-4h-2024-01.csv",
        "BTCUSDT-1h-2024-02.csv",
        "nested/BTCUSDT-1h-2024-01.csv",
    ],
)
def test_rejects_wrong_member_identity(mirror: Path, member: str) -> None:
    write_archive(archive_path(mirror), rows_for(1), member)
    with pytest.raises(ContextContractError, match="member identity"):
        load_watch_archive(mirror, "BTC", START)


@pytest.mark.parametrize("kind", ["duplicate", "gap", "reverse", "columns", "header", "empty"])
def test_rejects_broken_csv_history(mirror: Path, kind: str) -> None:
    rows = rows_for(1)
    variants = {
        "duplicate": [rows[0], rows[0]],
        "gap": [
            rows[0],
            [str(int(v) + 3600000) if i in (0, 6) else v for i, v in enumerate(rows[1])],
        ],
        "reverse": rows[::-1],
        "columns": [rows[0][:-1]],
        "header": [["wrong"] * 12, *rows],
        "empty": [],
    }
    write_archive(archive_path(mirror), variants[kind])
    with pytest.raises(ContextContractError):
        load_watch_archive(mirror, "BTC", START)


@pytest.mark.parametrize("kind", ["overlap", "gap", "period", "filename", "extra_member"])
def test_rejects_cross_archive_history_and_identity(mirror: Path, kind: str) -> None:
    path = archive_path(mirror)
    if kind in ("overlap", "gap"):
        daily = mirror / "daily/klines/BTCUSDT/1h/BTCUSDT-1h-2024-01-01.zip"
        rows = rows_for(1)[:1]
        if kind == "gap":
            rows[0][0] = str(OPEN_MS + 4 * 3600000)
            rows[0][6] = str(OPEN_MS + 5 * 3600000 - 1)
        write_archive(daily, rows)
    elif kind in ("period", "filename"):
        path.unlink()
        name = "BTCUSDT-1h-2024-02.zip" if kind == "period" else "ETHUSDT-1h-2024-01.zip"
        write_archive(path.with_name(name), rows_for(1))
    else:
        with ZipFile(path, "a") as archive:
            archive.writestr("extra.csv", "")
        path.with_suffix(".zip.CHECKSUM").write_text(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}", encoding="ascii"
        )
    with pytest.raises(ContextContractError):
        load_watch_archive(mirror, "BTC", START)


def test_merges_contiguous_files_without_truncating_history(mirror: Path) -> None:
    path = archive_path(mirror)
    rows = rows_for(1)
    write_archive(path, rows[:1])
    daily = mirror / "daily/klines/BTCUSDT/1h/BTCUSDT-1h-2024-01-01.zip"
    write_archive(daily, rows[1:])

    snapshot = load_watch_archive(mirror, "BTC", START + timedelta(days=3))

    assert tuple(c.open_time for c in snapshot.series[2].candles) == (
        START,
        START + timedelta(hours=1),
    )


def test_rejects_missing_timeframe(mirror: Path) -> None:
    archive_path(mirror).unlink()
    with pytest.raises(ContextContractError, match="missing interval"):
        load_watch_archive(mirror, "BTC", START)


def test_rejects_naive_cutoff(mirror: Path) -> None:
    with pytest.raises(ContextContractError, match="aware cutoff"):
        load_watch_archive(mirror, "BTC", START.replace(tzinfo=None))


def test_rejects_unsupported_asset(mirror: Path) -> None:
    with pytest.raises(ContextContractError, match="archive asset"):
        load_watch_archive(mirror, "SOL", START)
