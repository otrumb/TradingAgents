import json
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest

from tradingagents.dataflows.crypto_eth_c_preflight import (
    EvidenceStatus,
    HoldoutEvidenceError,
    preflight,
)
from tradingagents.dataflows.crypto_watch_benchmark import Window
from tradingagents.dataflows.crypto_watch_models import EPOCH, INTERVALS, Interval

_HOUR = timedelta(hours=1)
_DAY = timedelta(days=1)
_MS = timedelta(milliseconds=1)
_DAY_OPEN = datetime(2025, 4, 1, tzinfo=UTC)
_WINDOW = Window(_DAY_OPEN + 2 * _HOUR, _DAY_OPEN + 32 * _HOUR)
_SLOT = _DAY_OPEN + 8 * _HOUR
_WIRE = "p43a-ETHUSDT-funding-wire.json"
_BOUNDS: dict[Interval, tuple[datetime, timedelta]] = {
    "1d": (_DAY_OPEN - 100 * _DAY, _DAY),
    "4h": (_DAY_OPEN - 1600 * _HOUR, 4 * _HOUR),
    "1h": (_WINDOW.start - 100 * _HOUR, _HOUR),
}


def _row(opened: datetime, duration: timedelta) -> str:
    stamp = (opened - EPOCH) // _MS
    close = stamp + duration // _MS - 1
    return f"{stamp},100,110,90,101,10,{close},1000,5,5,500,0\n"


def _write_zip(path: Path, csv: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(path, "w") as archive:
        archive.writestr(path.stem + ".csv", csv)
    path.with_suffix(".zip.CHECKSUM").write_text(
        f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n", encoding="ascii"
    )


def _settlement(stamp: datetime) -> dict[str, str | int]:
    return {
        "symbol": "ETHUSDT",
        "fundingTime": (stamp - EPOCH) // _MS,
        "fundingRate": "-0.0001",
        "markPrice": "123.50",
    }


def _seed(root: Path, *, omit: datetime | None = None, interval: Interval = "1d") -> None:
    groups: defaultdict[Path, list[str]] = defaultdict(list)
    for frame, (opened, duration) in _BOUNDS.items():
        while opened <= _WINDOW.end:
            if frame != interval or opened != omit:
                daily = frame == "1h" and opened.date() == _DAY_OPEN.date()
                layout = "daily" if daily else "monthly"
                period = opened.strftime("%Y-%m-%d" if daily else "%Y-%m")
                path = Path(layout, "klines", "ETHUSDT", frame, f"ETHUSDT-{frame}-{period}.zip")
                groups[path].append(_row(opened, duration))
            opened += duration
    for relative, rows in groups.items():
        _write_zip(root / relative, "".join(rows))
    (root / _WIRE).write_text(
        json.dumps([_settlement(_SLOT + _MS), _settlement(_WINDOW.end - _MS)]),
        encoding="ascii",
    )


@pytest.mark.parametrize(
    ("now", "status"),
    [(_WINDOW.end - _MS, "too_early"), (_WINDOW.end.replace(tzinfo=None), "invalid_clock")],
)
def test_clock_rejects_before_any_path_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, now: datetime, status: EvidenceStatus
) -> None:
    def forbidden(*_args: Path, **_kwargs: bool) -> None:
        pytest.fail("Preflight touched a path before checking its clock")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", forbidden)
        patch.setattr(Path, "open", forbidden)
        with pytest.raises(HoldoutEvidenceError) as result:
            preflight(tmp_path, tmp_path, _WINDOW, now)

    assert result.value.status == status


def test_preflight_freezes_aligned_candles_sparse_funding_and_source_hashes(tmp_path: Path) -> None:
    _seed(tmp_path)
    (tmp_path / "monthly/klines/ETHUSDT/1h/ETHUSDT-1h-2025-05.zip").write_bytes(b"future")
    expected = {
        path: sha256(path.read_bytes()).hexdigest()
        for path in tmp_path.rglob("*")
        if path.is_file() and path.name != "ETHUSDT-1h-2025-05.zip"
    }

    result = preflight(tmp_path, tmp_path, _WINDOW, _WINDOW.end)

    assert result.archive.symbol == "ETHUSDT"
    assert result.archive.cutoff == _WINDOW.end
    for series, interval, count in zip(
        result.archive.series, INTERVALS, (101, 408, 130), strict=True
    ):
        first, duration = _BOUNDS[interval]
        assert series.interval == interval
        assert tuple(candle.open_time for candle in series.candles) == tuple(
            first + i * duration for i in range(count)
        )
        assert series.candles[-1].close_time < _WINDOW.end
    assert tuple(result.funding.by_slot) == (_SLOT,)
    settlement = result.funding.by_slot[_SLOT]
    assert (settlement.observed_at, settlement.rate, settlement.mark_price) == (
        _SLOT + _MS,
        Decimal("-0.0001"),
        Decimal("123.50"),
    )
    assert {file.path: file.sha256 for file in result.files} == expected
    assert len(result.files) == len(expected)


@pytest.mark.parametrize(
    ("interval", "omitted"),
    [("1d", _DAY_OPEN - 100 * _DAY), ("4h", _DAY_OPEN - 1600 * _HOUR), ("1h", _WINDOW.start)],
)
def test_preflight_rejects_missing_warmup_or_in_window_bar(
    tmp_path: Path, interval: Interval, omitted: datetime
) -> None:
    _seed(tmp_path, interval=interval, omit=omitted)

    with pytest.raises(HoldoutEvidenceError) as result:
        preflight(tmp_path, tmp_path, _WINDOW, _WINDOW.end)

    assert result.value.status == "archive_missing"
    assert omitted.isoformat() in str(result.value)


@pytest.mark.parametrize("damage", ["duplicate", "checksum", "missing_checksum"])
def test_preflight_rejects_unverifiable_archives(tmp_path: Path, damage: str) -> None:
    _seed(tmp_path)
    daily = tmp_path / "daily/klines/ETHUSDT/1h/ETHUSDT-1h-2025-04-01.zip"
    checksum = daily.with_suffix(".zip.CHECKSUM")
    if damage == "duplicate":
        monthly = tmp_path / "monthly/klines/ETHUSDT/1h/ETHUSDT-1h-2025-04.zip"
        _write_zip(monthly, _row(_DAY_OPEN, _HOUR))
    if damage == "checksum":
        checksum.write_text(f"{'0' * 64} {daily.name}\n", encoding="ascii")
    if damage == "missing_checksum":
        checksum.unlink()

    with pytest.raises(HoldoutEvidenceError) as result:
        preflight(tmp_path, tmp_path, _WINDOW, _WINDOW.end)

    assert result.value.status == (
        "archive_missing" if damage == "missing_checksum" else "archive_invalid"
    )


@pytest.mark.parametrize(
    ("wire", "status"),
    [
        (None, "funding_missing"),
        ([], "funding_missing"),
        ([_settlement(_WINDOW.end)], "funding_missing"),
        ([{**_settlement(_SLOT), "symbol": "BTCUSDT"}], "funding_invalid"),
        ([{**_settlement(_SLOT), "fundingRate": "NaN"}], "funding_invalid"),
        ([{**_settlement(_SLOT), "markPrice": None}], "funding_invalid"),
        ([_settlement(_SLOT + _HOUR)], "funding_invalid"),
        ([_settlement(_SLOT), _settlement(_SLOT + _MS)], "funding_invalid"),
    ],
)
def test_preflight_distinguishes_missing_funding_from_invalid_wire(
    tmp_path: Path, wire: list[dict[str, str | int | None]] | None, status: EvidenceStatus
) -> None:
    _seed(tmp_path)
    if wire is None:
        (tmp_path / _WIRE).unlink()
    else:
        (tmp_path / _WIRE).write_text(json.dumps(wire), encoding="ascii")

    with pytest.raises(HoldoutEvidenceError) as result:
        preflight(tmp_path, tmp_path, _WINDOW, _WINDOW.end)

    assert result.value.status == status


@pytest.mark.parametrize(
    ("relative", "replacement"),
    [
        (_WIRE, b"[]"),
        ("daily/klines/ETHUSDT/1h/ETHUSDT-1h-2025-04-01.zip", b"corrupt ZIP"),
        ("daily/klines/ETHUSDT/1h/ETHUSDT-1h-2025-04-01.zip.CHECKSUM", b"bad checksum"),
    ],
)
def test_preflight_parsers_and_manifest_use_captured_bytes_after_source_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, relative: str, replacement: bytes
) -> None:
    _seed(tmp_path)
    source = tmp_path / relative
    original = source.read_bytes()
    read = Path.read_bytes

    def replace_after_read(path: Path) -> bytes:
        data = read(path)
        if path == source:
            source.write_bytes(replacement)
        return data

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", replace_after_read)
        result = preflight(tmp_path, tmp_path, _WINDOW, _WINDOW.end)

    assert source.read_bytes() == replacement
    assert tuple(result.funding.by_slot) == (_SLOT,)
    (receipt,) = (file for file in result.files if file.path == source)
    assert receipt.sha256 == sha256(original).hexdigest()
