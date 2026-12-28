import csv
import hashlib
import io
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from zipfile import ZipFile

from .crypto_models import ContextContractError
from .crypto_watch_archive import HEADER, _milliseconds
from .crypto_watch_models import Interval, WatchCandle


def read_bars(path: Path, interval: Interval, symbol: str) -> tuple[WatchCandle, ...]:
    stem = path.stem
    daily = path.parents[3].name == "daily"
    prefix = f"{symbol}-{interval}-"
    period = stem.removeprefix(prefix)
    format_string = "%Y-%m-%d" if daily else "%Y-%m"
    start = datetime.strptime(period, format_string).replace(tzinfo=UTC)
    if stem != prefix + start.strftime(format_string):
        raise ContextContractError(field=f"P5.1 archive filename: {path}")
    end = start + timedelta(days=1)
    if not daily:
        end = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
    checksum = path.with_suffix(".zip.CHECKSUM").read_text(encoding="ascii").split()
    with path.open("rb") as raw:
        digest = hashlib.sha256()
        for chunk in iter(lambda: raw.read(1024 * 1024), b""):
            digest.update(chunk)
        if (
            len(checksum) != 2
            or checksum[0].lower() != digest.hexdigest()
            or checksum[1] != path.name
        ):
            raise ContextContractError(field=f"P5.1 archive checksum: {path}")
        raw.seek(0)
        with ZipFile(raw) as archive:
            member = stem + ".csv"
            if archive.namelist() != [member]:
                raise ContextContractError(field=f"P5.1 archive member: {path}")
            with (
                archive.open(member) as data,
                io.TextIOWrapper(data, encoding="utf-8", newline="") as text,
            ):
                bars = tuple(
                    _candle(row, interval, path)
                    for index, row in enumerate(csv.reader(text, strict=True))
                    if index != 0 or tuple(row) != HEADER
                )
    if not bars or any(not start <= bar.open_time < end for bar in bars):
        raise ContextContractError(field=f"P5.1 archive period or empty CSV: {path}")
    if any(left.open_time >= right.open_time for left, right in zip(bars, bars[1:], strict=False)):
        raise ContextContractError(field=f"P5.1 archive order or duplicate: {path}")
    return bars


def _candle(row: list[str], interval: Interval, path: Path) -> WatchCandle:
    if len(row) != len(HEADER):
        raise ContextContractError(field=f"P5.1 archive CSV columns: {path}")
    try:
        opened, closed = _milliseconds(row[0]), _milliseconds(row[6])
        values = tuple(Decimal(value) for value in row[1:6] + row[7:])
    except InvalidOperation as exc:
        raise ContextContractError(field=f"P5.1 archive numeric values: {path}") from exc
    if (
        any(not value.is_finite() or value < 0 for value in values)
        or values[6] != values[6].to_integral_value()
    ):
        raise ContextContractError(field=f"P5.1 archive numeric values: {path}")
    return WatchCandle(
        interval=interval,
        open_time=opened,
        close_time=closed,
        open=values[0],
        high=values[1],
        low=values[2],
        close=values[3],
        volume=values[4],
    )
