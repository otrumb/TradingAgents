"""Read checksum-verified local Binance USD-M kline archives without network access."""

import csv
import hashlib
import io
import re
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Final, Literal
from zipfile import ZipFile

from .crypto_models import ContextContractError
from .crypto_watch_models import (
    DURATIONS,
    EPOCH,
    INTERVALS,
    Interval,
    WatchCandle,
    WatchSeries,
    WatchSnapshot,
)

HEADER: Final = (
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
)
MS: Final = timedelta(milliseconds=1)


def _milliseconds(raw: str) -> datetime:
    """Parse exact, nonnegative integer milliseconds; never round through float."""
    value = Decimal(raw)
    if not value.is_finite() or value < 0 or value != value.to_integral_value():
        raise ContextContractError(field="archive integer milliseconds")
    if value > (datetime.max.replace(tzinfo=UTC) - EPOCH) // MS:
        raise ContextContractError(field="archive millisecond range")
    return EPOCH + int(value) * MS


def _read_archive(path: Path, interval: Interval, symbol: str) -> tuple[WatchCandle, ...]:
    """Verify filename, sidecar and sole ZIP member before parsing candle rows."""
    daily = path.parent.parent.parent.parent.name == "daily"
    date_pattern = r"\d{4}-\d{2}-\d{2}" if daily else r"\d{4}-\d{2}"
    match = re.fullmatch(rf"{symbol}-{interval}-({date_pattern})\.zip", path.name)
    if match is None:
        raise ContextContractError(field=f"archive filename identity: {path}")
    period = match[1]
    try:
        start = datetime.strptime(period, "%Y-%m-%d" if daily else "%Y-%m").replace(tzinfo=UTC)
    except ValueError as exc:
        raise ContextContractError(field=f"archive filename date: {path}") from exc
    end = start + timedelta(days=1)
    if not daily:
        end = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
    checksum = path.with_suffix(".zip.CHECKSUM").read_text(encoding="ascii").split()
    if (
        len(checksum) != 2
        or re.fullmatch(r"[0-9a-fA-F]{64}", checksum[0]) is None
        or checksum[1] != path.name
    ):
        raise ContextContractError(field=f"archive checksum identity: {path}")
    candles = []
    with path.open("rb") as raw:
        digest = hashlib.sha256()
        for chunk in iter(lambda: raw.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != checksum[0].lower():
            raise ContextContractError(field=f"archive checksum mismatch: {path}")
        raw.seek(0)
        with ZipFile(raw) as archive:
            member = path.with_suffix(".csv").name
            if archive.namelist() != [member]:
                raise ContextContractError(field=f"archive member identity: {path}")
            with (
                archive.open(member) as data,
                io.TextIOWrapper(data, encoding="utf-8", newline="") as text,
            ):
                for index, row in enumerate(csv.reader(text, strict=True)):
                    if index == 0 and tuple(row) == HEADER:
                        continue
                    if len(row) != 12:
                        raise ContextContractError(field=f"archive CSV columns: {path}")
                    try:
                        opened, closed = _milliseconds(row[0]), _milliseconds(row[6])
                        numbers = tuple(Decimal(value) for value in row[1:6] + row[7:])
                    except InvalidOperation as exc:
                        raise ContextContractError(
                            field=f"archive CSV numeric value: {path}"
                        ) from exc
                    if any(not value.is_finite() or value < 0 for value in numbers):
                        raise ContextContractError(
                            field=f"archive CSV finite nonnegative value: {path}"
                        )
                    count = numbers[6]
                    if count != count.to_integral_value():
                        raise ContextContractError(field=f"archive trade count: {path}")
                    if not start <= opened < end:
                        raise ContextContractError(field=f"archive period/clock identity: {path}")
                    candles.append(
                        WatchCandle(
                            interval=interval,
                            open_time=opened,
                            close_time=closed,
                            open=numbers[0],
                            high=numbers[1],
                            low=numbers[2],
                            close=numbers[3],
                            volume=numbers[4],
                        )
                    )
    if not candles:
        raise ContextContractError(field=f"archive empty CSV: {path}")
    if any(
        right.open_time != left.open_time + DURATIONS[interval]
        for left, right in zip(candles, candles[1:], strict=False)
    ):
        raise ContextContractError(field=f"archive duplicate/gap/order: {path}")
    return tuple(candles)


def load_watch_archive(root: Path, asset: Literal["BTC", "ETH"], cutoff: datetime) -> WatchSnapshot:
    """Load a local USD-M archive mirror into a validated historical WatchSnapshot.

    ``root`` represents Binance's ``data/futures/um`` directory. Place files at
    ``root/daily/klines/BTCUSDT/1h/BTCUSDT-1h-2024-01-01.zip`` or
    ``root/monthly/klines/ETHUSDT/4h/ETHUSDT-4h-2024-01.zip``, and likewise
    for every required interval (1d, 4h, 1h). Each ZIP needs an adjacent
    ``.zip.CHECKSUM`` containing ``<SHA256>  <ZIP basename>`` and exactly one
    identically named CSV member. CSVs may have the official 12-column header.

    Every discovered ZIP for the requested asset/intervals is verified before
    reading, including rows beyond cutoff. Daily/monthly overlaps, duplicates,
    gaps between supplied bars, wrong periods/clocks and invalid candles fail
    closed. Files need not cover their entire named period; missing timeframes
    and empty CSVs are rejected. Other assets are ignored. No download occurs.

    Cutoff must be timezone-aware and is normalized to UTC. Only bars whose
    close time is strictly before cutoff survive; history is not truncated.
    Observation time equals cutoff; no exchange clock or live data is claimed.
    Contract failures raise ContextContractError (or model ValidationError);
    filesystem, ZIP and CSV errors propagate to the caller.
    """
    if asset not in ("BTC", "ETH"):
        raise ContextContractError(field="archive asset")
    if cutoff.tzinfo is None or cutoff.utcoffset() is None:
        raise ContextContractError(field="archive aware cutoff")
    cutoff = cutoff.astimezone(UTC)
    symbol = f"{asset}USDT"
    series = []
    for interval in INTERVALS:
        paths = sorted(
            path
            for frequency in ("daily", "monthly")
            for path in (root / frequency / "klines" / symbol / interval).glob("*.zip")
        )
        if not paths:
            raise ContextContractError(field=f"archive missing interval: {interval}")
        candles = sorted(
            (candle for path in paths for candle in _read_archive(path, interval, symbol)),
            key=lambda candle: candle.open_time,
        )
        if any(
            right.open_time != left.open_time + DURATIONS[interval]
            for left, right in zip(candles, candles[1:], strict=False)
        ):
            raise ContextContractError(field=f"archive duplicate/gap: {interval}")
        series.append(
            WatchSeries(
                interval=interval, candles=tuple(c for c in candles if c.close_time < cutoff)
            )
        )
    return WatchSnapshot(
        asset=asset,
        symbol=symbol,
        cutoff=cutoff,
        as_of=cutoff,
        observable_at=cutoff,
        server_time=None,
        series=tuple(series),
    )
