"""Prepare local ETH group C evidence for the frozen P5.5D replay."""

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from decimal import DecimalException
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import MappingProxyType
from typing import Final, Literal
from zipfile import BadZipFile
from zlib import error as ZlibError

from .crypto_watch_benchmark import Window
from .crypto_watch_funding import FundingHistory, load_funding_history
from .crypto_watch_models import (
    DURATIONS,
    EPOCH,
    INTERVALS,
    WATCH_DECISION_HISTORY_LIMIT,
    Interval,
    WatchCandle,
    WatchSeries,
    WatchSnapshot,
)
from .crypto_watch_p51_archive import read_bars

EvidenceStatus = Literal[
    "too_early",
    "invalid_clock",
    "archive_missing",
    "archive_invalid",
    "funding_missing",
    "funding_invalid",
]
EvidenceKind = Literal["archive_zip", "archive_checksum", "funding_wire"]
_DAY: Final = DURATIONS["1d"]
_SYMBOL: Final = "ETHUSDT"


class HoldoutEvidenceError(ValueError):
    """No replay may run with this evidence; status is stable for callers."""

    def __init__(self, status: EvidenceStatus, detail: str) -> None:
        self.status: EvidenceStatus = status
        super().__init__(detail)


@dataclass(frozen=True, slots=True)
class EvidenceFile:
    path: Path
    kind: EvidenceKind
    sha256: str


@dataclass(frozen=True, slots=True)
class PreparedHoldout:
    archive: WatchSnapshot
    funding: FundingHistory
    files: tuple[EvidenceFile, ...]


def _capture(source: Path, target: Path, kind: EvidenceKind) -> EvidenceFile:
    data = source.read_bytes()
    target.write_bytes(data)
    return EvidenceFile(source, kind, sha256(data).hexdigest())


def _aligned(stamp: datetime, interval: Interval) -> datetime:
    return stamp - (stamp - EPOCH) % DURATIONS[interval]


def _archive_paths(interval: Interval, first: datetime, end: datetime) -> Iterator[Path]:
    stem = f"{_SYMBOL}-{interval}"
    first_day = day = _aligned(first, "1d")
    while day < end:
        if day.day == 1 or day == first_day:
            yield Path("monthly", "klines", _SYMBOL, interval, f"{stem}-{day:%Y-%m}.zip")
        yield Path("daily", "klines", _SYMBOL, interval, f"{stem}-{day:%Y-%m-%d}.zip")
        day += _DAY


def _archive_series(
    roots: tuple[Path, Path], window: Window, interval: Interval
) -> tuple[WatchSeries, tuple[EvidenceFile, ...]]:
    root, staged = roots
    # At first :00:09 decision, replay's nine seconds of lag cancel its offset.
    warmup = 400 if interval == "4h" else WATCH_DECISION_HISTORY_LIMIT
    duration = DURATIONS[interval]
    first = _aligned(window.start, interval) - warmup * duration
    end = _aligned(window.end, interval)
    by_open: dict[datetime, WatchCandle] = {}
    files: list[EvidenceFile] = []
    for relative in _archive_paths(interval, first, end):
        source, target = root / relative, staged / relative
        try:
            if not source.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            files.append(_capture(source, target, "archive_zip"))
            files.append(
                _capture(
                    source.with_suffix(".zip.CHECKSUM"),
                    target.with_suffix(".zip.CHECKSUM"),
                    "archive_checksum",
                )
            )
            bars = read_bars(target, interval, _SYMBOL)
        except FileNotFoundError as exc:
            raise HoldoutEvidenceError(
                "archive_missing", f"Missing ZIP or checksum: {source}"
            ) from exc
        except (
            OSError,
            ValueError,
            DecimalException,
            OverflowError,
            csv.Error,
            BadZipFile,
            EOFError,
            RuntimeError,
            ZlibError,
        ) as exc:
            raise HoldoutEvidenceError(
                "archive_invalid", f"Invalid archive: {source}: {exc}"
            ) from exc
        for bar in bars:
            opened = bar.open_time
            if first <= opened < end:
                if opened in by_open:
                    raise HoldoutEvidenceError(
                        "archive_invalid", f"Duplicate {interval} candle at {opened.isoformat()}"
                    )
                by_open[opened] = bar

    candles = []
    for index in range((end - first) // duration):
        opened = first + index * duration
        bar = by_open.get(opened)
        if bar is None:
            raise HoldoutEvidenceError(
                "archive_missing", f"Missing {interval} candle at {opened.isoformat()}"
            )
        candles.append(bar)
    return WatchSeries(interval=interval, candles=tuple(candles)), tuple(files)


def _funding(roots: tuple[Path, Path], window: Window) -> tuple[FundingHistory, EvidenceFile]:
    root, staged = roots
    name = f"p43a-{_SYMBOL}-funding-wire.json"
    source, target = root / name, staged / name
    try:
        file = _capture(source, target, "funding_wire")
        history = load_funding_history(target, _SYMBOL)
    except FileNotFoundError as exc:
        raise HoldoutEvidenceError("funding_missing", f"Missing funding wire: {source}") from exc
    except (OSError, ValueError, DecimalException, OverflowError) as exc:
        raise HoldoutEvidenceError(
            "funding_invalid", f"Invalid funding wire: {source}: {exc}"
        ) from exc
    by_slot = {
        slot: settlement
        for slot, settlement in history.by_slot.items()
        if window.start <= slot < window.end and settlement.observed_at < window.end
    }
    if not by_slot:
        raise HoldoutEvidenceError("funding_missing", f"No in-window funding evidence: {source}")
    return FundingHistory(history.symbol, MappingProxyType(by_slot)), file


def preflight(root: Path, funding_root: Path, window: Window, now: datetime) -> PreparedHoldout:
    """Prepare ETH evidence after cutoff; replay owns coverage per resolved opportunity."""
    if now.utcoffset() is None:
        raise HoldoutEvidenceError("invalid_clock", "Preflight requires an aware clock")
    if now < window.end:
        raise HoldoutEvidenceError("too_early", f"Evidence cutoff is {window.end.isoformat()}")

    series = []
    files = []
    # Validators reopen files by path. Private copies isolate checksum, parse and
    # manifest from source replacements, without touching either input tree.
    with TemporaryDirectory(prefix="eth-c-preflight-") as directory:
        staged = Path(directory)
        for interval in INTERVALS:
            frame, frame_files = _archive_series((root, staged), window, interval)
            series.append(frame)
            files.extend(frame_files)
        funding, wire = _funding((funding_root, staged), window)
        files.append(wire)

    archive = WatchSnapshot(
        asset="ETH",
        symbol=_SYMBOL,
        cutoff=window.end,
        as_of=window.end,
        observable_at=window.end,
        server_time=None,
        series=tuple(series),
    )
    return PreparedHoldout(archive, funding, tuple(files))
