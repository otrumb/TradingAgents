"""P5.5D unsigned WAIT price paths, with no trade or win/loss interpretation."""

from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from statistics import mean, median
from typing import Final

from .crypto_watch_benchmark_scoring import HOUR
from .crypto_watch_models import WatchCandle, WatchSeries

HORIZONS: Final = (4, 24, 72, 168)
HOLD: Final = HORIZONS[-1]


def next_open(stamp: datetime) -> datetime:
    return stamp.replace(minute=0, second=0, microsecond=0) + HOUR


@dataclass(frozen=True, slots=True)
class HourlyPaths:
    hourly: WatchSeries
    cutoff: datetime
    opens: tuple[datetime, ...]
    runs: tuple[int, ...]

    @classmethod
    def index(cls, hourly: WatchSeries, cutoff: datetime) -> "HourlyPaths":
        """Index complete finalized runs once, so gaps cannot be bridged by slicing."""
        bars = hourly.candles
        opens = tuple(bar.open_time for bar in bars)
        runs = [0] * len(bars)
        for i in range(len(bars) - 1, -1, -1):
            if bars[i].close_time < cutoff:
                runs[i] = 1
                if i + 1 < len(bars) and opens[i + 1] - opens[i] == HOUR:
                    runs[i] += runs[i + 1]
        return cls(hourly, cutoff, opens, tuple(runs))

    def locate(self, opened: datetime) -> tuple[int, int]:
        i = bisect_left(self.opens, opened)
        return i, self.runs[i] if i < len(self.opens) and self.opens[i] == opened else 0

    def bars(self, index: int, hours: int) -> tuple[WatchCandle, ...]:
        return self.hourly.candles[index : index + hours]


@dataclass(frozen=True, slots=True)
class PriceSummary:
    mean_return: Decimal | None
    median_return: Decimal | None
    mean_down_excursion: Decimal | None
    mean_up_excursion: Decimal | None


@dataclass(frozen=True, slots=True)
class HorizonReport:
    missing_entry_count: int
    incomplete_path_count: int
    complete_path_count: int
    overlap_excluded_count: int
    selected_count: int
    selected_stamps: tuple[datetime, ...]
    price: PriceSummary


def describe(stamps: list[datetime], paths: HourlyPaths) -> dict[int, HorizonReport]:
    """Use earliest complete path per horizon and reason; each stamp counts once per reason."""
    entries = [(stamp, next_open(stamp)) for stamp in stamps]
    indexed = [(stamp, opened, *paths.locate(opened)) for stamp, opened in entries]
    missing = sum(run == 0 for _, _, _, run in indexed)
    result = {}
    for hours in HORIZONS:
        returns: list[Decimal] = []
        downs: list[Decimal] = []
        ups: list[Decimal] = []
        selected: list[datetime] = []
        reserved_until = None
        complete = 0
        hold = hours * HOUR
        for stamp, opened, index, run in indexed:
            if run < hours:
                continue
            complete += 1
            if reserved_until is not None and opened < reserved_until:
                continue
            reserved_until = opened + hold
            selected.append(stamp)
            bars = paths.bars(index, hours)
            entry = bars[0].open
            returns.append((bars[-1].close - entry) / entry)
            downs.append((min(bar.low for bar in bars) - entry) / entry)
            ups.append((max(bar.high for bar in bars) - entry) / entry)
        result[hours] = HorizonReport(
            missing,
            len(stamps) - missing - complete,
            complete,
            complete - len(selected),
            len(selected),
            tuple(selected),
            PriceSummary(
                mean(returns) if returns else None,
                median(returns) if returns else None,
                mean(downs) if downs else None,
                mean(ups) if ups else None,
            ),
        )
    return result
