"""Paired relative predictions on identical, non-overlapping physical windows."""

import json
from dataclasses import asdict, dataclass
from math import fsum
from typing import Literal

from tradingagents.memory import journal_records as codec
from tradingagents.memory.journal_records import Entry, JSONObject
from tradingagents.memory.relative_signal import (
    DIRECTIONS,
    RelativeSignalError,
    validate_relative_signal,
)


@dataclass(frozen=True, slots=True)
class RelativeScore:
    count: int = 0
    hit_rate: float | None = None
    mean_alpha: float | None = None
    mean_alpha_hex: str | None = None
    scored: int = 0
    unscored: int = 0
    coverage: float | None = None
    min_sample: int = 5
    status: Literal["sufficient", "insufficient"] = "insufficient"
    total: int = 0


@dataclass(frozen=True, slots=True)
class RelativeComparison:
    candidates: int = 0
    count: int = 0
    excluded_overlap: int = 0
    ai: RelativeScore = RelativeScore()
    baseline: RelativeScore = RelativeScore()
    total: int = 0

    def aggregate(self) -> JSONObject:
        return asdict(self)


def relative_entries(records: list[codec.Record]) -> list[Entry]:
    """Recover outcome-only views of records opaque solely due to signal errors."""
    entries = []
    for record in records:
        if record.entry is not None:
            entries.append(record.entry)
            continue
        if not record.raw.startswith(b"\x1e"):
            continue
        try:
            document = json.loads(record.raw[1:])
            if not (
                isinstance(document, dict)
                and document.get("schema") == codec.SCHEMA
                and type(document.get("version")) is int
                and document["version"] == 2
                and "relative_signal" in document
            ):
                continue
            codec.encode(document)
            del document["relative_signal"]
            entry = codec._view(document)
        except (ValueError, UnicodeDecodeError):
            continue
        if entry is not None:
            entries.append(entry)
    return entries


def compare_relative(entries: list[Entry], min_sample: int = 5) -> RelativeComparison:
    if type(min_sample) is not int or min_sample < 1:
        raise ValueError("Invalid relative comparison: min_sample")
    candidates = []
    for index, entry in enumerate(entries):
        if entry["pending"]:
            continue
        match entry.get("outcome"):
            case {
                "asset": {
                    "provider": "binance_spot",
                    "symbol": "ETHUSDT",
                    "entry_date": str(start),
                    "exit_date": str(end),
                },
                "benchmark": {
                    "provider": "binance_spot",
                    "symbol": "BTCUSDT",
                    "entry_date": str(bstart),
                    "exit_date": str(bend),
                },
                "window": {"kind": "utc_days", "count": 7},
                "alpha_return": float(alpha) | int(alpha),
            } if start == bstart and end == bend:
                candidates.append((end, start, entry["date"], index, float(alpha), entry))
    selected = []
    last_exit = ""
    for row in sorted(candidates, key=lambda row: row[:4]):
        if row[1] > last_exit:
            selected.append(row)
            last_exit = row[0]
    ai_values, baseline_values = [], []
    for _, _, _, _, alpha, entry in selected:
        try:
            signal = validate_relative_signal(entry.get("relative_signal"), entry["rating"])
        except RelativeSignalError:
            continue
        baseline = signal["baseline"]
        ai_direction = DIRECTIONS[signal["relative_bias_7d"]]
        baseline_direction = DIRECTIONS.get(baseline["bias"])
        if ai_direction is not None:
            ai_values.append(ai_direction * alpha)
        if baseline_direction is not None:
            baseline_values.append(baseline_direction * alpha)

    def score(values: list[float]) -> RelativeScore:
        scored, total = len(values), len(selected)
        enough = scored >= min_sample
        mean = fsum(values) / scored if enough else None
        return RelativeScore(
            count=scored,
            hit_rate=sum(v > 0 for v in values) / scored if enough else None,
            mean_alpha=mean,
            mean_alpha_hex=mean.hex() if mean is not None else None,
            scored=scored,
            total=total,
            unscored=total - scored,
            coverage=scored / total if total else None,
            min_sample=min_sample,
            status="sufficient" if enough else "insufficient",
        )

    return RelativeComparison(
        len(candidates),
        len(selected),
        len(candidates) - len(selected),
        score(ai_values),
        score(baseline_values),
        len(selected),
    )
