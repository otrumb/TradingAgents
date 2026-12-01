"""Paired relative predictions on identical, non-overlapping physical windows."""

from dataclasses import asdict, dataclass
from math import fsum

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


@dataclass(frozen=True, slots=True)
class RelativeComparison:
    candidates: int = 0
    count: int = 0
    excluded_overlap: int = 0
    ai: RelativeScore = RelativeScore()
    baseline: RelativeScore = RelativeScore()

    def aggregate(self) -> JSONObject:
        return asdict(self)


def compare_relative(entries: list[Entry]) -> RelativeComparison:
    candidates = []
    for index, entry in enumerate(entries):
        if entry["pending"] or "relative_signal" not in entry:
            continue
        try:
            signal = validate_relative_signal(entry["relative_signal"], entry["rating"])
        except RelativeSignalError:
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
                candidates.append((end, start, entry["date"], index, float(alpha), signal))
    selected = []
    last_exit = ""
    for row in sorted(candidates, key=lambda row: row[:4]):
        if row[1] > last_exit:
            selected.append(row)
            last_exit = row[0]
    ai_values, baseline_values = [], []
    for _, _, _, _, alpha, signal in selected:
        baseline = signal["baseline"]
        ai_direction = DIRECTIONS[signal["relative_bias_7d"]]
        baseline_direction = DIRECTIONS.get(baseline["bias"])
        if ai_direction is not None:
            ai_values.append(ai_direction * alpha)
        if baseline_direction is not None:
            baseline_values.append(baseline_direction * alpha)

    def score(values: list[float]) -> RelativeScore:
        if not values:
            return RelativeScore()
        mean = fsum(values) / len(values)
        return RelativeScore(
            len(values), sum(v > 0 for v in values) / len(values), mean, mean.hex()
        )

    return RelativeComparison(
        len(candidates),
        len(selected),
        len(candidates) - len(selected),
        score(ai_values),
        score(baseline_values),
    )
