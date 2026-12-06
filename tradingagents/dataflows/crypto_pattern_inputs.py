from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import talib
from numpy.typing import NDArray

from .crypto_models import ContextContractError
from .crypto_pattern_catalog_v2 import PatternEntryV2


@dataclass(frozen=True, slots=True)
class OHLCInputs:
    open: NDArray[np.float64]
    high: NDArray[np.float64]
    low: NDArray[np.float64]
    close: NDArray[np.float64]


def execute_talib(entry: PatternEntryV2, inputs: OHLCInputs) -> int:
    """Invoke once with owned contiguous OHLC and documented parameter defaults."""
    output = getattr(talib, entry.function_name)(
        *(
            np.array(getattr(inputs, field), dtype=np.float64, order="C", copy=True)
            for field in ("open", "high", "low", "close")
        )
    )
    if not isinstance(output, np.ndarray):
        raise ContextContractError(field="output_not_array")
    if output.shape != (len(inputs.close),):
        raise ContextContractError(field="output_length")
    if not np.issubdtype(output.dtype, np.integer):
        raise ContextContractError(field="output_dtype")
    return int(output[-1])


@dataclass(frozen=True, slots=True)
class PatternInputs:
    open: NDArray[np.float64]
    high: NDArray[np.float64]
    low: NDArray[np.float64]
    close: NDArray[np.float64]
    volume: NDArray[np.float64]


def owned_fixture() -> PatternInputs:
    """Hand-authored shape witnesses followed by independent oscillating future bars."""
    rng = np.random.default_rng(422)
    close = 100 + np.cumsum(rng.uniform(-5, 5, 160))
    opening = close + rng.uniform(-2, 2, 160)
    high = np.maximum(opening, close) + rng.uniform(0.1, 4, 160)
    low = np.minimum(opening, close) - rng.uniform(0.1, 4, 160)
    for i, bar in enumerate(
        (
            (100, 104, 99, 103),
            (104, 105, 98, 100),
            (102, 103, 101, 102),
            (103, 104, 99, 100),
            (99, 105, 98, 104),
            (100, 120, 80, 101),
            (100, 103, 98, 101),
            (100, 102, 99, 101),
            (100, 102, 99, 101),
        )
    ):
        opening[i], high[i], low[i], close[i] = bar
    return PatternInputs(opening, high, low, close, rng.uniform(1, 1000, 160))
