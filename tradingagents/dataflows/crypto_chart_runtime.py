import re
from datetime import datetime

from .crypto_chart_models import CHART_IDS, ChartPatternEvent, ChartScanCoverage, ChartScanError
from .crypto_double_turn import DoubleTurnInput, detect_double_turns
from .crypto_pattern_identity import PatternStreamKey


def evaluate_charts(
    inputs: DoubleTurnInput, key: PatternStreamKey, observed_at: datetime
) -> tuple[tuple[ChartPatternEvent, ...], ChartScanCoverage]:
    events: list[ChartPatternEvent] = []
    errors: list[ChartScanError] = []
    absent = []
    for family in CHART_IDS:
        try:
            result = detect_double_turns(inputs, kind=family)
        except Exception as exc:
            error_type = re.sub(r"[^A-Za-z0-9_]", "_", type(exc).__name__)[:128]
            if not error_type or not error_type[0].isascii() or not error_type[0].isalpha():
                error_type = "DetectorError"
            errors.append(ChartScanError(pattern_id=family, error_type=error_type))
            continue
        if not result.events:
            absent.append(family)
        for event in result.events:
            geometry = event.geometry
            events.append(
                ChartPatternEvent(
                    **key.model_dump(),
                    pattern_id=geometry.kind,
                    status=event.status,
                    reason=event.reason,
                    first_index=geometry.first_index,
                    second_index=geometry.second_index,
                    neckline_index=geometry.neckline_index,
                    first_at=geometry.first_at,
                    second_at=geometry.second_at,
                    neckline_at=geometry.neckline_at,
                    formed_at=geometry.formed_at,
                    first_price=geometry.first_price,
                    second_price=geometry.second_price,
                    neckline=geometry.neckline,
                    signal_at=event.signal_at,
                    confirmation_at=event.confirmation_at,
                    observable_at=observed_at,
                )
            )
    return tuple(events), ChartScanCoverage(
        detected=tuple(sorted({event.pattern_id for event in events})),
        scanned_absent=tuple(absent),
        error=tuple(errors),
    )
