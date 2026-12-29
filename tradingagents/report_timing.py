"""Report-only timing comparison against frozen Futures Watch evidence."""

from datetime import UTC, datetime, timedelta, timezone
from typing import Final

from tradingagents.dataflows.crypto_watch_models import DURATIONS, WatchSnapshot
from tradingagents.report_language import ReportLanguage, label

_ICT: Final = timezone(timedelta(hours=7))


def render_candle_freshness(
    snapshot: WatchSnapshot | None, report_created_at: datetime | None, language: ReportLanguage
) -> str:
    """Warn about a scheduled boundary, not a newly observed candle."""
    if (
        snapshot is None
        or snapshot.as_of is not None
        or snapshot.cutoff is None
        or snapshot.observable_at is None
        or report_created_at is None
        or report_created_at.utcoffset() is None
        or snapshot.observable_at > report_created_at
    ):
        return ""
    hourly = next(series for series in snapshot.series if series.interval == "1h")
    if not hourly.candles:
        return ""

    hour = DURATIONS["1h"]
    last_close = hourly.candles[-1].open_time.astimezone(UTC) + hour
    frozen_at = max(last_close, snapshot.cutoff.astimezone(UTC))
    due = frozen_at.replace(minute=0, second=0, microsecond=0) + hour
    if report_created_at < due:
        return ""

    return label(
        language,
        f"- Candle freshness warning: the scheduled 1h close at {due:%Y-%m-%d %H:%M} UTC "
        "was due by report creation but is not in the frozen Watch snapshot. "
        "Candle availability was not checked.",
        f"- Cảnh báo độ mới của nến: đã tới mốc đóng nến 1h {due.astimezone(_ICT):%Y-%m-%d %H:%M} ICT "
        "khi tạo báo cáo, nhưng nến này không có trong dữ liệu Watch đã chốt. "
        "Chưa kiểm tra nến đã có hay chưa.",
    )
