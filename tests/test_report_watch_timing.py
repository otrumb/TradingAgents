from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from tests.test_run_decisions import snapshot
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchCandle, WatchSeries
from tradingagents.reporting import write_report_tree


@pytest.mark.parametrize("language", ["English", "Vietnamese"])
@pytest.mark.parametrize("with_candles", [False, True])
def test_summary_uses_included_watch_times_when_report_created_after_next_hour(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, language: str, with_candles: bool
) -> None:
    import tradingagents.reporting as reporting

    class ReportClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 14, 9, 8, tzinfo=timezone(timedelta(hours=7)))

    monkeypatch.setattr(reporting, "datetime", ReportClock)
    cutoff = datetime(2026, 12, 14, 1, 57, 12, 123456, tzinfo=UTC)
    opens = (
        datetime(2026, 12, 13, tzinfo=UTC),
        datetime(2026, 12, 13, 20, tzinfo=UTC),
        datetime(2026, 12, 14, tzinfo=UTC),
    )
    series = tuple(
        WatchSeries(
            interval=interval,
            candles=(
                WatchCandle(
                    interval=interval,
                    open_time=start,
                    close_time=start + duration - timedelta(milliseconds=1),
                    open=100,
                    high=110,
                    low=90,
                    close=105,
                    volume=1,
                ),
            )
            if with_candles
            else (),
        )
        for interval, start, duration in zip(
            ("1d", "4h", "1h"),
            opens,
            (timedelta(days=1), timedelta(hours=4), timedelta(hours=1)),
            strict=True,
        )
    )
    watch = snapshot(cutoff=cutoff).model_copy(update={"series": series})
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "crypto_futures_watch_evidence": watch.model_dump_json(),
        "crypto_futures_watch_data": evaluate_watch(watch).model_dump_json(),
    }

    write_report_tree(state, "BTC-USD", tmp_path, settings={"output_language": language})

    summary = (tmp_path / "0_summary/decision.md").read_text(encoding="utf-8")
    cutoff_label, close_label = (
        ("Mốc chốt dữ liệu Watch", "Thời điểm đóng nến cuối được dùng")
        if language == "Vietnamese"
        else ("Watch cutoff", "Latest included candle close")
    )
    expected = [f"{cutoff_label}: 2026-12-14T01:57:12.123456+00:00 (UTC)"]
    for interval, stamp in zip(
        ("1d", "4h", "1h"),
        ("2026-12-13T23:59:59.999000", "2026-12-13T23:59:59.999000", "2026-12-14T00:59:59.999000"),
        strict=True,
    ):
        expected.append(
            f"{close_label} ({interval}): "
            + (stamp + "+00:00 (UTC)" if with_candles else "unavailable")
        )
    for filename in ("0_summary/decision.md", "complete_report.md", "complete_report.html"):
        rendered = (tmp_path / filename).read_text(encoding="utf-8")
        assert all(value in rendered for value in expected)
    assert "2026-12-14T01:59:59.999" not in summary
    assert "2026-12-14 09:08:00" in (tmp_path / "complete_report.md").read_text(encoding="utf-8")
