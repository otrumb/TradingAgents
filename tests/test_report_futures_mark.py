from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tests.test_futures_outlook import snapshot
from tradingagents.dataflows.crypto_live_models import LiveCryptoContext, LiveSourceSnapshot
from tradingagents.dataflows.crypto_models import Asset, CryptoContext, Metric, SourceSnapshot
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WATCH_SAFETY_LAG, WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import prepare_outlook_input
from tradingagents.report_decision import decision_summary
from tradingagents.report_futures_scenarios import scenario_heading
from tradingagents.report_language import ReportLanguage
from tradingagents.reporting import write_report_tree


def _snapshot(asset: Asset) -> WatchSnapshot:
    source = snapshot(direction=0)
    assert source.cutoff is not None
    daily, four, hour = source.series
    lower, upper, close, low, high = map(
        Decimal,
        ("46556.40", "47470.60", "46646.90", "46555.90", "46986.40")
        if asset == "BTC"
        else ("1530.02", "1589.99", "1549.56", "1546.57", "1562.34"),
    )
    prior = tuple(
        candle.model_copy(
            update={
                "open": close,
                "close": close,
                "low": lower,
                "high": upper,
                "open_time": candle.open_time + timedelta(hours=1),
                "close_time": candle.close_time + timedelta(hours=1),
            }
        )
        for candle in hour.candles[:-1]
    )
    last = hour.candles[-1].model_copy(
        update={
            "open": close,
            "close": close,
            "low": low,
            "high": high,
            "open_time": hour.candles[-1].open_time + timedelta(hours=1),
            "close_time": hour.candles[-1].close_time + timedelta(hours=1),
        }
    )
    server = source.cutoff + timedelta(hours=1, minutes=21)
    return WatchSnapshot(
        asset=asset,
        symbol=f"{asset}USDT",
        as_of=None,
        server_time=server,
        cutoff=server - WATCH_SAFETY_LAG,
        observable_at=server,
        series=(daily, four, hour.model_copy(update={"candles": (*prior, last)})),
    )


def _context(source: WatchSnapshot) -> CryptoContext:
    assert source.server_time is not None
    observed = source.server_time + timedelta(seconds=1)
    mark = Metric(
        name="mark_price",
        value=Decimal("46374.60000000" if source.asset == "BTC" else "1541.37641085"),
        unit="USDT",
        coverage=source.symbol,
        observed_at=observed,
        resolution="instant / last funding interval",
    )
    return CryptoContext(
        asset=source.asset,
        snapshots=(
            SourceSnapshot(
                source="binance",
                venue="Binance USD-M Futures",
                endpoint=f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={source.symbol}",
                fetched_at=observed + timedelta(seconds=1),
                observed_at=observed,
                coverage=source.symbol,
                resolution=mark.resolution,
                metrics=(mark,),
            ),
        ),
    )


def _state(source: WatchSnapshot, context: CryptoContext | None) -> dict[str, str]:
    watch = evaluate_watch(source)
    assert watch.action == "wait"
    return {
        "asset_type": "crypto",
        "company_of_interest": f"{source.asset}-USD",
        "trade_date": "2024-05-01",
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": watch.model_dump_json(),
        "crypto_context_data": context.model_dump_json() if context else "",
        "crypto_report": "AI claims mark 99999 and a confirmed entry.",
    }


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("asset", ["BTC", "ETH"])
@pytest.mark.parametrize("verified_clock", [False, True])
def test_later_mark_compares_both_boundaries_without_changing_report_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    language: ReportLanguage,
    asset: Asset,
    verified_clock: bool,
) -> None:
    source = _snapshot(asset)
    assert source.observable_at is not None
    created_at = source.observable_at + timedelta(hours=1)

    class ReportClock(datetime):
        @classmethod
        def now(cls) -> datetime:
            return created_at

    monkeypatch.setattr("tradingagents.reporting.datetime", ReportClock)
    context = _context(source)
    if verified_clock:
        (row,) = context.snapshots
        assert row.observed_at is not None
        live_row = LiveSourceSnapshot(
            **{
                **row.model_dump(),
                "fetched_at": row.observed_at - timedelta(milliseconds=461),
                "premium_index_server_time": row.observed_at + timedelta(milliseconds=610),
            }
        )
        context = LiveCryptoContext(asset=asset, snapshots=(live_row,))
    state = _state(source, context)
    baseline = decision_summary(_state(source, None), language)

    write_report_tree(
        state,
        f"{asset}-USD",
        tmp_path,
        html=False,
        settings={"output_language": "English" if language == "en" else "Vietnamese"},
    )

    report = (tmp_path / "0_summary/decision.md").read_text(encoding="utf-8")
    prefix = "- Later mark:" if language == "en" else "- Mark sau nến đóng:"
    (mark,) = [line for line in report.splitlines() if line.startswith(prefix)]
    if asset == "BTC":
        assert "46646.90" in report and "46555.90" in report
        assert "46556.40 − 46374.60 = 181.80 USDT" in mark
        assert "47470.60 − 46374.60 = 1096.00 USDT" in mark
        assert ("below support" if language == "en" else "dưới hỗ trợ") in mark
    else:
        assert "1549.56" in report and "1546.57" in report
        assert "1541.37641085 − 1530.02 = 11.35641085 USDT" in mark
        assert "1589.99 − 1541.37641085 = 48.61358915 USDT" in mark
        assert ("above support" if language == "en" else "trên hỗ trợ") in mark
    assert f"Binance USD-M {asset}USDT, /fapi/v1/premiumIndex" in mark
    assert "2024-05-01T01:21:01+00:00 UTC" in mark
    assert (
        "no candle confirmation" if language == "en" else "chưa có xác nhận bằng nến đóng"
    ) in mark
    assert ("not last trade price" if language == "en" else "không phải giá khớp lệnh") in mark
    assert "99999" not in report
    heading = scenario_heading(language) + "\n"
    baseline_decision, baseline_detail = baseline.split(heading, 1)
    decision, scenarios = report.split(heading, 1)
    observation, detail = scenarios.split("\n\n", 1)
    assert decision.endswith(baseline_decision)
    due = "2024-05-01 02:00 UTC" if language == "en" else "2024-05-01 09:00 ICT"
    assert due in decision.removesuffix(baseline_decision)
    assert due not in scenarios
    assert mark in detail.splitlines() and mark not in observation
    assert [line for line in detail.splitlines() if not line.startswith(prefix)] == [
        line for line in baseline_detail.splitlines() if not line.startswith(prefix)
    ]
    finalized = "Finalized 1h close" if language == "en" else "Giá đóng nến 1h đã chốt"
    unavailable = (
        "Previous frozen 1h reference: unavailable."
        if language == "en"
        else "Mốc 1h cố định từ báo cáo trước: chưa có dữ liệu."
    )
    assert f"{finalized} {source.series[2].candles[-1].close:f}." in observation
    assert unavailable in observation


@pytest.mark.parametrize(
    "fault",
    [
        "absent",
        "stale",
        "future",
        "outside_run_window",
        "stale_at_watch",
        "duplicate_rows",
        "duplicate_marks",
        "unknown_time",
        "before_close",
        "equal_close",
        "asset",
        "endpoint",
        "unknown_endpoint_policy",
        "snapshot_symbol",
        "metric_symbol",
        "source",
        "zero",
        "missing_value",
        "unit",
        "historical",
        "date",
        "prior_run_date",
    ],
)
def test_ineligible_mark_is_unavailable_without_changing_watch(
    fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _snapshot("BTC")
    context = _context(source)
    row = context.snapshots[0]
    mark = row.metrics[0]
    last = source.series[2].candles[-1]
    match fault:
        case "absent":
            context = context.model_copy(update={"snapshots": ()})
        case "stale":
            row = row.model_copy(update={"fetched_at": row.fetched_at + timedelta(minutes=3)})
        case "future":
            mark = mark.model_copy(update={"observed_at": row.fetched_at + timedelta(seconds=1)})
        case "outside_run_window":
            assert source.observable_at is not None
            collected = source.observable_at + timedelta(minutes=16)
            row = row.model_copy(update={"fetched_at": collected, "observed_at": collected})
            mark = mark.model_copy(update={"observed_at": collected})
        case "stale_at_watch":
            assert source.observable_at is not None
            collected = source.observable_at - timedelta(minutes=3)
            row = row.model_copy(update={"fetched_at": collected, "observed_at": collected})
            mark = mark.model_copy(update={"observed_at": collected})
        case "duplicate_rows" | "duplicate_marks" | "prior_run_date":
            pass
        case "unknown_time":
            mark = mark.model_copy(update={"observed_at": None})
        case "before_close" | "equal_close":
            observed = last.close_time - timedelta(seconds=1 if fault == "before_close" else 0)
            mark = mark.model_copy(update={"observed_at": observed})
            row = row.model_copy(update={"fetched_at": observed + timedelta(seconds=2)})
        case "asset":
            context = context.model_copy(update={"asset": "ETH"})
        case "endpoint":
            row = row.model_copy(update={"endpoint": row.endpoint.replace("BTCUSDT", "ETHUSDT")})
        case "unknown_endpoint_policy":
            monkeypatch.setattr(
                "tradingagents.dataflows.futures_live_mark.endpoints", lambda *_: ()
            )
        case "snapshot_symbol":
            row = row.model_copy(update={"coverage": "ETHUSDT"})
        case "metric_symbol":
            mark = mark.model_copy(update={"coverage": "ETHUSDT"})
        case "source":
            row = row.model_copy(update={"source": "deribit", "venue": "Deribit"})
        case "zero":
            mark = mark.model_copy(update={"value": Decimal(0)})
        case "missing_value":
            mark = mark.model_copy(update={"value": None})
        case "unit":
            mark = mark.model_copy(update={"unit": "USD"})
        case "historical":
            source = source.model_copy(update={"as_of": source.cutoff, "server_time": None})
        case "date":
            row = row.model_copy(update={"fetched_at": row.fetched_at + timedelta(days=1)})
            assert mark.observed_at is not None
            mark = mark.model_copy(update={"observed_at": mark.observed_at + timedelta(days=1)})
    if fault != "absent":
        index = mark.model_copy(update={"name": "index_price", "value": Decimal("46000")})
        metrics = (mark, index, mark) if fault == "duplicate_marks" else (mark, index)
        row = row.model_copy(update={"metrics": metrics})
        context = context.model_copy(
            update={"snapshots": (row,) * (2 if fault == "duplicate_rows" else 1)}
        )
    state = _state(source, context)
    baseline = _state(source, None)
    if fault == "prior_run_date":
        state["trade_date"] = baseline["trade_date"] = "2024-04-30"

    report = decision_summary(state)
    evidence = prepare_outlook_input(source, evaluate_watch(source), state).context

    assert evidence.price_reference is not None
    assert evidence.price_reference.source == "binance_usdm_closed_bar"
    assert evidence.price_reference.observed_at == last.close_time
    assert {item.name for item in evidence.binance_usdm_context}.isdisjoint(
        {"mark_price", "mark_index_basis_pct"}
    )
    assert report == decision_summary(baseline)
    assert "- Later mark: unavailable." in report
    assert "Watch status (1d/4h/1h): ok/ok/ok" in report


def test_fresh_mark_does_not_require_all_watch_timeframes_healthy() -> None:
    source = _snapshot("BTC")
    daily, four, hour = source.series
    source = source.model_copy(
        update={"series": (daily, four.model_copy(update={"candles": four.candles[:-3]}), hour)}
    )

    assert source.observable_at is not None
    collected = source.observable_at + timedelta(minutes=15)
    observed = collected + timedelta(milliseconds=461)
    verified = collected + timedelta(milliseconds=1071)
    (row,) = _context(source).snapshots
    (mark,) = row.metrics
    context = LiveCryptoContext(
        asset="BTC",
        snapshots=(
            LiveSourceSnapshot(
                **{
                    **row.model_dump(),
                    "fetched_at": collected,
                    "observed_at": observed,
                    "premium_index_server_time": verified,
                    "metrics": (mark.model_copy(update={"observed_at": observed}),),
                }
            ),
        ),
    )
    state = _state(source, context)

    report = decision_summary(state)
    evidence = prepare_outlook_input(source, evaluate_watch(source), state).context

    assert "Watch status (1d/4h/1h): ok/stale/ok" in report
    assert "46556.40 − 46374.60 = 181.80 USDT" in report
    assert evidence.price_reference is not None
    assert evidence.price_reference.source == "binance_usdm_mark"
    assert evidence.price_reference.premium_index_server_time == verified
