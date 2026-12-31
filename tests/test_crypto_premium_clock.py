import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta, tzinfo
from decimal import Decimal

import pytest
import requests

from tests.test_report_futures_mark import _snapshot
from tradingagents.dataflows.crypto_context import endpoints, fetch_snapshot
from tradingagents.dataflows.crypto_live_models import LiveCryptoContext
from tradingagents.dataflows.crypto_models import Asset
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.futures_advisor_evidence import advisor_evidence
from tradingagents.report_futures_mark import current_mark


@pytest.mark.parametrize(
    "asset,skew_ms,clock_ms,latency_ms,expected",
    [
        ("BTC", 461, 1071, 200, "fresh"),
        ("ETH", 484, 917, 200, "fresh"),
        ("BTC", 461, 461, 200, "fresh"),
        ("BTC", 461, 460, 200, "future"),
        ("BTC", 461, None, 200, "future"),
        ("BTC", 461, "1071", 200, "future"),
        ("BTC", 461, 2001, 200, "future"),
        ("BTC", 461, 1071, 2001, "future"),
        ("BTC", 2001, 2100, 200, "future"),
        ("BTC", -120001, None, 200, "stale"),
    ],
)
def test_premium_wire_clock_quality_agrees_with_live_projections(
    monkeypatch: pytest.MonkeyPatch,
    asset: Asset,
    skew_ms: int,
    clock_ms: int | str | None,
    latency_ms: int,
    expected: str,
) -> None:
    watch_snapshot = _snapshot(asset)
    assert watch_snapshot.server_time is not None
    observed = watch_snapshot.server_time + timedelta(seconds=1)
    received = observed - timedelta(milliseconds=skew_ms)
    wall_time = received
    spec = endpoints(asset, received)[0]
    requests_seen: list[str] = []

    class HostClock(datetime):
        @classmethod
        def now(cls, tz: tzinfo = UTC) -> datetime:
            return wall_time.astimezone(tz)

    def send(
        session: requests.Session, request: requests.PreparedRequest, **kwargs: float
    ) -> requests.Response:
        nonlocal wall_time
        assert request.method == "GET"
        assert request.url is not None
        requests_seen.append(request.url)
        response = requests.Response()
        response.status_code = 200
        response.url = request.url
        response.request = request
        if request.url == spec.url:
            payload = {
                "symbol": watch_snapshot.symbol,
                "time": int(observed.timestamp() * 1000),
                "markPrice": "102",
                "indexPrice": "100",
                "lastFundingRate": "0",
            }
        else:
            assert request.url == "https://fapi.binance.com/fapi/v1/time"
            wall_time += timedelta(milliseconds=latency_ms)
            if clock_ms is None:
                raise requests.Timeout
            clock = received + timedelta(milliseconds=int(clock_ms))
            clock_value = int(clock.timestamp() * 1000)
            payload = {"serverTime": str(clock_value) if isinstance(clock_ms, str) else clock_value}
        response._content = json.dumps(payload).encode()
        response._content_consumed = True
        return response

    monkeypatch.setattr("tradingagents.dataflows.crypto_context.datetime", HostClock)
    monkeypatch.setattr(requests.Session, "send", send)
    with requests.Session() as session:
        row = fetch_snapshot(session, spec, timeout=10)

    context = LiveCryptoContext.model_validate_json(
        LiveCryptoContext(asset=asset, snapshots=(row,)).render()
    )
    summary = context.summary().sources[0]
    assert {metric.quality for metric in summary.metrics} == {expected}
    assert row.fetched_at == summary.fetched_at == received
    assert row.observed_at == observed
    assert row.unknowns == (
        ()
        if expected == "fresh"
        else tuple(f"{metric.name} [{watch_snapshot.symbol}]: {expected}" for metric in row.metrics)
    )
    assert requests_seen == [spec.url] + (
        ["https://fapi.binance.com/fapi/v1/time"] if 0 < skew_ms <= 2000 else []
    )

    watch = evaluate_watch(watch_snapshot)
    evidence = advisor_evidence(watch_snapshot, watch, {"crypto_context_data": context.render()})
    mark = current_mark(context, watch_snapshot, observed.date())
    assert evidence.price_reference is not None
    if expected == "fresh":
        assert mark is not None and mark.value == Decimal(102)
        assert mark.observed_at == observed
        assert evidence.price_reference.source == "binance_usdm_mark"
        assert {item.name: item.value for item in evidence.binance_usdm_context} == {
            "mark_price": Decimal(102),
            "index_price": Decimal(100),
            "last_funding_rate": Decimal(0),
            "mark_index_basis_pct": Decimal(2),
        }
        assert all(item.collected_at == received for item in evidence.binance_usdm_context)

        mismatched = row.model_copy(update={"endpoint": spec.url.replace(asset, "XRP")})
        wrong_context = LiveCryptoContext(asset=asset, snapshots=(mismatched,))
        assert {m.quality for m in wrong_context.summary().sources[0].metrics} == {"future"}
        assert current_mark(wrong_context, watch_snapshot, observed.date()) is None
        assert not advisor_evidence(
            watch_snapshot, watch, {"crypto_context_data": wrong_context.render()}
        ).binance_usdm_context

        old_watch = watch.model_copy(update={"observable_at": received - timedelta(minutes=16)})
        assert not advisor_evidence(
            watch_snapshot, old_watch, {"crypto_context_data": context.render()}
        ).binance_usdm_context

        with requests.Session() as session:
            wrong_spec = replace(spec, coverage="XRPUSDT")
            assert fetch_snapshot(session, wrong_spec, timeout=10).failure is not None
        assert requests_seen[-2:] == ["https://fapi.binance.com/fapi/v1/time", spec.url]
    else:
        assert mark is None
        assert evidence.binance_usdm_context == ()
        assert evidence.price_reference.source == "binance_usdm_closed_bar"
