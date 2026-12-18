import json
from datetime import UTC, datetime
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from tradingagents.graph.propagation import Propagator
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.portfolio import PortfolioContext


@pytest.mark.parametrize("historical", [False, True])
def test_run_collects_public_spot_once_per_asset_before_render(monkeypatch, historical):
    import tradingagents.graph.trading_graph as module
    import tradingagents.portfolio_runtime as runtime

    now = datetime(2026, 8, 14, 12, tzinfo=UTC)

    class Clock(datetime):
        @staticmethod
        def now(tz):
            return now

    monkeypatch.setattr(module, "datetime", Clock)
    monkeypatch.setattr(runtime, "datetime", Clock)
    from tradingagents.dataflows.crypto_watch_models import WatchSeries, WatchSnapshot

    def watch(request):
        cutoff = request.as_of or now
        return WatchSnapshot(
            asset=request.asset,
            symbol=f"{request.asset}USDT",
            cutoff=cutoff,
            observable_at=cutoff,
            as_of=cutoff,
            server_time=None,
            series=tuple(WatchSeries(interval=i) for i in ("1d", "4h", "1h")),
        )

    monkeypatch.setattr("tradingagents.graph.run_decisions.collect_watch", watch)
    calls = []
    opened = int(datetime(2026, 8, 12, tzinfo=UTC).timestamp()) * 1000

    def send(session, request, **kwargs):
        url = urlsplit(request.url)
        symbol = parse_qs(url.query).get("symbol", [None])[0]
        calls.append((url.path, symbol))
        payloads = {
            "/api/v3/time": {"serverTime": int(now.timestamp()) * 1000},
            "/api/v3/klines": [
                [
                    opened,
                    "100",
                    "120",
                    "90",
                    "110",
                    "20",
                    opened + 86400000 - 1,
                    "2000",
                    10,
                    "10",
                    "1000",
                    "0",
                ]
            ],
            "/api/v3/ticker/price": {"symbol": symbol, "price": "115"},
        }
        if historical:
            assert parse_qs(url.query)["endTime"] == [str(opened + 2 * 86400000 - 1)]
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(payloads[url.path]).encode()
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    graph = object.__new__(TradingAgentsGraph)
    graph.propagator = Propagator()
    graph.resolve_instrument_context = lambda *args: ""
    book = PortfolioContext.model_validate(
        {
            "currency": "USD",
            "cash": 1000,
            "positions": [
                {"ticker": "BTCUSD", "quantity": 1},
                {"ticker": "BTCUSDT", "quantity": 2},
                {"ticker": "ETHUSD", "quantity": 1},
                {"ticker": "SOLUSD", "quantity": 1},
            ],
        }
    )
    before = book.model_dump_json()

    state = graph.create_run_state(
        "BTC-USD", "2026-08-13" if historical else "2026-08-14", "crypto", book
    )

    expected = (
        [("/api/v3/klines", "BTCUSDT")]
        if historical
        else [
            call
            for asset in ("BTC", "ETH", "SOL")
            for call in (
                ("/api/v3/time", None),
                ("/api/v3/klines", f"{asset}USDT"),
                ("/api/v3/ticker/price", f"{asset}USDT"),
            )
        ]
    )
    assert calls == expected
    spot = json.loads(state["crypto_market_data"])
    assert len(spot["daily_candles"]) == 1
    valuation = json.loads(state["portfolio_context"].split("): ")[-1])
    assert len(valuation["marks"]) == (0 if historical else 3)
    assert book.model_dump_json() == before


@pytest.mark.parametrize("historical", [False, True])
def test_eth_relative_collected_once_and_resume_zero_refetch(monkeypatch, historical):
    import tradingagents.graph.trading_graph as module
    from tradingagents.dataflows.crypto_models import SourceFailure
    from tradingagents.dataflows.crypto_relative_models import RelativePriceContext
    from tradingagents.dataflows.crypto_spot_models import SpotPriceContext

    calls = []
    failure = SourceFailure(kind="transport", detail="offline")

    def collect(request):
        calls.append(request)
        return RelativePriceContext(
            analysis_date=request.analysis_date,
            semantics="historical_finalized" if request.analysis_date else "current_run_only",
            daily_failure=failure,
            intraday_failure=None if request.analysis_date else failure,
        )

    def spot(request):
        return SpotPriceContext(
            asset="ETH",
            analysis_date=request.analysis_date,
            semantics="historical_finalized" if request.analysis_date else "current_run_only",
            daily_failure=failure,
            intraday_failure=None if request.analysis_date else failure,
        )

    monkeypatch.setattr(module, "collect_relative_prices", collect)
    monkeypatch.setattr(module, "collect_spot_prices", spot)
    monkeypatch.setattr(module, "initialize_decisions", lambda state, *args, **kwargs: state)
    graph = object.__new__(TradingAgentsGraph)
    graph.propagator = Propagator()
    graph.resolve_instrument_context = lambda *args: ""
    day = "2024-02-29" if historical else datetime.now(UTC).date().isoformat()

    state = graph.create_run_state("ETHUSD", day, "crypto")
    graph._resuming = True
    resumed = graph.create_run_state("ETHUSD", day, "crypto")

    assert resumed is None and len(calls) == 1
    assert str(calls[0].analysis_date) == (day if historical else "None")
    assert json.loads(state["crypto_relative_evidence"])["symbol"] == "ETHBTC"
    assert state["relative_bias_7d"] == "REVIEW"


def test_current_eth_analysts_reuse_run_spot_without_duplicate_provider_reads(monkeypatch):
    import tradingagents.graph.trading_graph as module
    from tradingagents.agents import tools
    from tradingagents.agents.analysts import crypto_analyst
    from tradingagents.dataflows.crypto_models import CryptoContext

    now = datetime(2026, 8, 14, 12, tzinfo=UTC)

    class Clock(datetime):
        @staticmethod
        def now(tz):
            return now

    monkeypatch.setattr(module, "datetime", Clock)
    monkeypatch.setattr(crypto_analyst, "datetime", Clock)
    monkeypatch.setattr(module, "initialize_decisions", lambda state, *args, **kwargs: state)
    monkeypatch.setattr(
        "tradingagents.dataflows.crypto_context.collect_crypto_context",
        lambda request: CryptoContext(asset=request.asset, snapshots=()),
    )
    calls = []
    opened = int(datetime(2026, 8, 12, tzinfo=UTC).timestamp()) * 1000

    def send(session, request, **kwargs):
        url = urlsplit(request.url)
        symbol = parse_qs(url.query).get("symbol", [None])[0]
        calls.append((url.path, symbol))
        payload = {
            "/api/v3/time": {"serverTime": int(now.timestamp()) * 1000},
            "/api/v3/klines": [
                [
                    opened,
                    "100",
                    "120",
                    "90",
                    "110",
                    "20",
                    opened + 86400000 - 1,
                    "2000",
                    10,
                    "10",
                    "1000",
                    "0",
                ]
            ],
            "/api/v3/ticker/price": {"symbol": symbol, "price": "115"},
        }
        response = requests.Response()
        response.status_code = 200
        response.request = request
        response._content = json.dumps(payload[url.path]).encode()
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    graph = object.__new__(TradingAgentsGraph)
    graph.propagator = Propagator()
    graph.resolve_instrument_context = lambda *args: ""

    state = graph.create_run_state("ETH-USD", now.date().isoformat(), "crypto")
    before_analysts = tuple(calls)
    tools.get_verified_market_snapshot.func(
        "ETH-USD",
        now.date().isoformat(),
        trade_date=now.date().isoformat(),
        asset_type="crypto",
        crypto_market_data=state["crypto_market_data"],
    )
    crypto_analyst.collect_crypto_report(
        "ETH-USD", now.date().isoformat(), state["crypto_market_data"]
    )

    assert (
        calls
        == list(before_analysts)
        == [
            ("/api/v3/time", None),
            ("/api/v3/klines", "ETHUSDT"),
            ("/api/v3/ticker/price", "ETHUSDT"),
            ("/api/v3/time", None),
            ("/api/v3/klines", "ETHBTC"),
            ("/api/v3/ticker/price", "ETHBTC"),
        ]
    )
