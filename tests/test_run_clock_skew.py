import json
from datetime import UTC, datetime, timedelta
from urllib.parse import urlsplit

import pytest
import requests

from tradingagents.dataflows import crypto_spot
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_pattern_models import CryptoPatternEvidence
from tradingagents.dataflows.crypto_spot_models import SpotPriceRequest
from tradingagents.graph import run_decisions, trading_graph
from tradingagents.graph.propagation import Propagator
from tradingagents.graph.trading_graph import TradingAgentsGraph

MIDNIGHT = datetime(2026, 12, 5, tzinfo=UTC)
SPOT_CLOCK = MIDNIGHT + timedelta(seconds=10)
PERPETUAL_CLOCK = MIDNIGHT + timedelta(seconds=20)


@pytest.fixture
def startup(monkeypatch):
    calls = []

    def send(session, request, **kwargs):
        url = urlsplit(request.url)
        calls.append((url.netloc, url.path))
        opened = int((MIDNIGHT - timedelta(days=1)).timestamp() * 1000)
        payload = {
            "serverTime": int(
                (SPOT_CLOCK if url.path == "/api/v3/time" else PERPETUAL_CLOCK).timestamp() * 1000
            )
        }
        if url.path.endswith("klines"):
            payload = [
                [
                    opened,
                    "100",
                    "110",
                    "90",
                    "100",
                    "1",
                    opened + 86400000 - 1,
                    "100",
                    1,
                    "1",
                    "100",
                    "0",
                ],
                [
                    opened + 86400000,
                    "100",
                    "110",
                    "90",
                    "100",
                    "1",
                    opened + 172800000 - 1,
                    "100",
                    1,
                    "1",
                    "100",
                    "0",
                ],
            ]
        elif url.path.endswith("ticker/price"):
            payload = {"symbol": "BTCUSDT", "price": "100"}
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(payload).encode()
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    monkeypatch.setattr(trading_graph, "get_current_date", lambda: "2026-12-05")
    graph = object.__new__(TradingAgentsGraph)
    graph.propagator = Propagator()
    graph.resolve_instrument_context = lambda *args: ""
    return graph, calls


@pytest.mark.parametrize("offset", [-2, 30])
def test_current_startup_uses_spot_clock_when_host_behind(monkeypatch, startup, offset):
    host_time = MIDNIGHT + timedelta(seconds=offset)

    class HostClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return host_time

    class RunClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return MIDNIGHT + timedelta(minutes=1)

    monkeypatch.setattr(crypto_spot, "datetime", HostClock)
    monkeypatch.setattr(trading_graph, "datetime", RunClock)
    graph, _ = startup

    state = graph.create_run_state("BTC-USD", "2026-12-05", "crypto")

    spot = json.loads(state["crypto_market_data"])
    evidence = CryptoPatternEvidence.model_validate_json(state["crypto_pattern_evidence"])
    assert len(spot["daily_candles"]) == 1
    assert datetime.fromisoformat(spot["daily_candles"][0]["retrieved_at"]) == host_time
    assert evidence.streams[0].provenance.retrieved_at == max(host_time, SPOT_CLOCK)
    assert all(s.provenance.retrieved_at == PERPETUAL_CLOCK for s in evidence.streams[1:])
    assert evidence.streams[0].last_bar_at == MIDNIGHT - timedelta(milliseconds=1)


@pytest.mark.parametrize("offset", [-2, 30])
def test_historical_observation_keeps_host_clock(monkeypatch, startup, offset):
    host_time = MIDNIGHT + timedelta(seconds=offset)

    class HostClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return host_time

    monkeypatch.setattr(crypto_spot, "datetime", HostClock)
    spot = crypto_spot.collect_spot_prices(
        SpotPriceRequest(asset="BTC", analysis_date="2026-12-04")
    )
    assert len(spot.daily_candles) == 1
    assert spot.daily_candles[0].server_time is None
    state = Propagator().create_initial_state("BTC-USD", "2026-12-04", "crypto")
    if offset < 0:
        with pytest.raises(ContextContractError, match="pattern observation before close"):
            run_decisions.initialize_decisions(state, None, (spot,), current=False)
    else:
        run_decisions.initialize_decisions(state, None, (spot,), current=False)
        evidence = CryptoPatternEvidence.model_validate_json(state["crypto_pattern_evidence"])
        assert evidence.streams[0].provenance.retrieved_at == host_time
        assert all(s.provenance.retrieved_at == MIDNIGHT for s in evidence.streams[1:])


def test_local_next_day_rejected_before_future_evidence(monkeypatch, startup):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return MIDNIGHT - timedelta(hours=1)

    monkeypatch.setattr(trading_graph, "datetime", Clock)
    monkeypatch.setattr(trading_graph, "get_current_date", lambda: "2026-12-05")
    graph, calls = startup
    with pytest.raises(ValueError, match="future UTC"):
        graph.create_run_state("BTC-USD", "2026-12-05", "crypto")
    assert calls == []
