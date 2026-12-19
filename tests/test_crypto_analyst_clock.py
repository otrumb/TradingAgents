import json
from datetime import UTC, datetime, timedelta

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from tradingagents.agents.analysts import crypto_analyst
from tradingagents.agents.context import get_instrument_context_from_state
from tradingagents.dataflows import crypto_context
from tradingagents.dataflows.config import run_config
from tradingagents.dataflows.crypto_models import Metric, SourceSnapshot
from tradingagents.dataflows.crypto_spot_models import (
    CryptoAnalystContext,
    IntradayPrice,
    SpotPriceContext,
)
from tradingagents.graph.propagation import Propagator


@pytest.mark.parametrize("language", ["English", "Vietnamese"])
def test_model_prompt_and_downstream_preserve_recorded_clock_and_typed_quality(
    monkeypatch: pytest.MonkeyPatch,
    language: str,
) -> None:
    fetched = datetime(2026, 12, 18, 6, 37, tzinfo=UTC)

    class EarlierClock(datetime):
        @classmethod
        def now(cls, tz=UTC) -> datetime:
            return fetched.replace(hour=0, minute=0).astimezone(tz)

    evidence = CryptoAnalystContext(
        asset="BTC",
        snapshots=(
            SourceSnapshot(
                source="binance",
                venue="Binance USD-M Futures",
                endpoint="https://fapi.binance.com/fapi/v1/openInterest?symbol=BTCUSDT",
                fetched_at=fetched,
                observed_at=fetched - timedelta(seconds=30),
                resolution="instant",
                coverage="BTCUSDT",
                metrics=tuple(
                    Metric(
                        name=name,
                        value="1",
                        unit="base asset",
                        observed_at=stamp,
                        resolution="instant",
                        coverage="BTCUSDT",
                    )
                    for name, stamp in (
                        ("open_interest", fetched - timedelta(seconds=30)),
                        ("untimed", None),
                        ("ahead", fetched + timedelta(seconds=1)),
                    )
                ),
            ),
        ),
        spot_prices=SpotPriceContext(
            asset="BTC",
            intraday=IntradayPrice(
                asset="BTC", symbol="BTCUSDT", retrieved_at=fetched, server_time=None, price="123"
            ),
        ),
    )
    monkeypatch.setattr(crypto_analyst, "datetime", EarlierClock)
    monkeypatch.setattr(crypto_context, "collect_crypto_context", lambda request: evidence)
    received: list[list[SystemMessage | HumanMessage]] = []

    def invoke(self: FakeListChatModel, messages: list[SystemMessage | HumanMessage]) -> AIMessage:
        received.append(messages)
        return AIMessage(content="Assessment")

    monkeypatch.setattr(FakeListChatModel, "invoke", invoke)
    state = Propagator().create_initial_state(
        "BTC-USD", "2026-12-18", "crypto", crypto_market_data=evidence.spot_prices.model_dump_json()
    )

    with run_config({"output_language": language}):
        result = crypto_analyst.create_crypto_analyst(FakeListChatModel(responses=["unused"]))(
            state
        )

    system = received[0][0].text
    payload = json.loads(received[0][1].text.split("\n", 2)[-1])
    assert crypto_analyst._EVIDENCE_CLOCK in system
    assert payload["sources"][0]["fetched_at"] == "2026-12-18T06:37:00Z"
    assert payload["sources"][0]["observed_at"] == "2026-12-18T06:36:30Z"
    assert [metric["observed_at"] for metric in payload["sources"][0]["metrics"]] == [
        "2026-12-18T06:36:30Z",
        None,
        "2026-12-18T06:37:01Z",
    ]
    assert [metric["quality"] for metric in payload["sources"][0]["metrics"]] == [
        "fresh",
        "unknown",
        "future",
    ]
    assert payload["spot_prices"]["intraday"]["retrieved_at"] == "2026-12-18T06:37:00Z"
    assert payload["spot_prices"]["intraday"]["observed_at"] is None
    assert payload["spot_prices"]["intraday_quality"] == "unknown"
    clock_header = result["crypto_report"].split("\n\n", 1)[0]
    assert clock_header == (
        crypto_analyst._EVIDENCE_CLOCK_VI
        if language == "Vietnamese"
        else crypto_analyst._EVIDENCE_CLOCK
    )
    assert result["crypto_report"] in get_instrument_context_from_state(state | result)
