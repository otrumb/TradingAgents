import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import RunnableConfig

from tradingagents.agents.analysts.news_analyst import create_news_analyst
from tradingagents.dataflows.config import run_config
from tradingagents.dataflows.crypto_spot_models import (
    CompletedDailyCandle,
    IntradayPrice,
    SpotPriceContext,
)
from tradingagents.reporting import write_report_tree


@pytest.mark.parametrize("kind", ["absent", "empty", "daily", "intraday", "historical"])
def test_news_receives_only_supplied_typed_price_and_clock(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    retrieved = datetime(2026, 12, 20, 6, 37, tzinfo=UTC)
    opening = datetime(2026, 12, 19, tzinfo=UTC)
    historical = kind == "historical"
    candle = CompletedDailyCandle(
        asset="BTC",
        symbol="BTCUSDT",
        retrieved_at=retrieved,
        server_time=None if historical else retrieved,
        analysis_date=opening.date() if historical else None,
        finality_lag_ms=0 if historical else 5000,
        cutoff=opening + timedelta(days=1) if historical else retrieved - timedelta(seconds=5),
        open_time=opening,
        close_time=opening + timedelta(days=1, milliseconds=-1),
        open="46000",
        high="48000",
        low="45000",
        close="47076.66",
        volume="100",
    )
    spot = SpotPriceContext(
        asset="BTC",
        semantics="historical_finalized" if historical else "current_run_only",
        analysis_date=opening.date() if historical else None,
        daily_candles=(candle,) if kind in {"daily", "historical"} else (),
        intraday=IntradayPrice(
            asset="BTC",
            symbol="BTCUSDT",
            retrieved_at=retrieved,
            server_time=None,
            price="47123.45",
        )
        if kind == "intraday"
        else None,
    )
    captured: list[list[BaseMessage]] = []

    def invoke(
        self: FakeListChatModel, prompt: ChatPromptValue, config: RunnableConfig | None = None
    ) -> AIMessage:
        captured.append(prompt.messages)
        return AIMessage(content="Assessment")

    monkeypatch.setattr(FakeListChatModel, "bind_tools", lambda self, tools: self)
    monkeypatch.setattr(FakeListChatModel, "invoke", invoke)
    headline = HumanMessage(content="Undated headline: BTC revisits 43000-45000.")
    state = {
        "trade_date": "2026-12-19" if historical else "2026-12-20",
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "crypto_report": "Unverified commentary price 99999, timestamp 2099-01-01.",
        "messages": [headline],
    }
    if kind != "absent":
        state["crypto_market_data"] = spot.model_dump_json()

    with run_config({"output_language": "English"}):
        create_news_analyst(FakeListChatModel(responses=["unused"]))(state)

    payload = json.loads(captured[0][1].text.split("\n", 1)[1])
    assert payload == (None if kind == "absent" else json.loads(spot.summary().model_dump_json()))
    assert "99999" not in captured[0][1].text
    assert "2099-01-01" not in captured[0][1].text
    assert captured[0][-1] == headline
    if kind in {"daily", "historical"}:
        assert payload["latest_finalized"]["close"] == "47076.66"
        assert datetime.fromisoformat(payload["latest_finalized"]["close_time"]) == (
            opening + timedelta(days=1, milliseconds=-1)
        )
        assert payload["latest_finalized"]["retrieved_at"] == "2026-12-20T06:37:00Z"
    if kind == "intraday":
        assert payload["latest_finalized"] is None
        assert payload["intraday"]["observed_at"] is None
        assert payload["intraday_quality"] == "unknown"


def test_saved_news_rerender_preserves_original_appendix_bytes(tmp_path: Path) -> None:
    source = "Headline event context: BTC 43000-45000; date unknown.  \r\n\tEnd.\r\n"
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "trade_date": "2026-12-20",
        "news_report": source,
    }
    saved = tmp_path / "state.json"
    saved.write_text(json.dumps(state), encoding="utf-8")
    write_report_tree(state, "BTC-USD", tmp_path, html=False)
    appendix = tmp_path / "1_analysts" / "news.md"
    original = appendix.read_bytes()

    write_report_tree(
        json.loads(saved.read_text(encoding="utf-8")), "BTC-USD", tmp_path, html=False
    )

    assert appendix.read_bytes() == original
    assert original in (tmp_path / "full_research.md").read_bytes()
