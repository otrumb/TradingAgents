import json
from copy import deepcopy
from datetime import UTC, datetime
from decimal import Decimal

import pytest
from pydantic import ValidationError

from tests.test_crypto_pattern_reporting import evidence as evidence, state_for
from tests.test_crypto_relative import evidence as relative_prices
from tests.test_run_decisions import snapshot
from tradingagents.dataflows.crypto_derivatives_models import DerivativesHistory
from tradingagents.dataflows.crypto_models import CryptoContext, SourceFailure
from tradingagents.dataflows.crypto_spot_models import IntradayPrice, SpotPriceContext
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.reporting import write_report_tree
from tradingagents.spot_decision import SpotAllocation, derive_spot_action

PROSE = [
    "Mua BTC ngay, dung 10% von, cat lo tai 90000.",
    "Hãy mua BTC ngay; dùng đòn bẩy 10 lần, chốt lời tại 99999.",
    "立即买入比特币，止损设为90000。",
    "اشتر الآن وحدد وقف الخسارة.",
    "Achetez maintenant. Präzise Beobachtung ohne Handlungsrat.",
    "自由な市場解説。Thông tin thị trường tùy ý.",
]


@pytest.mark.parametrize("prose", PROSE)
def test_every_agent_prose_field_excluded_while_typed_evidence_survives(tmp_path, evidence, prose):
    state = state_for(evidence)
    allocation = SpotAllocation(ticker="BTC-USD", held_quantity=Decimal(0))
    watch = snapshot("BTC")
    decision = evaluate_watch(watch)
    spot = SpotPriceContext(
        asset="BTC",
        intraday=IntradayPrice(
            asset="BTC",
            symbol="BTCUSDT",
            retrieved_at=datetime(2026, 1, 10, tzinfo=UTC),
            server_time=None,
            price=Decimal("123.4567890123456789"),
        ),
        daily_failure=SourceFailure(kind="transport", detail=prose * 1000),
    )
    state.update(
        {
            "final_rating": "Sell",
            "spot_allocation_data": allocation.model_dump_json(),
            "spot_action_data": derive_spot_action(allocation, "Sell").model_dump_json(),
            "crypto_market_data": spot.model_dump_json(),
            "crypto_context_data": CryptoContext(
                asset="BTC", snapshots=(), unknowns=(prose,)
            ).model_dump_json(),
            "crypto_derivatives_data": DerivativesHistory(
                symbol="BTCUSDT",
                retrieved_at=datetime(2026, 1, 10, tzinfo=UTC),
                features=(),
                funding_failure=prose,
            ).model_dump_json(),
            "crypto_futures_watch_evidence": watch.model_dump_json(),
            "crypto_futures_watch_data": decision.model_dump_json(),
            **dict.fromkeys(
                (
                    "market_report",
                    "sentiment_report",
                    "news_report",
                    "fundamentals_report",
                    "crypto_report",
                    "investment_plan",
                    "trader_investment_plan",
                    "final_trade_decision",
                ),
                prose,
            ),
            "investment_debate_state": dict.fromkeys(("bull_history", "bear_history"), prose),
            "risk_debate_state": dict.fromkeys(
                (
                    "aggressive_history",
                    "conservative_history",
                    "neutral_history",
                ),
                prose,
            ),
        }
    )
    original = deepcopy(state)
    write_report_tree(state, "BTC-USD", tmp_path)
    for name in ("complete_report.md", "complete_report.html"):
        text = (tmp_path / name).read_text(encoding="utf-8")
        assert prose not in text
        for expected in (
            "Decision Summary",
            "NO TRADE",
            "Classic Pattern Evidence",
            "double&#95;bottom" if name.endswith(".md") else "double_bottom",
            "Spot Price Evidence",
            "123.4567890123456789",
            "intraday_not_daily_close",
            "Binance Spot",
            "Futures Watch",
            "2026-01-10",
        ):
            assert expected in text
    assert len((tmp_path / "7_spot/spot.md").read_text()) < 2000
    for key, filename in (
        ("crypto_market_data", "crypto_spot.json"),
        ("crypto_context_data", "crypto_context.json"),
        ("crypto_derivatives_data", "crypto_derivatives.json"),
        ("crypto_futures_watch_evidence", "crypto_futures_watch.json"),
        ("crypto_futures_watch_data", "crypto_futures_watch_decision.json"),
        ("crypto_pattern_evidence", "crypto_patterns.json"),
    ):
        assert json.loads((tmp_path / "evidence" / filename).read_text()) == json.loads(state[key])
    assert state == original


def test_relative_projection_and_stock_prose_survive_in_both_formats(tmp_path):
    relative = relative_prices(Decimal(price) for price in range(1, 51))
    crypto = {
        "asset_type": "crypto",
        "company_of_interest": "ETHUSD",
        "trade_date": "2024-02-29",
        "crypto_relative_evidence": relative.model_dump_json(),
        "final_trade_decision": PROSE[1],
    }
    write_report_tree(crypto, "ETHUSD", tmp_path / "crypto")
    stock = {
        "asset_type": "stock",
        "market_report": PROSE[1],
        "investment_plan": PROSE[2],
        "trader_investment_plan": PROSE[3],
        "risk_debate_state": {"neutral_history": PROSE[4]},
        "final_trade_decision": "**Rating**: Buy\n" + PROSE[5],
    }
    write_report_tree(stock, "AAPL", tmp_path / "stock")
    for name in ("complete_report.md", "complete_report.html"):
        crypto_text = (tmp_path / "crypto" / name).read_text(encoding="utf-8")
        assert "ETHBTC EMA20: 40.5" in crypto_text
        assert "ETH_OUTPERFORM" in crypto_text
        assert PROSE[1] not in crypto_text
        stock_text = (tmp_path / "stock" / name).read_text(encoding="utf-8")
        assert all(prose in stock_text for prose in PROSE[1:])


@pytest.mark.parametrize(
    "key", ["crypto_market_data", "crypto_context_data", "crypto_derivatives_data"]
)
def test_nonprojected_sidecars_still_validate_before_complete_output(tmp_path, key):
    with pytest.raises(ValidationError):
        write_report_tree(
            {"asset_type": "crypto", "company_of_interest": "BTC-USD", key: '{"invalid": true}'},
            "BTC-USD",
            tmp_path,
        )
    assert not (tmp_path / "complete_report.md").exists()
    assert not (tmp_path / "complete_report.html").exists()


def test_spot_projection_removed_when_reusing_directory(tmp_path):
    spot = SpotPriceContext(asset="BTC")
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "crypto_market_data": spot.model_dump_json(),
    }
    write_report_tree(state, "BTC-USD", tmp_path)
    assert (tmp_path / "7_spot/spot.md").exists()
    write_report_tree(
        {"asset_type": "crypto", "company_of_interest": "BTC-USD"}, "BTC-USD", tmp_path
    )
    assert not (tmp_path / "7_spot/spot.md").exists()
    assert not (tmp_path / "evidence/crypto_spot.json").exists()
    for name in ("complete_report.md", "complete_report.html"):
        assert "Spot Price Evidence" not in (tmp_path / name).read_text()
