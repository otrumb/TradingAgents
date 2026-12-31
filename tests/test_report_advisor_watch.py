from decimal import Decimal
from pathlib import Path

import pytest

from tests.test_futures_outlook import snapshot
from tradingagents.agents.schemas import SpotAdvisor
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.reporting import write_report_tree


@pytest.mark.parametrize(
    "language,expected",
    [
        (
            "English",
            (
                "- Latest finalized 1h close: 51,006.10 USDT.",
                "- Verified 1h check: close above 51,006.10 USDT (met).",
                "- Verified 1h check: close below 51,004.10 USDT (not met).",
            ),
        ),
        (
            "Vietnamese",
            (
                "- Giá đóng nến 1h mới nhất: 51.006,10 USDT.",
                "- Mốc 1h đã kiểm chứng: đóng trên 51.006,10 USDT (đạt).",
                "- Mốc 1h đã kiểm chứng: đóng dưới 51.004,10 USDT (chưa đạt).",
            ),
        ),
    ],
)
def test_saved_advisor_localizes_watch_prices_without_rounding_the_check(
    tmp_path: Path, language: str, expected: tuple[str, ...]
) -> None:
    source = snapshot()
    daily, four, hourly = source.series
    candles = tuple(
        candle.model_copy(
            update={
                "open": Decimal("51005.096"),
                "high": Decimal("51006.096"),
                "low": Decimal("51004.096"),
                "close": Decimal("51005.096"),
            }
        )
        for candle in hourly.candles
    )
    latest = candles[-1].model_copy(
        update={"close": Decimal("51006.101"), "high": Decimal("51007.00")}
    )
    source = source.model_copy(
        update={
            "series": (daily, four, hourly.model_copy(update={"candles": (*candles[:-1], latest)}))
        }
    )
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "spot_advisor_data": SpotAdvisor(rationale="Liquidity remains shallow.").model_dump_json(),
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": evaluate_watch(source).model_dump_json(),
    }

    saved = write_report_tree(state, "BTC-USD", tmp_path, settings={"output_language": language})

    assert set(expected) <= set(saved.read_text(encoding="utf-8").splitlines())
