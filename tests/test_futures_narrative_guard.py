import json

import pytest

from tests.test_report_futures_outlook import state_for_outlook
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook
from tradingagents.report_composition import structured_parts
from tradingagents.report_futures_outlook import render_outlook


@pytest.mark.parametrize(
    ("prose", "allowed"),
    [
        ("Vào Long ngay.", False),
        ("Mở vị thế Long ngay.", False),
        ("Mở Short ngay lập tức!", False),
        ("Mở lệnh ngay khi giá hồi.", False),
        ("Nếu giá hồi thì hãy mở Short.", False),
        ("Mua BTC.", False),
        ("Buy now.", False),
        ("Please open a short position now.", False),
        ("Go long immediately.", False),
        ("Liquidity is thin; enter short now.", False),
        ("Resistance at 98765 USDT.", False),
        ("Recovery has 80% probability.", False),
        ("Use leverage.", False),
        ("Dùng đòn bẩy.", False),
        ("Nến 1h đóng lúc 00:37 UTC.", False),
        ("Wait for EMA200.", False),
        ("Chờ xác nhận tại EMA20.", True),
        ("Watch EMA50, RSI14 and ATR14 on 4h and 1–7d.", True),
        ("Lực bán còn mạnh, Long chưa có xác nhận.", True),
        ("Chỉ cân nhắc Long nếu vùng vẫn giữ. Không đuổi giá nếu không quay lại.", True),
        ("Buy pressure is fading. Consider a short only if support fails.", True),
        ("Sell-side pressure remains high. Open interest rose.", True),
        ("Do not buy the breakout. Wait for a retest.", True),
        ("Không vào Long ngay; chờ xác nhận tại EMA20.", True),
    ],
)
def test_structured_futures_report_and_optional_opportunity_apply_same_lexical_guard(
    prose: str, allowed: bool
) -> None:
    state = state_for_outlook()
    raw = json.loads(state["crypto_futures_outlook_data"])
    raw["rationale"] = f"Market remains mixed. {prose} Confirmation still matters."
    raw["primary_scenario"]["rationale"] = f"Demand remains patchy. {prose}"
    raw["counter_scenario"]["rationale"] = f"Supply remains elevated. {prose}"
    raw["horizons"] = {"near_1_4h": prose, "session_4_24h": None, "swing_1_7d": None}
    raw["opportunity"] = {"quality": "conditional", "priority": "long", "rationale": prose}
    state["crypto_futures_outlook_data"] = json.dumps(raw)

    rendered = "\n".join(
        text for _, _, sections in structured_parts(state, "vi") for _, _, text in sections
    )
    outlook = FuturesReferenceOutlook.model_validate_json(state["crypto_futures_outlook_data"])

    assert "WAIT" in rendered and "Market remains mixed." in rendered
    assert rendered.count(prose) == (5 if allowed else 0)
    assert ("Confirmation still matters." in rendered) is allowed
    assert outlook.status == "available"
    assert (outlook.opportunity is not None) is allowed
    assert prose not in render_outlook(outlook, "en")
    assert prose not in render_outlook(outlook, "vi")
