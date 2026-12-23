from decimal import Decimal
from pathlib import Path

import pytest

from tradingagents.agents.schemas import PortfolioRating
from tradingagents.report_decision import decision_summary
from tradingagents.report_language import ReportLanguage
from tradingagents.reporting import write_report_tree
from tradingagents.spot_decision import SpotAllocation, derive_spot_action


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize(
    "held,exposure,gap,reasons,expected_en,expected_vi",
    [
        (
            "4.2236",
            "8447.2",
            None,
            ("missing target_weight",),
            "target gap unknown (missing target_weight)",
            "chưa biết chênh lệch mục tiêu (thiếu target_weight)",
        ),
        ("4.2236", "8447.2", None, (), "target gap unknown", "chưa biết chênh lệch mục tiêu"),
        (
            "4.2236",
            "8447.2",
            None,
            ("missing or conflicting instrument sizing inputs",),
            "target gap unknown",
            "chưa biết chênh lệch mục tiêu",
        ),
        (
            "4.2236",
            None,
            "-100",
            (),
            "current exposure unknown",
            "chưa biết giá trị vị thế hiện tại",
        ),
        (None, "8447.2", "-100", (), "held quantity unknown", "chưa biết khối lượng đang giữ"),
        (
            "0",
            "8447.2",
            "-100",
            (),
            "no positive Spot holding to reduce",
            "không có vị thế Spot dương để giảm",
        ),
        (
            "-1",
            "8447.2",
            "-100",
            (),
            "no positive Spot holding to reduce",
            "không có vị thế Spot dương để giảm",
        ),
        (
            "4.2236",
            "0",
            "-100",
            (),
            "current exposure must be positive",
            "giá trị vị thế hiện tại phải dương",
        ),
        (
            "4.2236",
            "-100",
            "-100",
            (),
            "current exposure must be positive",
            "giá trị vị thế hiện tại phải dương",
        ),
        ("4.2236", "8447.2", "0", (), "no excess above target", "không có phần vượt mục tiêu"),
        ("4.2236", "8447.2", "100", (), "no excess above target", "không có phần vượt mục tiêu"),
    ],
)
def test_underweight_report_explains_actual_no_trade_prerequisite(
    language: ReportLanguage,
    held: str | None,
    exposure: str | None,
    gap: str | None,
    reasons: tuple[str, ...],
    expected_en: str,
    expected_vi: str,
) -> None:
    allocation = SpotAllocation(
        ticker="ETH-USD",
        held_quantity=Decimal(held) if held is not None else None,
        current_exposure=Decimal(exposure) if exposure is not None else None,
        target_gap=Decimal(gap) if gap is not None else None,
        unknown_reasons=reasons,
    )
    decision = derive_spot_action(allocation, PortfolioRating.UNDERWEIGHT)
    state = {
        "asset_type": "crypto",
        "company_of_interest": "ETH-USD",
        "final_rating": "Underweight",
        "spot_allocation_data": allocation.model_dump_json(),
        "spot_action_data": decision.model_dump_json(),
    }

    result = decision_summary(state, language)

    assert "Spot Action: NO TRADE;" in result
    assert (expected_vi if language == "vi" else expected_en) in result
    if "missing target_weight" not in reasons:
        assert "target_weight" not in result


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("gap,action,quantity", [("-200", "SELL", "1"), ("0", "NO TRADE", "0")])
def test_underweight_report_ignores_long_addition_blockers(
    language: ReportLanguage, gap: str, action: str, quantity: str
) -> None:
    allocation = SpotAllocation(
        ticker="ETH-USD",
        held_quantity=Decimal("2"),
        current_exposure=Decimal("400"),
        target_gap=Decimal(gap),
        unknown_reasons=(
            "missing open_orders (provide [] when none)",
            "long stop sizing requires risk_budget and 0 < stop_price < mark_price",
            "missing max_weight",
            "missing target_weight",
        ),
    )
    decision = derive_spot_action(allocation, PortfolioRating.UNDERWEIGHT)
    state = {
        "asset_type": "crypto",
        "company_of_interest": "ETH-USD",
        "final_rating": "Underweight",
        "spot_allocation_data": allocation.model_dump_json(),
        "spot_action_data": decision.model_dump_json(),
    }

    result = decision_summary(state, language)

    assert f"Spot Action: {action};" in result
    assert decision.quantity == Decimal(quantity)
    for unrelated in ("open_orders", "risk_budget", "stop_price", "max_weight", "target_weight"):
        assert unrelated not in result
    if action == "SELL":
        assert "no excess" not in result
        assert "không có phần vượt" not in result


@pytest.mark.parametrize("language", ["en", "vi"])
@pytest.mark.parametrize("exposure", [None, Decimal(0)])
def test_zero_held_unknown_gap_reports_only_decisive_reason(
    language: ReportLanguage, exposure: Decimal | None
) -> None:
    allocation = SpotAllocation(
        ticker="BTC-USD",
        held_quantity=Decimal(0),
        current_exposure=exposure,
        unknown_reasons=("missing target_weight",),
    )
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "final_rating": "Underweight",
        "spot_allocation_data": allocation.model_dump_json(),
        "spot_action_data": derive_spot_action(
            allocation, PortfolioRating.UNDERWEIGHT
        ).model_dump_json(),
    }

    result = decision_summary(state, language)

    reason = next(line for line in result.splitlines() if "Underweight NO TRADE" in line)
    assert reason == (
        "- Lý do Underweight NO TRADE: không có vị thế Spot dương để giảm."
        if language == "vi"
        else "- Underweight NO TRADE reason: no positive Spot holding to reduce."
    )
    assert "target_weight" not in result


@pytest.mark.parametrize(
    "rating,held,exposure,gap",
    [
        (PortfolioRating.UNDERWEIGHT, 2, 400, None),
        (PortfolioRating.UNDERWEIGHT, None, None, None),
        (PortfolioRating.UNDERWEIGHT, 2, 0, -100),
        (PortfolioRating.UNDERWEIGHT, 0, None, None),
        (PortfolioRating.UNDERWEIGHT, 2, 400, 0),
        (PortfolioRating.OVERWEIGHT, 2, 400, None),
    ],
)
def test_pm_appendix_uses_summary_blockers_only_for_underweight_no_trade(
    tmp_path: Path,
    rating: PortfolioRating,
    held: int | None,
    exposure: int | None,
    gap: int | None,
) -> None:
    addition_blockers = (
        "long stop sizing requires risk_budget and 0 < stop_price < mark_price",
        "missing max_weight",
        "missing open_orders (provide [] when none)",
    )
    allocation = SpotAllocation(
        ticker="ETH-USD",
        held_quantity=Decimal(held) if held is not None else None,
        current_exposure=Decimal(exposure) if exposure is not None else None,
        target_gap=Decimal(gap) if gap is not None else None,
        unknown_reasons=("missing target_weight", *addition_blockers),
    )
    state = {
        "asset_type": "crypto",
        "company_of_interest": "ETH-USD",
        "trade_date": "2026-12-23",
        "final_rating": rating.value,
        "final_trade_decision": f"**Rating**: {rating}",
        "spot_allocation_data": allocation.model_dump_json(),
        "spot_action_data": derive_spot_action(allocation, rating).model_dump_json(),
    }

    complete = write_report_tree(state, "ETHUSD", tmp_path, {"output_language": "en"}, html=False)

    appendix = (tmp_path / "full_research.md").read_text(encoding="utf-8")
    assert "- Spot action: NO TRADE" in appendix
    prefix = "- Underweight NO TRADE reason:"
    if rating == PortfolioRating.UNDERWEIGHT:
        summary = complete.read_text(encoding="utf-8")
        summary_reason = next(line for line in summary.splitlines() if line.startswith(prefix))
        assert summary_reason in appendix.splitlines()
        assert "Sizing unknown:" not in appendix
        assert not any(
            blocker in appendix for blocker in ("risk_budget", "max_weight", "open_orders")
        )
    else:
        assert prefix not in appendix
        assert "Sizing unknown: " + "; ".join(allocation.unknown_reasons) in appendix
