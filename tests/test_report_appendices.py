from pathlib import Path

import pytest

from tradingagents.reporting import _SECTIONS, write_report_tree


@pytest.mark.parametrize("_heading,folder,agents", _SECTIONS)
def test_crypto_sections_persist_as_labeled_reference_appendices(
    tmp_path: Path, _heading: str, folder: str, agents: tuple
) -> None:
    prose = "Khuyến nghị mua ngay, cắt lỗ tại 87654; chốt lời tại 99999."
    state = {"asset_type": "crypto", "company_of_interest": "BTC-USD"}
    for _agent, _filename, keys in agents:
        target = state
        for key in keys[:-1]:
            target = target.setdefault(key, {})
        target[keys[-1]] = prose

    write_report_tree(state, "BTC-USD", tmp_path)

    for agent, filename, _keys in agents:
        text = (tmp_path / folder / filename).read_text(encoding="utf-8")
        assert text.startswith("# Reference Appendix\n")
        assert "- Authority: non-authoritative\n" in text
        assert "- Execution: non-executable\n" in text
        if agent not in {"Research Manager", "Trader", "Portfolio Manager"}:
            assert prose in text
    for filename in ("complete_report.md", "complete_report.html"):
        text = (tmp_path / filename).read_text(encoding="utf-8")
        assert prose not in text
        assert "Reference Appendix" not in text
        assert all(agent not in text for agent, _filename, _keys in agents)


@pytest.mark.parametrize("next_asset", ["crypto", "stock"])
def test_reused_tree_removes_absent_appendices_and_preserves_notes(
    tmp_path: Path, next_asset: str
) -> None:
    write_report_tree(
        {
            "asset_type": "crypto",
            "company_of_interest": "BTC-USD",
            "market_report": "Previous market",
            "investment_debate_state": {"bull_history": "Previous bull"},
            "trader_investment_plan": "Previous trader",
            "final_trade_decision": "Previous PM",
        },
        "BTC-USD",
        tmp_path,
    )
    notes = tmp_path / "2_research" / "notes.md"
    notes.write_text("User notes", encoding="utf-8")

    write_report_tree(
        {
            "asset_type": next_asset,
            "company_of_interest": "BTC-USD",
            "market_report": "Current market",
        },
        "BTC-USD",
        tmp_path,
    )

    assert not (tmp_path / "2_research" / "bull.md").exists()
    assert not (tmp_path / "3_trading" / "trader.md").exists()
    assert not (tmp_path / "5_portfolio" / "decision.md").exists()
    assert notes.read_text(encoding="utf-8") == "User notes"
    market = (tmp_path / "1_analysts" / "market.md").read_text(encoding="utf-8")
    if next_asset == "stock":
        assert market == "Current market"
    else:
        assert market.startswith("# Reference Appendix\n")
