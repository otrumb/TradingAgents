import copy
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from markdown_it import MarkdownIt

from tradingagents.crypto_report import project_crypto_prose
from tradingagents.reporting import write_report_tree
from tradingagents.spot_plan import render_spot_plan


@pytest.mark.parametrize(
    "path, filename, role",
    [
        (("market_report",), "1_analysts/market.md", "Market Analyst"),
        (("sentiment_report",), "1_analysts/sentiment.md", "Sentiment Analyst"),
        (("news_report",), "1_analysts/news.md", "News Analyst"),
        (("fundamentals_report",), "1_analysts/fundamentals.md", "Fundamentals Analyst"),
        (("crypto_report",), "1_analysts/crypto.md", "Crypto Context"),
        (("investment_debate_state", "bull_history"), "2_research/bull.md", "Bull Analyst"),
        (("investment_debate_state", "bear_history"), "2_research/bear.md", "Bear Analyst"),
        (("risk_debate_state", "aggressive_history"), "4_risk/aggressive.md", "Aggressive Analyst"),
        (
            ("risk_debate_state", "conservative_history"),
            "4_risk/conservative.md",
            "Conservative Analyst",
        ),
        (("risk_debate_state", "neutral_history"), "4_risk/neutral.md", "Neutral Analyst"),
    ],
)
def test_crypto_projection_keeps_both_rounds_and_counterevidence(
    tmp_path: Path, path: tuple[str, ...], filename: str, role: str
) -> None:
    table = "| Source | Value |\n| --- | --- |\n| spot | 12 |\n| spot | 12 |"
    source = "Source: [exchange](https://example.com/spot) at 2026-12-02T00:00:00Z"
    text = (
        f"{role}: {role}: Round one claim.\n\n"
        "Round one claim.\n\nRound  one\nclaim.\n\n"
        "Round two counterevidence: volume fell.\n"
        "Round two counterevidence: volume fell.\n\n"
        "Round two counterevidence: volume rose.\n\n"
        f"{role}: FINAL TRANSACTION PROPOSAL: **BUY**\n\n{table}\n\n{source}"
    )
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        path[0]: text if len(path) == 1 else {path[1]: text},
    }
    original = copy.deepcopy(state)
    expected = (
        "Round one claim.\n\nRound two counterevidence: volume fell.\n"
        "Round two counterevidence: volume fell.\n\n"
        "Round two counterevidence: volume rose.\n\n"
        f"DIRECTIONAL OPINION: **BUY**\n\n{table}\n\n{source}"
    )

    write_report_tree(state, "BTC-USD", tmp_path)

    assert (tmp_path / filename).read_text(encoding="utf-8") == expected
    markdown = (tmp_path / "complete_report.md").read_text(encoding="utf-8")
    page = (tmp_path / "complete_report.html").read_text(encoding="utf-8")
    assert expected in markdown
    rendered = MarkdownIt("commonmark", {"html": False}).enable("table").render(expected)
    assert (
        rendered.replace("<table>", '<div class="table"><table>').replace(
            "</table>", "</table></div>"
        )
        in page
    )
    assert "FINAL TRANSACTION PROPOSAL:" not in markdown + page
    assert state == original


@pytest.mark.parametrize("separator", ["\n", "\n\n"])
def test_projection_preserves_repeated_claims_with_distinct_evidence(separator: str) -> None:
    text = (
        f"Claim: demand rose.\nEvidence A: spot volume rose.{separator}"
        "Claim: demand rose.\nEvidence B: exchange reserves fell."
    )

    assert project_crypto_prose(text, "Bull Researcher") == text


@pytest.mark.parametrize(
    "prefix, expected_prefix",
    [("", ""), (" \t", " \t"), (" \tBull Researcher: Bull Analyst: \t", "")],
)
def test_projection_relabels_only_line_start_proposal_after_role_stripping(
    prefix: str, expected_prefix: str
) -> None:
    quote = 'The bear quoted "FINAL TRANSACTION PROPOSAL: SELL" as counterevidence.'
    text = f"{quote}\n{prefix}FINAL TRANSACTION PROPOSAL: BUY"

    assert project_crypto_prose(text, "Bull Researcher") == (
        f"{quote}\n{expected_prefix}DIRECTIONAL OPINION: BUY"
    )


def test_stock_reports_remain_byte_identical_to_unprojected_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tradingagents import crypto_report, report_html, reporting

    text = "Bull Analyst: Bull Analyst: Repeat.\n\nRepeat.\n\nFINAL TRANSACTION PROPOSAL: BUY"
    state = {
        "asset_type": "stock",
        "market_report": text,
        "investment_debate_state": {"bull_history": text},
        "risk_debate_state": {"neutral_history": text},
    }
    clock = SimpleNamespace(now=lambda: datetime(2026, 12, 2))
    monkeypatch.setattr(reporting, "datetime", clock)
    monkeypatch.setattr(report_html, "datetime", clock)
    write_report_tree(state, "AAPL", tmp_path / "actual")
    monkeypatch.setattr(crypto_report, "project_crypto_prose", lambda text, role: text)
    monkeypatch.setattr(reporting, "project_crypto_prose", lambda text, role: text)
    write_report_tree(state, "AAPL", tmp_path / "baseline")

    actual = {
        p.relative_to(tmp_path / "actual"): p.read_bytes()
        for p in (tmp_path / "actual").rglob("*")
        if p.is_file()
    }
    baseline = {
        p.relative_to(tmp_path / "baseline"): p.read_bytes()
        for p in (tmp_path / "baseline").rglob("*")
        if p.is_file()
    }
    assert actual == baseline
    assert actual[Path("2_research/bull.md")] == text.replace("\n", os.linesep).encode()


def test_projection_leaves_deterministic_plans_with_spot_plan(tmp_path: Path) -> None:
    text = "**Rating**: Sell\n\nFINAL TRANSACTION PROPOSAL: SELL\n\nRepeated.\n\nRepeated."
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "investment_plan": text,
        "trader_investment_plan": text,
        "final_trade_decision": text,
    }
    original = copy.deepcopy(state)

    write_report_tree(state, "BTC-USD", tmp_path)

    for filename, role in (
        ("2_research/manager.md", "Research Manager"),
        ("3_trading/trader.md", "Trader"),
        ("5_portfolio/decision.md", "Portfolio Manager"),
    ):
        assert (tmp_path / filename).read_text(encoding="utf-8") == render_spot_plan(
            state, text, role
        )
    assert state == original
