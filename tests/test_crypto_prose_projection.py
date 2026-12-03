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

    projected = (tmp_path / filename).read_text(encoding="utf-8")
    assert "- Authority: non-authoritative" in projected
    assert "- Execution: non-executable" in projected
    assert "- Actionable surface: Decision Summary only" in projected
    assert projected.endswith(expected)
    markdown = (tmp_path / "complete_report.md").read_text(encoding="utf-8")
    page = (tmp_path / "complete_report.html").read_text(encoding="utf-8")
    assert expected in markdown
    rendered = MarkdownIt("commonmark", {"html": False}).enable("table").render(projected)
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
        projected = (tmp_path / filename).read_text(encoding="utf-8")
        assert "- Authority: non-authoritative" in projected
        assert "- Execution: non-executable" in projected
        assert projected.endswith(render_spot_plan(state, text, role))
    assert state == original


@pytest.mark.parametrize(
    "plan",
    [
        "If BTC loses support, short at X, stop Y, target Z, risk 1%.",
        "If BTC loses support, short BTC at $100.",
        "If ETH holds support, long ETH near $100.",
        "If BTC reclaims resistance, buy BTC at $100.",
        "Buy BTC.",
        "Sell ETH now.",
        "Short BTC.",
        "Long ETH.",
        "I recommend buying BTC.",
        "I recommend selling ETH.",
        "Buy XRP.",
        "Sell DOGE now.",
        "If XRP breaks support, short XRP at $1.",
        "If support breaks, sell BTC.",
        "If support holds, long ETH.",
        "If resistance breaks, buy BTC.",
        "If resistance holds, short ETH.",
        "Consider a long if support holds.",
        "Buy on a reclaim of $100.",
        "Entry: $100\nStop: $90\nTarget: $120\nRisk 1%",
        "**Entry**: $100\n**Stop-loss**: $90\n**Target**: $120",
        "Allocate 5% of your portfolio.",
        "Position sizing: 2% of capital.",
        "Use 10x leverage.",
        "Leverage: 3x",
        "Risk: 1%",
        'Reuters reported: "Short at $100, stop $110, target $80."',
        "```text\nshort at X\n\nstop Y, target Z\n```",
        "| Entry | Stop | Target |\n| --- | --- | --- |\n| 100 | 90 | 120 |",
    ],
)
def test_actionable_blocks_withheld_without_losing_neighboring_evidence(plan: str) -> None:
    evidence = "Price fell 1%. Funding was 0.5%. OI rose 3%."
    tail = "Short interest rose, according to exchange data."
    text = f"{evidence}\n\n{plan}\n\n{tail}"

    projected = project_crypto_prose(text, "Market Analyst")

    assert projected == (
        f"{evidence}\n\n[Non-authoritative trading recommendation withheld.]\n\n{tail}"
    )
    assert project_crypto_prose(projected, "Market Analyst") == projected


@pytest.mark.parametrize(
    "evidence",
    [
        "Short interest rose 4%; price fell 1%; 0.5% funding persisted.",
        "Analysts consider a short squeeze likely.",
        "Traders short at $100 were liquidated.",
        "Exchange data showed traders were long at $100 before liquidation.",
        "Reuters reported that funds were short at $100 before liquidations.",
        "Exchange data showed whales are short BTC at $100.",
        "The desk is long ETH at $100.",
        "Risk aversion rose 1% in the survey.",
        'Reuters reported: "Traders short at $100 were liquidated."',
        'The bear quoted "FINAL TRANSACTION PROPOSAL: SELL" as counterevidence.',
        "| Metric | Value |\n| --- | --- |\n| Funding | 0.5% |\n| OI | +3% |",
        "```text\nprice fell 1%\n\nshort interest rose\n```",
        "~~~text\n0.5% funding\n~~~",
        "```text\nOI rose\n\nOI rose\n```",
    ],
)
def test_facts_quotes_and_structural_evidence_survive(evidence: str) -> None:
    assert project_crypto_prose(evidence, "News Analyst") == evidence


def test_mixed_paragraph_keeps_factual_sentence() -> None:
    text = "Price fell 1%. Funding was 0.5%. Short at $100, stop $110, target $80."
    result = project_crypto_prose(text, "Neutral Analyst")
    assert result == (
        "Price fell 1%. Funding was 0.5%. [Non-authoritative trading recommendation withheld.]"
    )


@pytest.mark.parametrize(
    "text, fact, action",
    [
        ("Traders were liquidated; short BTC at $100.", "Traders were liquidated;", "short BTC"),
        ("Traders were liquidated, short BTC at $100.", "Traders were liquidated,", "short BTC"),
        ("Traders were liquidated and short BTC at $100.", "Traders were liquidated", "short BTC"),
        (
            "Funds were long at $120 before liquidation; now short BTC at $100.",
            "Funds were long at $120 before liquidation;",
            "short BTC",
        ),
        (
            "Funds were long at $120 before liquidation, now short BTC at $100.",
            "Funds were long at $120 before liquidation,",
            "short BTC",
        ),
        (
            "Funds were long at $120 before liquidation and now short BTC at $100.",
            "Funds were long at $120 before liquidation",
            "short BTC",
        ),
        (
            "Traders were liquidated, then short BTC at $100.",
            "Traders were liquidated,",
            "short BTC",
        ),
        (
            "The desk is long BTC at $100, but buy ETH.",
            "The desk is long BTC at $100",
            "buy ETH",
        ),
        (
            "Funds were long at $120 before liquidation but short BTC at $100.",
            "Funds were long at $120 before liquidation",
            "short BTC",
        ),
    ],
)
def test_historical_position_does_not_exempt_later_recommendation(
    text: str, fact: str, action: str
) -> None:
    projected = project_crypto_prose(text, "News Analyst")
    assert fact in projected
    assert action not in projected
    assert "Non-authoritative trading recommendation withheld." in projected


def test_lowercase_following_recommendation_does_not_remove_prior_fact() -> None:
    projected = project_crypto_prose("Price fell 1%. short BTC at $100.", "Market Analyst")
    assert "Price fell 1%." in projected
    assert "$100" not in projected
    assert "Non-authoritative trading recommendation withheld." in projected


def test_transition_recommendation_does_not_remove_prior_fact() -> None:
    projected = project_crypto_prose("Price fell 1%. Then buy BTC.", "Market Analyst")
    assert "Price fell 1%." in projected
    assert "buy BTC" not in projected
    assert "Non-authoritative trading recommendation withheld." in projected


@pytest.mark.parametrize(
    "role", ["Deterministic Decision", "Trader", "Portfolio Manager", "Certified Observations"]
)
def test_projection_role_boundary_keeps_other_owners_untouched(role: str) -> None:
    text = "Entry: $100\nStop: $90\nTarget: $120\nRisk 1%\n"
    assert project_crypto_prose(text, role) == text


def test_public_crypto_guardrail_shared_by_markdown_html_and_agent_files(tmp_path: Path) -> None:
    fact = "Price fell 1%; short interest rose; funding was 0.5%."
    plan = "If support breaks, short at $100, stop $110, target $80, risk 1%."
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "market_report": f"{fact}\n{plan}",
        "news_report": f"{fact}\n{plan}",
        "risk_debate_state": {"neutral_history": f"{fact}\n{plan}"},
    }
    original = copy.deepcopy(state)

    write_report_tree(state, "BTC-USD", tmp_path)

    for filename in (
        "1_analysts/market.md",
        "1_analysts/news.md",
        "4_risk/neutral.md",
        "complete_report.md",
        "complete_report.html",
    ):
        public = (tmp_path / filename).read_text(encoding="utf-8")
        assert fact in public
        assert plan not in public
        assert "Non-authoritative trading recommendation withheld." in public
    assert state == original
