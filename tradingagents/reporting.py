"""Reusable report-tree writer shared by the CLI and the programmatic API.

Writes a run's per-section markdown (analysts, research, trading, risk,
portfolio) plus a consolidated ``complete_report.md`` under ``save_path``. The
CLI and ``TradingAgentsGraph.save_reports`` both call this, so a headless / API
run produces the same on-disk report tree a CLI run does.
"""

import json
from datetime import datetime
from pathlib import Path

from tradingagents.agents.rating import run_rating
from tradingagents.crypto_report import project_crypto_prose, without_json_dumps
from tradingagents.dataflows.crypto_derivatives_models import DerivativesHistory
from tradingagents.dataflows.crypto_models import CryptoContext
from tradingagents.dataflows.crypto_pattern_models import CryptoPatternEvidence
from tradingagents.dataflows.crypto_relative_models import RelativePriceContext
from tradingagents.dataflows.crypto_spot_models import SpotPriceContext
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook
from tradingagents.report_appendix import APPENDIX_FOLDERS, reference_appendix
from tradingagents.report_composition import REVIEW_LABEL, structured_parts
from tradingagents.report_decision import observed_sources
from tradingagents.spot_plan import benchmark_context, render_spot_plan


def analyst_names(keys) -> list[str]:
    """The analysts as users select them: the sentiment analyst's key is "social"."""
    return ["sentiment" if key == "social" else key for key in keys or []]


def _header(ticker: str, final_state: dict, settings: dict | None) -> str:
    """The report's title and what produced it: analysis date, version, models, analysts, vendors."""
    lines = [f"# Trading Analysis Report: {ticker}", ""]
    if final_state.get("trade_date"):
        lines.append(f"- Analysis date: {final_state['trade_date']}")
    if final_state.get("final_trade_decision"):
        lines.append(f"- Rating: {run_rating(final_state)}")
    lines.append(f"- Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if settings:
        s = settings.get
        deep_provider = s("deep_think_provider") or s("llm_provider", "?")
        quick_provider = s("quick_think_provider") or s("llm_provider", "?")
        if deep_provider == quick_provider:
            models = f"{deep_provider}, deep {s('deep_think_llm', '?')}, quick {s('quick_think_llm', '?')}"
        else:  # each tier on its own provider (#1440)
            models = (
                f"deep {deep_provider} {s('deep_think_llm', '?')}, "
                f"quick {quick_provider} {s('quick_think_llm', '?')}"
            )
        lines.append(f"- TradingAgents {s('version', '?')}: {models}")
        lines.append(
            f"- Analysts: {', '.join(analyst_names(s('analysts')))}; "
            f"research debate rounds {s('max_debate_rounds', '?')}, "
            f"risk debate rounds {s('max_risk_discuss_rounds', '?')}"
        )
        vendors = {**(s("data_vendors") or {}), **(s("tool_vendors") or {})}
        if vendors:
            lines.append("- Data vendors: " + ", ".join(f"{k} {v}" for k, v in vendors.items()))
    if final_state.get("memory_note"):
        lines.append(f"- Memory log: {final_state['memory_note']}")
    benchmark = benchmark_context(ticker, settings)
    if benchmark:
        lines.append(f"- {benchmark}")
    observed = observed_sources(final_state)
    if observed:
        lines.append(f"- Observed evidence: {observed}")
    return "\n".join(lines) + "\n\n"


# The report's sections in order: (heading, folder, [(agent, file, state path)]).
_SECTIONS = (
    (
        "I. Analyst Team Reports",
        "1_analysts",
        (
            ("Market Analyst", "market.md", ("market_report",)),
            ("Sentiment Analyst", "sentiment.md", ("sentiment_report",)),
            ("News Analyst", "news.md", ("news_report",)),
            ("Fundamentals Analyst", "fundamentals.md", ("fundamentals_report",)),
            ("Crypto Context", "crypto.md", ("crypto_report",)),
        ),
    ),
    (
        "II. Research Team Decision",
        "2_research",
        (
            ("Bull Researcher", "bull.md", ("investment_debate_state", "bull_history")),
            ("Bear Researcher", "bear.md", ("investment_debate_state", "bear_history")),
            ("Research Manager", "manager.md", ("investment_plan",)),
        ),
    ),
    (
        "III. Trading Team Plan",
        "3_trading",
        (("Trader", "trader.md", ("trader_investment_plan",)),),
    ),
    (
        "IV. Risk Management Team Decision",
        "4_risk",
        (
            ("Aggressive Analyst", "aggressive.md", ("risk_debate_state", "aggressive_history")),
            (
                "Conservative Analyst",
                "conservative.md",
                ("risk_debate_state", "conservative_history"),
            ),
            ("Neutral Analyst", "neutral.md", ("risk_debate_state", "neutral_history")),
        ),
    ),
    (
        "V. Portfolio Manager Decision",
        "5_portfolio",
        (("Portfolio Manager", "decision.md", ("final_trade_decision",)),),
    ),
)


def _section_parts(final_state: dict) -> list[tuple[str, str, list[tuple[str, str, str]]]]:
    """Individual agent artifacts, outside the consolidated crypto boundary."""
    parts = []
    for heading, folder, agents in _SECTIONS:
        written = []
        for agent, filename, path in agents:
            value = final_state
            for key in path:
                value = (value or {}).get(key)
            if value:
                if final_state.get("asset_type") == "crypto" or path == ("crypto_report",):
                    value = without_json_dumps(value)
                if agent in {"Research Manager", "Trader", "Portfolio Manager"}:
                    value = render_spot_plan(final_state, value, agent)
                elif final_state.get("asset_type") == "crypto":
                    value = project_crypto_prose(value, agent)
                written.append((agent, filename, value))
        if written:
            parts.append((heading, folder, written))
    if final_state.get("asset_type") == "crypto":
        parts = [
            (
                heading,
                folder,
                [(agent, filename, REVIEW_LABEL + text) for agent, filename, text in written],
            )
            for heading, folder, written in parts
        ]
    return parts


def _report_parts(final_state: dict) -> list[tuple[str, str, list[tuple[str, str, str]]]]:
    parts = structured_parts(final_state)
    if final_state.get("asset_type") != "crypto":
        parts.extend(_section_parts(final_state))
    return parts


def write_report_tree(
    final_state: dict, ticker: str, save_path, settings: dict | None = None, html: bool = True
) -> Path:
    """Save a completed run's reports to ``save_path``; return the complete-report path.

    ``settings`` (``TradingAgentsGraph.run_settings()``) adds what produced the run
    to the report's header. ``html`` also writes ``complete_report.html``, one
    self-contained page of the same report (#1419).
    Reusing a directory replaces the generated report files, removing sections
    absent from this run and disabled HTML. Other files and directories are kept.
    """
    save_path = Path(save_path)
    parts = _report_parts(final_state)
    artifacts = parts + (
        _section_parts(final_state) if final_state.get("asset_type") == "crypto" else []
    )
    save_path.mkdir(parents=True, exist_ok=True)
    for key, filename, model in (
        ("crypto_market_data", "crypto_spot.json", SpotPriceContext),
        ("crypto_context_data", "crypto_context.json", CryptoContext),
        ("crypto_derivatives_data", "crypto_derivatives.json", DerivativesHistory),
        ("crypto_futures_watch_evidence", "crypto_futures_watch.json", WatchSnapshot),
        ("crypto_futures_watch_data", "crypto_futures_watch_decision.json", WatchDecision),
        ("crypto_pattern_evidence", "crypto_patterns.json", CryptoPatternEvidence),
        ("crypto_relative_evidence", "crypto_ethbtc_relative.json", RelativePriceContext),
        ("crypto_futures_outlook_data", "crypto_futures_outlook.json", FuturesReferenceOutlook),
    ):
        evidence_path = save_path / "evidence" / filename
        raw = final_state.get(key)
        if key == "crypto_futures_outlook_data" and final_state.get("asset_type") != "crypto":
            raw = None
        if raw:
            evidence = model.model_validate_json(raw)
            evidence_path.parent.mkdir(exist_ok=True)
            evidence_path.write_text(
                json.dumps(evidence.model_dump(mode="json"), sort_keys=True, indent=2),
                encoding="utf-8",
            )
        else:
            evidence_path.unlink(missing_ok=True)
    sections = []
    consolidated_parts = []
    for heading, folder, written in artifacts:
        appendix = final_state.get("asset_type") == "crypto" and folder in APPENDIX_FOLDERS
        (save_path / folder).mkdir(exist_ok=True)
        for _agent, filename, text in written:
            (save_path / folder / filename).write_text(
                reference_appendix(text) if appendix else text, encoding="utf-8"
            )
        if appendix:
            continue
        consolidated_parts.append((heading, folder, written))
        content = "\n\n".join(f"### {agent}\n{text}" for agent, _filename, text in written)
        sections.append(f"## {heading}\n\n{content}")

    (save_path / "complete_report.md").write_text(
        _header(ticker, final_state, settings) + "\n\n".join(sections), encoding="utf-8"
    )
    if html:
        from tradingagents.report_html import render_report

        (save_path / "complete_report.html").write_text(
            render_report(ticker, final_state, settings, consolidated_parts), encoding="utf-8"
        )
    else:
        (save_path / "complete_report.html").unlink(missing_ok=True)

    # Reconcile only the filenames owned by this writer; never clear the tree,
    # since callers may keep notes or other artifacts alongside the reports.
    current_files = {
        (folder, filename)
        for _heading, folder, written in artifacts
        for _agent, filename, _text in written
    }
    for _heading, folder, agents in _SECTIONS:
        for _agent, filename, _path in agents:
            if (folder, filename) not in current_files:
                (save_path / folder / filename).unlink(missing_ok=True)
    if not any(folder == "0_summary" for _heading, folder, _written in parts):
        (save_path / "0_summary" / "decision.md").unlink(missing_ok=True)
    if not any(folder == "6_patterns" for _heading, folder, _written in parts):
        (save_path / "6_patterns" / "patterns.md").unlink(missing_ok=True)
    if not any(folder == "7_spot" for _heading, folder, _written in parts):
        (save_path / "7_spot" / "spot.md").unlink(missing_ok=True)
    if not any(folder == "8_futures_outlook" for _heading, folder, _written in parts):
        (save_path / "8_futures_outlook" / "outlook.md").unlink(missing_ok=True)
    return save_path / "complete_report.md"
