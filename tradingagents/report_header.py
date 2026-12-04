from tradingagents.agents.rating import run_rating
from tradingagents.report_decision import observed_sources
from tradingagents.report_language import ReportLanguage, label, localized_labels
from tradingagents.spot_plan import benchmark_context


def markdown_header(
    ticker: str, state: dict, settings: dict | None, *, language: ReportLanguage, generated: str
) -> str:
    from tradingagents.reporting import analyst_names

    lines = [
        f"# {label(language, 'Trading Analysis Report', 'Báo cáo phân tích giao dịch')}: {ticker}",
        "",
    ]
    if state.get("trade_date"):
        lines.append(f"- Analysis date: {state['trade_date']}")
    if state.get("final_trade_decision"):
        lines.append(f"- Rating: {run_rating(state)}")
    lines.append(f"- Generated: {generated}")
    if settings:
        s = settings.get
        deep_provider = s("deep_think_provider") or s("llm_provider", "?")
        quick_provider = s("quick_think_provider") or s("llm_provider", "?")
        if deep_provider == quick_provider:
            models = f"{deep_provider}, deep {s('deep_think_llm', '?')}, quick {s('quick_think_llm', '?')}"
        else:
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
    if state.get("memory_note"):
        lines.append(f"- Memory log: {state['memory_note']}")
    benchmark = benchmark_context(ticker, settings)
    if benchmark:
        lines.append(f"- {benchmark}")
    observed = observed_sources(state)
    if observed:
        lines.append(f"- Observed evidence: {observed}")
    return localized_labels("\n".join(lines) + "\n\n", language)
