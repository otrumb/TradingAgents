"""Escaped run metadata shared by report HTML presentation."""

from html import escape

from tradingagents.report_decision import observed_sources
from tradingagents.report_language import ReportLanguage, label

_CATEGORY = {
    "core_stock_apis": "Prices",
    "technical_indicators": "Indicators",
    "fundamental_data": "Fundamentals",
    "news_data": "News",
    "macro_data": "Macro",
    "prediction_markets": "Prediction markets",
}


def _fields(values) -> str:
    return " ".join(f'<span class="field">{escape(str(v))}</span>' for v in values)


def _chain(vendors: str) -> str:
    names = [v.strip() for v in str(vendors).split(",") if v.strip()]
    return ' <span class="then">\u2192</span> '.join(_fields([n]) for n in names)


def _group(name: str, values_html: str) -> str:
    return f'<span class="group"><span class="name">{escape(name)}</span>{values_html}</span>'


def run_details(final_state: dict, settings: dict | None, generated: str) -> list[tuple[str, str]]:
    from tradingagents.reporting import analyst_names

    details = [("Generated", escape(generated))]
    if settings:
        s = settings.get
        for tier in ("deep", "quick"):
            provider = s(f"{tier}_think_provider") or s("llm_provider", "?")
            details.append(
                (f"{tier.capitalize()} model", _fields([provider, s(f"{tier}_think_llm", "?")]))
            )
        details.append(("Analysts", _fields(analyst_names(s("analysts")))))
        details.append(
            (
                "Debate rounds",
                " ".join(
                    (
                        _group("research", _fields([s("max_debate_rounds", "?")])),
                        _group("risk", _fields([s("max_risk_discuss_rounds", "?")])),
                    )
                ),
            )
        )
        vendors = {**(s("data_vendors") or {}), **(s("tool_vendors") or {})}
        if vendors:
            details.append(
                (
                    "Data vendors",
                    " ".join(_group(_CATEGORY.get(k, k), _chain(v)) for k, v in vendors.items()),
                )
            )
        details.append(("Version", escape(f"TradingAgents {s('version', '?')}")))
    if final_state.get("memory_note"):
        details.append(("Memory log", escape(final_state["memory_note"])))
    observed = observed_sources(final_state)
    if observed:
        details.append(("Observed evidence", escape(observed)))
    return details


def report_header(
    ticker: str, state: dict, settings: dict | None, *, language: ReportLanguage, generated: str
) -> str:
    from tradingagents.agents.rating import run_rating

    rating = run_rating(state) if state.get("final_trade_decision") else ""
    tone = {
        "Buy": "up",
        "Overweight": "up",
        "Hold": "level",
        "Underweight": "down",
        "Sell": "down",
    }.get(rating, "review")
    title = f'<span class="ticker">{escape(ticker)}</span>'
    if rating:
        title += f' <span class="rating {tone}">{escape(rating)}</span>'
    translations = {
        "Generated": "Thời điểm tạo",
        "Analysts": "Nhóm phân tích",
        "Debate rounds": "Số vòng thảo luận",
        "Data vendors": "Nguồn dữ liệu",
        "Version": "Phiên bản",
        "Memory log": "Nhật ký bộ nhớ",
        "Observed evidence": "Bằng chứng quan sát",
        "Deep model": "Mô hình phân tích sâu",
        "Quick model": "Mô hình nhanh",
    }
    details = "".join(
        f'<div class="{"note" if key == "Memory log" else "detail"}">'
        f"<dt>{escape(translations.get(key, key) if language == 'vi' else key)}</dt><dd>{value}</dd></div>"
        for key, value in run_details(state, settings, generated)
    )
    date = state.get("trade_date", "")
    analysis = (
        (label(language, "Analysis of ", "Ngày phân tích: ") + date)
        if date
        else label(language, "Analysis", "Phân tích")
    )
    return (
        f'<h1>{title}</h1>\n<p class="date">{escape(analysis)}</p>\n<dl class="run">{details}</dl>'
    )
