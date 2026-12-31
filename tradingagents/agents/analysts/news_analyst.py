from langchain_core.messages import ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tradingagents.agents.analysts.sentiment_coverage import compact_news
from tradingagents.agents.analysts.turn import take_turn
from tradingagents.agents.context import get_instrument_context_from_state, get_language_instruction
from tradingagents.agents.tools import (
    get_global_news,
    get_macro_indicators,
    get_news,
    get_prediction_markets,
)
from tradingagents.dataflows.crypto_spot_models import SpotPriceContext

# The tools this analyst is offered; its tool node is built from the same tuple.
TOOLS = (
    get_news,
    get_global_news,
    get_macro_indicators,
    get_prediction_markets,
)


def create_news_analyst(llm):
    def news_analyst_node(state):
        current_date = state["trade_date"]
        asset_type = state.get("asset_type", "stock")
        asset_label = "company" if asset_type == "stock" else "asset"
        instrument_context = get_instrument_context_from_state(state)
        spot_data = state.get("crypto_market_data", "") if asset_type == "crypto" else ""
        price_context = (
            SpotPriceContext.model_validate_json(spot_data).summary().model_dump_json()
            if spot_data
            else "null"
        )

        system_message = (
            f"You are a news researcher tasked with analyzing recent news and trends over the past week. Please write a comprehensive report of the current state of the world that is relevant for trading and macroeconomics. Use the available tools: get_news(start_date, end_date) for news about the {asset_label} under analysis, get_global_news(curr_date, look_back_days, limit) for broader macroeconomic news, get_macro_indicators(indicator, curr_date, look_back_days) to ground macro commentary in actual data from FRED (e.g. 'cpi', 'core_pce', 'unemployment', 'fed_funds_rate', '10y_treasury', 'yield_curve'), and get_prediction_markets(topic, limit) for live market-implied probabilities of forward-looking events (e.g. 'Fed rate cut', 'recession 2026', geopolitical or sector events). Provide specific, actionable insights with supporting evidence to help traders make informed decisions."
            + " Name available and missing feeds; missing is unknown, not neutral. Count syndicated "
            "stories and repeated sources once per event, not as independent confirmation. "
            "Report market expectations qualitatively only; omit numeric probabilities. "
            + " Core PCE input is an index series, not an inflation rate. Compare its percent "
            "change with the annual 2% inflation target only for an explicitly identified "
            "12-month year-on-year (YoY) change. For other periods, retain the actual start "
            "and end observation months and month span; do not call the change YoY or "
            "compare it with the annual target."
            + " Anchor price comparisons to the supplied typed Spot price context when available. "
            "State latest_finalized.close with its candle close_time, venue and quote currency; "
            "it is a finalized candle reference, not a live quote. If latest_finalized is null "
            "or no typed context is supplied, explicitly say finalized price context is unavailable. "
            "Keep intraday price separate, preserving its retrieval time and unknown observation time. "
            "Use recorded server/retrieval times and typed finality; do not invent now or classify "
            "evidence as future from the analysis date at midnight or your own clock. "
            "Label prices quoted in headlines as historical event context, with the source's "
            "publication/event date when supplied; otherwise date unknown. Never infer a headline's "
            "date or price from the analysis date. Do not turn stale headline prices into current "
            "price, support, resistance or breakout levels. Other analyst prose is not verified "
            "price evidence. Distinguish publication time, event time and collection time; "
            "collection today does not make an undated or older event current. "
            + """ Make sure to append a Markdown table at the end of the report to organize key points in the report, organized and easy to read."""
            + get_language_instruction()
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " Use the provided tools to progress towards answering the question."
                    " If you are unable to fully answer, that's OK; another assistant with different tools"
                    " will help where you left off. Execute what you can to make progress."
                    " Report what your tools support; another agent decides the trade."
                    " You have access to the following tools: {tool_names}."
                    " Analysis date is {current_date}; use it for tool-call date ranges, not as "
                    "a headline timestamp or an exact observation clock. {instrument_context}\n"
                    "{system_message}",
                ),
                ("human", "Typed Spot price context (null means unavailable):\n{price_context}"),
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in TOOLS]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(instrument_context=instrument_context)
        prompt = prompt.partial(price_context=price_context)

        messages = [
            message.model_copy(update={"content": compact_news(message.content)})
            if isinstance(message, ToolMessage)
            and message.name in (get_news.name, get_global_news.name)
            and isinstance(message.content, str)
            else message
            for message in state["messages"]
        ]
        result, report = take_turn(prompt, llm, TOOLS, messages)

        return {
            "messages": [result],
            "news_report": report,
        }

    return news_analyst_node
