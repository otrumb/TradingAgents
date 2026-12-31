from typing import Annotated, NotRequired

from langgraph.graph import MessagesState
from typing_extensions import TypedDict

from tradingagents.memory.relative_signal import RelativeBiasProvenance


# Researcher team state
class InvestDebateState(TypedDict):
    bull_history: Annotated[str, "Bullish Conversation history"]
    bear_history: Annotated[str, "Bearish Conversation history"]
    history: Annotated[str, "Conversation history"]
    current_response: Annotated[str, "Latest response"]
    count: Annotated[int, "Length of the current conversation"]


# Risk management team state
class RiskDebateState(TypedDict):
    aggressive_history: Annotated[str, "Aggressive Agent's Conversation history"]
    conservative_history: Annotated[str, "Conservative Agent's Conversation history"]
    neutral_history: Annotated[str, "Neutral Agent's Conversation history"]
    history: Annotated[str, "Conversation history"]
    latest_speaker: Annotated[str, "Analyst that spoke last"]
    current_aggressive_response: Annotated[str, "Latest response by the aggressive analyst"]
    current_conservative_response: Annotated[str, "Latest response by the conservative analyst"]
    current_neutral_response: Annotated[str, "Latest response by the neutral analyst"]
    count: Annotated[int, "Length of the current conversation"]


class AgentState(MessagesState):
    company_of_interest: Annotated[str, "Company that we are interested in trading"]
    asset_type: Annotated[str, "Asset type under analysis such as stock or crypto"]
    instrument_context: Annotated[str, "Deterministic ticker identity resolved at run start"]
    trade_date: Annotated[str, "The analysis date; data is served as of it"]

    # research step
    market_report: Annotated[str, "Report from the Market Analyst"]
    sentiment_report: Annotated[str, "Report from the Sentiment Analyst"]
    news_report: Annotated[str, "Report from the News Analyst on company and world news"]
    fundamentals_report: Annotated[str, "Report from the Fundamentals Analyst"]
    crypto_report: Annotated[str, "Read-only public crypto context report"]
    crypto_context_data: Annotated[str, "Canonical raw public crypto context for evidence sidecars"]
    crypto_futures_advisor_context: NotRequired[Annotated[str, "Compact Binance positioning JSON"]]
    crypto_derivatives_data: Annotated[str, "Validated Binance USD-M historical evidence sidecar"]
    crypto_market_data: Annotated[
        str, "Full serialized analyzed SpotPriceContext collected once before analyst fan-out"
    ]
    spot_allocation_data: Annotated[str, "Serialized deterministic run-start Spot allocation"]
    spot_valuation_evidence: NotRequired[Annotated[str, "Run-start Spot report valuation JSON"]]
    spot_action_data: Annotated[str, "Serialized deterministic action from final market rating"]
    spot_advisor_data: NotRequired[Annotated[str, "Optional SpotAdvisor JSON, never sizing policy"]]
    spot_advisor_diagnostic: NotRequired[Annotated[str, "Safe Spot Advisor outcome code or empty"]]
    crypto_futures_watch_evidence: Annotated[str, "Canonical read-only futures watch snapshot"]
    crypto_futures_watch_data: Annotated[str, "Deterministic 1d/4h/1h futures watch decision"]
    crypto_futures_outlook_data: NotRequired[
        Annotated[str, "Typed reference outlook JSON including provenance; never Spot policy"]
    ]
    crypto_futures_outlook_diagnostic: NotRequired[
        Annotated[str, "Sanitized per-run Futures outlook generation diagnostic JSON"]
    ]
    crypto_pattern_evidence: Annotated[str, "Canonical descriptive CryptoPatternEvidence JSON"]
    crypto_pattern_report: Annotated[str, "Compact descriptive CryptoPatternSummary JSON"]
    crypto_relative_evidence: Annotated[str, "Validated ETHBTC run-start RelativePriceContext JSON"]
    relative_bias_7d: Annotated[str, "Independent AI ETH-vs-BTC 7-day bias; never Spot policy"]
    relative_bias_provenance: Annotated[
        RelativeBiasProvenance, "Source of relative judgment, including missing/schema failure"
    ]

    # researcher team discussion step
    investment_debate_state: Annotated[
        InvestDebateState, "Current state of the debate on if to invest or not"
    ]
    investment_plan: Annotated[str, "Investment plan from the Research Manager"]

    trader_investment_plan: Annotated[str, "Transaction proposal from the Trader"]

    # risk management team discussion step
    risk_debate_state: Annotated[RiskDebateState, "Current state of the debate on evaluating risk"]
    final_trade_decision: Annotated[str, "Final decision from the Portfolio Manager"]
    final_rating: Annotated[
        str, "The Portfolio Manager's 5-tier rating, or REVIEW when it has none"
    ]
    past_context: Annotated[
        str,
        "Memory log context for the Portfolio Manager (same-ticker decisions + cross-ticker lessons), written by the Memory Log step",
    ]
    memory_note: Annotated[
        str,
        "What the Memory Log step could not settle or read this run, for the report; empty when all went well",
    ]
    portfolio_context: Annotated[
        str, "Caller-supplied holdings and cash, rendered at run start; empty when not provided"
    ]
