from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .state import AgentState, InvestDebateState, RiskDebateState

__all__ = [
    "AgentState",
    "InvestDebateState",
    "RiskDebateState",
    "create_bear_researcher",
    "create_bull_researcher",
    "create_research_manager",
    "create_fundamentals_analyst",
    "create_market_analyst",
    "create_neutral_debator",
    "create_news_analyst",
    "create_aggressive_debator",
    "create_portfolio_manager",
    "create_conservative_debator",
    "create_sentiment_analyst",
    "create_trader",
]


def __getattr__(name: str) -> Any:
    module_name, attribute_name = {
        "AgentState": (".state", "AgentState"),
        "InvestDebateState": (".state", "InvestDebateState"),
        "RiskDebateState": (".state", "RiskDebateState"),
        "create_aggressive_debator": (".risk_mgmt.aggressive_debator", "create_aggressive_debator"),
        "create_bear_researcher": (".researchers.bear_researcher", "create_bear_researcher"),
        "create_bull_researcher": (".researchers.bull_researcher", "create_bull_researcher"),
        "create_conservative_debator": (
            ".risk_mgmt.conservative_debator",
            "create_conservative_debator",
        ),
        "create_fundamentals_analyst": (
            ".analysts.fundamentals_analyst",
            "create_fundamentals_analyst",
        ),
        "create_market_analyst": (".analysts.market_analyst", "create_market_analyst"),
        "create_neutral_debator": (".risk_mgmt.neutral_debator", "create_neutral_debator"),
        "create_news_analyst": (".analysts.news_analyst", "create_news_analyst"),
        "create_portfolio_manager": (".managers.portfolio_manager", "create_portfolio_manager"),
        "create_research_manager": (".managers.research_manager", "create_research_manager"),
        "create_sentiment_analyst": (".analysts.sentiment_analyst", "create_sentiment_analyst"),
        "create_trader": (".trader.trader", "create_trader"),
    }.get(name, (None, None))
    if module_name is not None and attribute_name is not None:
        return getattr(import_module(module_name, __name__), attribute_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
