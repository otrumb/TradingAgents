"""Post-decision lifecycle seam; outlook schema and provenance belong to its generator."""

from collections.abc import Callable
from copy import deepcopy
from typing import Protocol

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel, ValidationError

from tradingagents.agents.state import AgentState
from tradingagents.dataflows.crypto_watch_models import WatchDecision
from tradingagents.dataflows.symbols import crypto_base


class FuturesOutlookGenerator(Protocol):
    """Return typed outlook including provenance, or None when unavailable.

    The supplied state is a private copy of completed decisions and evidence.
    Implementations own domain validation; only their JSON enters graph state.
    """

    def __call__(self, state: AgentState) -> BaseModel | None: ...


FuturesOutlookFactory = Callable[[BaseChatModel], FuturesOutlookGenerator]


def create_futures_outlook_node(
    generator: FuturesOutlookGenerator | None,
) -> Callable[[AgentState], dict[str, str]]:
    """Isolate reference generation from Spot decisions and checkpoint completed JSON."""

    def futures_outlook_node(state: AgentState) -> dict[str, str]:
        if (
            generator is None
            or state.get("asset_type") != "crypto"
            or crypto_base(state["company_of_interest"]) not in {"BTC", "ETH", "SOL"}
            or state.get("crypto_futures_outlook_data")
            or not state.get("crypto_futures_watch_data")
        ):
            return {}
        try:
            watch = WatchDecision.model_validate_json(state["crypto_futures_watch_data"])
        except ValidationError:
            return {}
        if watch.asset != crypto_base(state["company_of_interest"]):
            return {}
        outlook = generator(deepcopy(state))
        return (
            {"crypto_futures_outlook_data": outlook.model_dump_json()}
            if outlook is not None
            else {}
        )

    return futures_outlook_node
