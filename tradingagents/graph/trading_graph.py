import logging
import os
from datetime import UTC, date, datetime
from enum import Enum, auto
from typing import Any

from tradingagents.agents.futures_outlook import create_futures_outlook
from tradingagents.agents.rating import run_rating
from tradingagents.dataflows.config import run_config, set_config
from tradingagents.dataflows.crypto_relative import collect_relative_prices
from tradingagents.dataflows.crypto_relative_models import RelativePriceRequest
from tradingagents.dataflows.crypto_spot import collect_spot_prices
from tradingagents.dataflows.crypto_spot_models import SpotPriceRequest
from tradingagents.dataflows.date_window import get_current_date
from tradingagents.dataflows.symbols import crypto_base
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.forecast_journal import run_facts, settle_forecasts
from tradingagents.llm_clients import create_tier_client
from tradingagents.memory import TradingMemoryLog
from tradingagents.memory.reflection import Reflector
from tradingagents.relative_run import relative_signal

from .checkpointer import clear_checkpoint
from .conditional_logic import ConditionalLogic
from .futures_outlook import FuturesOutlookFactory
from .propagation import Propagator
from .run_checkpoint import RunCheckpoint
from .run_context import RunContext
from .run_date import validate_trade_date
from .run_decisions import initialize_decisions
from .run_memory import RunMemory
from .run_reports import RunReports
from .run_stream import RunStream
from .setup import GraphSetup

logger = logging.getLogger(__name__)


class _DefaultFuturesOutlook(Enum):
    FACTORY = auto()


def _validate_trade_date(trade_date) -> str:
    return validate_trade_date(trade_date, get_current_date())


class TradingAgentsGraph(RunCheckpoint, RunReports, RunStream, RunContext, RunMemory):
    """Main class that orchestrates the trading agents framework."""

    def clear_checkpoint_on_success(
        self, company_name, trade_date, asset_type: str = "stock", portfolio=None
    ):
        if self.config.get("checkpoint_enabled"):
            clear_checkpoint(
                self.config["data_cache_dir"],
                company_name,
                str(trade_date),
                self._run_signature(asset_type, portfolio),
            )

    def __init__(
        self,
        selected_analysts=("market", "social", "news", "fundamentals"),
        debug=False,
        config: dict[str, Any] = None,
        callbacks: list | None = None,
        futures_outlook_factory: FuturesOutlookFactory
        | None
        | _DefaultFuturesOutlook = _DefaultFuturesOutlook.FACTORY,
    ):
        """Initialize the trading agents graph and components.

        Args:
            selected_analysts: List of analyst types to include
            debug: Whether to run in debug mode
            config: Configuration dictionary. If None, uses default config
            callbacks: Optional list of callback handlers (e.g., for tracking LLM/tool stats)
            futures_outlook_factory: Defaults to the quick-model outlook; None disables it.
        """
        self.debug = debug
        self.config = config or DEFAULT_CONFIG
        self.callbacks = callbacks or []

        set_config(self.config)

        os.makedirs(self.config["data_cache_dir"], exist_ok=True)
        os.makedirs(self.config["results_dir"], exist_ok=True)

        extra = {"callbacks": self.callbacks} if self.callbacks else {}
        self.deep_thinking_llm = create_tier_client(self.config, "deep", **extra).get_llm()
        self.quick_thinking_llm = create_tier_client(self.config, "quick", **extra).get_llm()

        self.memory_log = TradingMemoryLog(self.config)

        self.conditional_logic = ConditionalLogic(
            max_debate_rounds=self.config["max_debate_rounds"],
            max_risk_discuss_rounds=self.config["max_risk_discuss_rounds"],
        )
        # An analyst takes two graph steps per tool round, plus its first turn
        # and its wrap-up; a limit past the recursion limit would end the run
        # there instead.
        max_tool_rounds, max_recur_limit = (
            self.config["max_tool_rounds"],
            self.config["max_recur_limit"],
        )
        if 2 * max_tool_rounds + 2 >= max_recur_limit:
            raise ValueError(
                f"max_tool_rounds={max_tool_rounds} needs max_recur_limit above {2 * max_tool_rounds + 2}"
            )
        self.graph_setup = GraphSetup(
            self.quick_thinking_llm,
            self.deep_thinking_llm,
            self.conditional_logic,
            max_tool_rounds,
        )

        self.propagator = Propagator(max_recur_limit=max_recur_limit)
        self.reflector = Reflector(self.quick_thinking_llm)

        # Graph-shape-affecting run choices, kept for the checkpoint signature.
        self.selected_analysts = tuple(selected_analysts)

        # Set up the graph: keep the workflow for recompilation with a checkpointer.
        self.workflow = self.graph_setup.setup_graph(
            selected_analysts,
            memory_node=self._memory_step,
            futures_outlook_factory=(
                create_futures_outlook
                if futures_outlook_factory is _DefaultFuturesOutlook.FACTORY
                else futures_outlook_factory
            ),
        )
        self.graph = self.workflow.compile()
        self._checkpointer_ctx = None
        self._resuming = False

    def propagate(self, company_name, trade_date, asset_type: str = "stock", portfolio=None):
        """Run the trading agents graph for a company on a specific date.

        ``asset_type`` selects between the stock pipeline (default) and the
        crypto pipeline (``"crypto"``) shipped in #567 — the CLI auto-detects
        from the ticker; programmatic callers pass it explicitly. When
        ``checkpoint_enabled`` is set in config, the graph is recompiled with
        a per-ticker SqliteSaver so a crashed run can resume from the last
        successful node on a subsequent invocation with the same ticker+date.

        Returns ``(final_state, signal)`` where ``signal`` is one of the 5-tier
        ratings (Buy / Overweight / Hold / Underweight / Sell) or ``"REVIEW"``
        when the decision had no parseable rating (#1170); guard with
        ``tradingagents.agents.rating.is_review`` before mapping it to the
        PortfolioRating enum.
        """
        trade_date = _validate_trade_date(trade_date)

        with (
            run_config(self.config),
            self.checkpoint_scope(
                company_name, trade_date, asset_type, portfolio
            ) as thread_id_value,
        ):
            return self._run_graph(
                company_name,
                trade_date,
                asset_type=asset_type,
                checkpoint_thread_id=thread_id_value,
                portfolio=portfolio,
            )

    def create_run_state(self, company_name, trade_date, asset_type: str = "stock", portfolio=None):
        """Build a run's initial state; propagate() and the CLI both start here.

        Injects the resolved instrument identity for every agent (#814). The
        memory log's lessons are not here: the graph's Memory Log step settles
        and loads them alongside the analysts (see ``_memory_step``).
        """
        trade_date = _validate_trade_date(trade_date)
        if asset_type == "crypto" and date.fromisoformat(trade_date) > datetime.now(UTC).date():
            raise ValueError(f"trade_date cannot be in the future UTC: {trade_date}")
        if getattr(self, "_resuming", False):
            return None
        current = date.fromisoformat(trade_date) == datetime.now(UTC).date()
        analyzed = crypto_base(company_name) if asset_type == "crypto" else None
        needed = {analyzed} if analyzed in {"BTC", "ETH", "SOL"} else set()
        if (
            asset_type == "crypto"
            and current
            and portfolio is not None
            and portfolio.currency in ("USD", "USDT")
        ):
            needed.update(
                crypto_base(p.ticker)
                for p in portfolio.positions
                if p.quantity != 0 and p.mark_price is None
            )
        spot_contexts = tuple(
            collect_spot_prices(
                SpotPriceRequest(
                    asset=asset,
                    analysis_date=None if current else date.fromisoformat(trade_date),
                )
            )
            for asset in ("BTC", "ETH", "SOL")
            if asset in needed
        )
        crypto_market_data = next(
            (context.model_dump_json() for context in spot_contexts if context.asset == analyzed),
            "",
        )
        state = self.propagator.create_initial_state(
            company_name,
            trade_date,
            asset_type=asset_type,
            instrument_context=self.resolve_instrument_context(
                company_name, asset_type, trade_date
            ),
            crypto_market_data=crypto_market_data,
        )
        if analyzed == "ETH":
            state["crypto_relative_evidence"] = collect_relative_prices(
                RelativePriceRequest(
                    analysis_date=None if current else date.fromisoformat(trade_date)
                )
            ).model_dump_json()
            state["relative_bias_7d"] = "REVIEW"
        return initialize_decisions(state, portfolio, spot_contexts, current=current)

    def record_decision(self, company_name, trade_date, final_state):
        """Record a finished run: its state log, and its decision in the memory log
        for reflection on the next same-ticker run. propagate() and the CLI both end here."""
        self._log_state(trade_date, final_state)
        decision = final_state.get("final_trade_decision")
        if not decision:
            logger.warning(
                "No final decision for %s on %s; nothing added to the memory log",
                company_name,
                trade_date,
            )
            return
        extensions = None
        if final_state.get("asset_type") == "crypto":
            snapshot, forecast = run_facts(final_state)
            settle_forecasts(self.memory_log, final_state)
            extensions = {"report_snapshot": snapshot.model_dump(mode="json")}
            if forecast is not None:
                extensions["futures_forecast"] = forecast.model_dump(mode="json")
        self.memory_log.store_decision(
            ticker=company_name,
            trade_date=trade_date,
            final_trade_decision=decision,
            rating=run_rating(final_state),
            extensions=extensions,
            **(
                {"relative_signal": signal}
                if (signal := relative_signal(final_state, run_rating(final_state))) is not None
                else {}
            ),
        )

    def _run_graph(
        self,
        company_name,
        trade_date,
        asset_type: str = "stock",
        checkpoint_thread_id: str | None = None,
        portfolio=None,
    ):
        """Execute the graph and write the resulting state to disk and memory log."""
        init_agent_state = self.create_run_state(company_name, trade_date, asset_type, portfolio)
        args = self.propagator.get_graph_args()

        # Inject the checkpoint thread_id (from checkpoint_scope) so the same
        # ticker+date+graph-shape resumes; a different one starts fresh (#1089).
        if checkpoint_thread_id is not None:
            args.setdefault("config", {}).setdefault("configurable", {})["thread_id"] = (
                checkpoint_thread_id
            )

        # None resumes an existing checkpoint; init_agent_state starts fresh (#1249).
        graph_input = self.checkpoint_input(init_agent_state)
        if self.debug:
            # A state repeats the messages before it, so each prints once (#1027).
            final_state, printed = {}, set()
            for messages, state in self.stream_run(graph_input, **args):
                for msg in messages:
                    key = getattr(msg, "id", None) or (
                        type(msg).__name__,
                        getattr(msg, "content", None),
                    )
                    if key not in printed:
                        printed.add(key)
                        msg.pretty_print()
                if state is not None:
                    final_state.update(state)
        else:
            final_state = self.graph.invoke(graph_input, **args)

        self.record_decision(company_name, trade_date, final_state)

        # Clear checkpoint on successful completion to avoid stale state.
        self.clear_checkpoint_on_success(company_name, trade_date, asset_type, portfolio)

        return final_state, run_rating(final_state)
