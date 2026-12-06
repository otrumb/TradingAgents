from tradingagents.agents.context import build_instrument_context, resolve_instrument_identity
from tradingagents.dataflows.date_window import is_historical


class RunContext:
    def resolve_instrument_context(
        self, ticker: str, asset_type: str = "stock", trade_date: str | None = None
    ) -> str:
        identity = resolve_instrument_identity(ticker, asset_type)
        return build_instrument_context(ticker, asset_type, identity, trade_date)

    def _memory_as_of(self, trade_date) -> str | None:
        return str(trade_date) if is_historical(trade_date) else None
