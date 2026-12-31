"""Immutable, current-run portfolio valuation from public Spot evidence."""

from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Final

from pydantic import Field

from tradingagents.dataflows.crypto_models import Asset, FrozenModel, SourceFailure
from tradingagents.dataflows.crypto_spot_models import (
    IntradayPrice,
    PositivePrice,
    SpotPriceContext,
)
from tradingagents.dataflows.symbols import crypto_base, normalize_symbol
from tradingagents.portfolio import PortfolioContext

SUPPORTED: Final[tuple[Asset, ...]] = ("BTC", "ETH", "SOL")
SPOT_COST_CURRENCIES: Final = frozenset({"USD", "USDT", "USDC"})


class RuntimeValuation(FrozenModel):
    portfolio: PortfolioContext
    marks: tuple[IntradayPrice, ...] = ()
    failures: tuple[SourceFailure, ...] = ()
    value_source: str
    runtime_only_assets: frozenset[Asset] = Field(default_factory=frozenset, exclude=True)

    def spot_report_evidence(self, ticker: str) -> "SpotValuationEvidence":
        """Capture report facts from the same enriched book used for allocation."""
        lots = tuple(p for p in self.portfolio.positions_in(ticker) if p.quantity != 0)
        marks = {p.mark_price for p in lots}
        complete = None not in marks and len(marks) <= 1
        currency = self.portfolio.currency
        asset = crypto_base(ticker)
        cash = self.portfolio.cash
        evidence = SpotValuationEvidence(
            marks_complete=complete,
            currency=currency,
            cash=Decimal(str(cash)) if cash is not None else None,
        )
        if not complete or not lots or asset is None or currency not in SPOT_COST_CURRENCIES:
            return evidence

        # Only an entirely canonical holding with runtime marks can use this exception.
        # The canonical ticker identifies the asset; the explicit USDT book labels its basis.
        canonical = f"{asset}-USD"
        canonical_usdt = (
            currency == "USDT"
            and asset in self.runtime_only_assets
            and all(lot.ticker.strip().upper() == canonical for lot in lots)
        )
        quantity = cost = marked_value = Decimal(0)
        for lot in lots:
            # Allocation aliases fold quotes together; never use that as proof of common basis.
            symbol = lot.ticker.strip().upper().rstrip("+").replace("-", "")
            basis, mark = lot.average_price, lot.mark_price
            if (
                (not canonical_usdt and symbol != f"{asset}{currency}")
                or lot.quantity <= 0
                or basis is None
                or basis <= 0
                or mark is None
                or mark <= 0
            ):
                return evidence
            units = Decimal(str(lot.quantity))
            quantity += units
            cost += units * Decimal(str(basis))
            marked_value += units * Decimal(str(mark))
        return SpotValuationEvidence(
            marks_complete=complete,
            currency=currency,
            cash=evidence.cash,
            held_cost=SpotHeldCost(
                ticker=normalize_symbol(ticker),
                quantity=quantity,
                total_cost=cost,
                marked_value=marked_value,
                usd_parity=currency == "USD" and any(mark.asset == asset for mark in self.marks),
            ),
        )


class SpotHeldCost(FrozenModel):
    """Complete long-lot cost and mark totals, in the enclosing book currency."""

    ticker: str
    quantity: PositivePrice
    total_cost: PositivePrice
    marked_value: PositivePrice
    usd_parity: bool = Field(strict=True)


class SpotValuationEvidence(FrozenModel):
    """Report-only provenance; completeness ignores zero-quantity legs."""

    marks_complete: bool = Field(strict=True)
    currency: str | None
    cash: Decimal | None = None
    held_cost: SpotHeldCost | None = None


def enrich_portfolio(
    book: PortfolioContext, evidence: tuple[SpotPriceContext, ...]
) -> RuntimeValuation:
    """Apply trusted intraday marks only; never substitute entry or daily prices."""
    prices = {str(item.asset): item.intraday for item in evidence if item.intraday is not None}
    positions = []
    used: set[Asset] = set()
    caller_marked: set[str] = set()
    failures = []
    for position in book.positions:
        asset = crypto_base(position.ticker)
        if position.mark_price is not None or position.quantity == 0:
            if position.quantity != 0 and asset is not None:
                caller_marked.add(asset)
            positions.append(position)
            continue
        price = prices.get(asset) if asset is not None else None
        if price is not None and book.currency in ("USD", "USDT"):
            positions.append(position.model_copy(update={"mark_price": float(price.price)}))
            used.add(price.asset)
        else:
            positions.append(position)
            failure = next(
                (item.intraday_failure for item in evidence if item.asset == asset), None
            )
            failures.append(
                SourceFailure(
                    kind="unavailable",
                    detail=f"{position.ticker}: "
                    + (
                        failure.model_dump_json()
                        if failure is not None
                        else "no eligible current Spot mark in portfolio currency"
                    ),
                )
            )
    value = book.portfolio_value
    source = "caller" if value is not None else "unavailable"
    if (
        value is None
        and book.cash is not None
        and all(p.quantity == 0 or p.mark_price is not None for p in positions)
    ):
        total = Decimal(str(book.cash)) + sum(
            (
                Decimal(str(p.quantity)) * Decimal(str(p.mark_price))
                for p in positions
                if p.mark_price is not None
            ),
            Decimal(0),
        )
        if total > 0:
            value = float(total)
            source = "cash plus signed marked holdings; pending orders excluded"
    return RuntimeValuation(
        portfolio=book.model_copy(update={"positions": tuple(positions), "portfolio_value": value}),
        marks=tuple(prices[asset] for asset in SUPPORTED if asset in used),
        failures=tuple(failures),
        value_source=source,
        runtime_only_assets=frozenset(used - caller_marked),
    )


def render_runtime_portfolio(
    book: PortfolioContext,
    ticker: str,
    trade_date: str,
    *,
    evidence: tuple[SpotPriceContext, ...] = (),
) -> str:
    """Render and size from supplied current-run evidence without collecting."""
    current = date.fromisoformat(trade_date) == datetime.now(UTC).date()
    result = enrich_portfolio(book, evidence if current else ())
    return render_runtime_valuation(result, ticker, current)


def render_runtime_valuation(result: RuntimeValuation, ticker: str, current: bool) -> str:
    note = result.model_dump_json(exclude={"portfolio"})
    gating = "current UTC date" if current else "current Spot fetch disabled for non-current date"
    quote = "USDT Spot quote; USD uses 1:1 USDT/USD assumption; no FX conversion"
    value = result.portfolio.portfolio_value
    value_line = f"\n- Portfolio value: {value:,.8g}" if value is not None else ""
    return (
        result.portfolio.render(ticker)
        + value_line
        + f"\nRuntime valuation ({gating}; {quote}): {note}"
    )
