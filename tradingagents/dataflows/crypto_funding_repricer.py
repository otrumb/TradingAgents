"""Offline funding debit for a single 1h-bar replay exit."""

from datetime import datetime
from decimal import Context, Decimal, localcontext
from typing import Literal

from .crypto_watch_funding import (
    FundingHistory,
    _exit_cutoff,
    _required_settlements,
    _settlement_debit,
)


def funding_debit(
    history: FundingHistory,
    *,
    start: datetime,
    exit_close: datetime,
    entry_price: Decimal,
    direction: Literal["long", "short"],
    stopped: bool,
) -> Decimal:
    """Return signed funding debit as a fraction of positive entry price.

    Times are aware: ``start`` is the 1h entry bar open; ``exit_close`` is the
    inclusive exit bar close (next open minus 1 ms). Exclude the entry slot,
    the next open after expiry, and, if stopped, the entire exit bar including
    its open. Missing held slots raise FundingReplayError. Positive rates
    debit longs and credit shorts using each recorded settlement mark.
    """
    cutoff = _exit_cutoff(exit_close, stopped=stopped)
    settlements = (item for _, item in _required_settlements(history, start, cutoff))
    with localcontext(Context(prec=28)):
        return _settlement_debit(settlements, entry_price, direction)
