"""ETHBTC run evidence and independent Portfolio Manager relative decision."""

import re
from datetime import date, timedelta
from decimal import Decimal
from enum import StrEnum

from pydantic import Field

from tradingagents.agents.schemas import PortfolioDecision
from tradingagents.dataflows.crypto_models import ContextContractError, FrozenModel
from tradingagents.dataflows.crypto_relative import calculate_relative_baseline
from tradingagents.dataflows.crypto_relative_models import RelativeBaseline, RelativePriceContext
from tradingagents.dataflows.symbols import crypto_base
from tradingagents.memory.journal_outcomes import JSONObject
from tradingagents.memory.relative_signal import RelativeBiasProvenance


class RelativeBias(StrEnum):
    ETH_OUTPERFORM = "ETH_OUTPERFORM"
    NEUTRAL = "NEUTRAL"
    BTC_OUTPERFORM = "BTC_OUTPERFORM"
    REVIEW = "REVIEW"


class RelativePortfolioDecision(PortfolioDecision, FrozenModel):
    relative_bias_7d: RelativeBias = Field(
        description="Independent AI ETH-vs-BTC outlook over 7 days. rating remains absolute. "
        "ETH_OUTPERFORM / NEUTRAL / BTC_OUTPERFORM / REVIEW. Never controls Spot action or sizing.",
    )


def is_relative_run(state: dict) -> bool:
    return (
        state.get("asset_type") == "crypto" and crypto_base(state["company_of_interest"]) == "ETH"
    )


def relative_evidence(state: dict) -> RelativePriceContext | None:
    raw = state.get("crypto_relative_evidence")
    if not raw:
        return None
    evidence = RelativePriceContext.model_validate_json(raw)
    trade_date = date.fromisoformat(state["trade_date"])
    if (
        not is_relative_run(state)
        or (evidence.analysis_date is not None and evidence.analysis_date != trade_date)
        or any(c.cutoff.date() > trade_date + timedelta(days=1) for c in evidence.daily_candles)
    ):
        raise ContextContractError(field="relative evidence identity/date")
    # A current snapshot belongs to its original run date, even after resume.
    if evidence.analysis_date is None and any(
        observation.server_time.date() != trade_date
        for observation in (*evidence.daily_candles,)
        if observation.server_time is not None
    ):
        raise ContextContractError(field="relative current evidence date")
    if evidence.intraday is not None and evidence.intraday.server_time.date() != trade_date:
        raise ContextContractError(field="relative intraday evidence date")
    return evidence


def extract_relative_bias(text: str) -> RelativeBias | None:
    labels = re.findall(
        r"(?im)^\s*(?:[-#]+\s*)?\*{0,2}(?:Relative 7-Day Bias|relative_bias_7d)"
        r"\*{0,2}\s*:\s*\*{0,2}(ETH_OUTPERFORM|NEUTRAL|BTC_OUTPERFORM|REVIEW)"
        r"\b\*{0,2}\s*$",
        text,
    )
    return (
        RelativeBias(labels[0].upper()) if len({label.upper() for label in labels}) == 1 else None
    )


def parse_relative_bias(text: str) -> RelativeBias:
    return extract_relative_bias(text) or RelativeBias.REVIEW


def relative_prompt(state: dict) -> str:
    if not is_relative_run(state):
        return ""
    evidence = relative_evidence(state)
    facts = "unavailable"
    if evidence is not None:
        baseline = calculate_relative_baseline(evidence)
        facts = (
            f"ETHBTC finalized daily observations: {len(evidence.daily_candles)}; "
            f"EMA20={baseline.ema20}; EMA50={baseline.ema50}; "
            f"7-day return={baseline.momentum_7d}; deterministic baseline={baseline.signal}."
        )
    return (
        "\nAbsolute rating and relative outlook are independent; contradictory directions are valid. "
        "Only absolute rating drives Spot action and sizing. Give your own ETH-vs-BTC outlook "
        "over the next 7 days, using compact ETHBTC facts plus debate evidence. "
        "Do not copy the deterministic baseline as your AI judgment. "
        "Missing evidence warrants REVIEW. Add explicit line **Relative 7-Day Bias**: "
        "ETH_OUTPERFORM / NEUTRAL / BTC_OUTPERFORM / REVIEW.\n" + facts + "\n"
    )


def decimal_text(value: Decimal) -> str:
    text = format(value, "f")
    return (text.rstrip("0").rstrip(".") if "." in text else text) if value else "0"


def baseline_document(baseline: RelativeBaseline) -> JSONObject:
    return {
        "method": "ethbtc-ema-momentum",
        "version": 1,
        "lookback_days": 7,
        "bias": baseline.signal.value,
        "ema20": decimal_text(baseline.ema20) if baseline.ema20 is not None else None,
        "ema50": decimal_text(baseline.ema50) if baseline.ema50 is not None else None,
        "return_7d": decimal_text(baseline.momentum_7d)
        if baseline.momentum_7d is not None
        else None,
        "unavailable_reason": baseline.unavailable_reason,
    }


def relative_signal(state: dict, rating: str) -> JSONObject | None:
    if not is_relative_run(state):
        return None
    evidence = relative_evidence(state)
    if evidence is None:
        return None
    return {
        "absolute_bias": rating,
        "relative_bias_7d": RelativeBias(state.get("relative_bias_7d") or "REVIEW").value,
        "relative_bias_provenance": RelativeBiasProvenance(
            state.get("relative_bias_provenance")
            or RelativeBiasProvenance.MISSING_OR_SCHEMA_FAILURE
        ).value,
        "baseline": baseline_document(calculate_relative_baseline(evidence)),
    }
