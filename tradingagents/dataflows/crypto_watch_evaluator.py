"""Decimal EMA watch rules with deterministic quality-first wait precedence."""

from datetime import datetime
from decimal import Decimal
from typing import Literal, TypedDict, assert_never

from .crypto_models import Asset, ContextContractError
from .crypto_spot_models import SpotSymbol
from .crypto_watch_diagnostics import PULLBACK_CONDITIONS, diagnose_watch
from .crypto_watch_models import (
    DURATIONS,
    FRESHNESS,
    REQUIRED,
    WATCH_DECISION_HISTORY_LIMIT,
    Direction,
    WatchCondition,
    WatchDecision,
    WatchSnapshot,
)
from .crypto_watch_report import render_watch_details
from .crypto_watch_scenario_models import HypotheticalPlan, TargetCandidate


class _Evidence(TypedDict):
    asset: Asset
    symbol: SpotSymbol
    source: Literal["https://fapi.binance.com"]
    as_of: datetime | None
    cutoff: datetime | None
    observable_at: datetime | None
    latest_close_times: tuple[datetime | None, ...]
    statuses: tuple[Literal["ok", "unavailable", "insufficient_history", "stale"], ...]
    latest_closes: tuple[Decimal | None, ...]
    conditions: tuple[WatchCondition, ...]


class _Signals(TypedDict):
    bias: Direction
    setup: Direction
    trigger: Direction


def evaluate_watch(snapshot: WatchSnapshot) -> WatchDecision:
    """Resolve quality, bias, conflict, setup, then trigger; emit one wait reason."""
    return _evaluate_watch(snapshot, require_pullback=True)


def _evaluate_watch(snapshot: WatchSnapshot, *, require_pullback: bool) -> WatchDecision:
    decision_snapshot = snapshot.model_copy(
        update={
            "series": tuple(
                series.model_copy(
                    update={
                        "candles": tuple(
                            candle
                            for candle in series.candles[-WATCH_DECISION_HISTORY_LIMIT:]
                            if series.decision_window_start is None
                            or candle.open_time >= series.decision_window_start
                        )
                    }
                )
                for series in snapshot.series
            )
        }
    )
    cutoff = decision_snapshot.cutoff
    statuses: list[Literal["ok", "unavailable", "insufficient_history", "stale"]] = []
    for series in decision_snapshot.series:
        candles = series.candles
        if cutoff is None or series.failure is not None or not candles:
            statuses.append("unavailable")
        elif len(candles) < REQUIRED[series.interval] or any(
            b.open_time - a.open_time != DURATIONS[series.interval]
            for a, b in zip(candles, candles[1:], strict=False)
        ):
            statuses.append("insufficient_history")
        elif cutoff - candles[-1].close_time > FRESHNESS[series.interval]:
            statuses.append("stale")
        else:
            statuses.append("ok")
    evidence: _Evidence = {
        "asset": decision_snapshot.asset,
        "symbol": decision_snapshot.symbol,
        "source": decision_snapshot.source,
        "as_of": cutoff,
        "cutoff": cutoff,
        "observable_at": decision_snapshot.observable_at,
        "latest_close_times": tuple(
            s.candles[-1].close_time if s.candles else None for s in decision_snapshot.series
        ),
        "statuses": tuple(statuses),
        "latest_closes": tuple(
            s.candles[-1].close if s.candles else None for s in decision_snapshot.series
        ),
        "conditions": (),
    }
    for reason in ("unavailable", "insufficient_history", "stale"):
        if reason in statuses:
            return WatchDecision(**evidence, reasons=(reason,))
    evidence["conditions"] = diagnose_watch(decision_snapshot)
    directions: list[Direction] = []
    for interval in ("1d", "4h", "1h"):
        active = tuple(
            c
            for c in evidence["conditions"]
            if c.interval == interval
            and (require_pullback or interval != "4h" or c.name not in PULLBACK_CONDITIONS)
        )
        long = all(c.met for c in active if c.name.startswith("long:"))
        short = all(c.met for c in active if c.name.startswith("short:"))
        directions.append("long" if long else "short" if short else "neutral")
    bias, setup, trigger = directions
    signals: _Signals = {"bias": bias, "setup": setup, "trigger": trigger}
    if bias == "neutral":
        return WatchDecision(**evidence, **signals, reasons=("neutral_bias",))
    if (setup != "neutral" and setup != bias) or (trigger != "neutral" and trigger != bias):
        return WatchDecision(**evidence, **signals, reasons=("timeframe_conflict",))
    if setup == "neutral":
        return WatchDecision(**evidence, **signals, reasons=("missing_setup",))
    if trigger == "neutral":
        return WatchDecision(**evidence, **signals, reasons=("missing_trigger",))
    match bias:
        case "long":
            action = "consider_long"
        case "short":
            action = "consider_short"
        case unreachable:
            assert_never(unreachable)
    four = decision_snapshot.series[1].candles
    if cutoff is None or decision_snapshot.observable_at is None:
        raise ContextContractError(field="watch aligned cutoff")
    reference = decision_snapshot.series[2].candles[-1].close
    match bias:
        case "long":
            basis = "high"
            favorable = [(c.high, c) for c in four[-20:] if c.high > reference]
        case "short":
            basis = "low"
            favorable = [(c.low, c) for c in four[-20:] if c.low < reference]
        case unreachable:
            assert_never(unreachable)
    candidate = None
    if favorable:
        price, candle = min(
            favorable, key=lambda item: (abs(item[0] - reference), cutoff - item[1].close_time)
        )
        candidate = TargetCandidate(
            source=decision_snapshot.source,
            market=decision_snapshot.market,
            symbol=decision_snapshot.symbol,
            price=price,
            open_time=candle.open_time,
            close_time=candle.close_time,
            basis=basis,
        )
    plan = HypotheticalPlan(
        direction=bias,
        decision_as_of=cutoff,
        observable_at=decision_snapshot.observable_at,
        invalidation=min(c.low for c in four[-4:-1])
        if bias == "long"
        else max(c.high for c in four[-4:-1]),
        swing_start=four[-4].open_time,
        swing_end=four[-2].close_time,
        confirmed_at=four[-1].close_time,
        target_candidate=candidate,
    )
    return WatchDecision(**evidence, **signals, action=action, hypothetical=plan)


def render_watch(decision: WatchDecision) -> str:
    """Render provenance and stage evidence without wall-clock-dependent content."""
    stamp = decision.as_of.isoformat() if decision.as_of is not None else "unavailable"
    lines = [
        f"- Asset: {decision.asset}",
        f"- Symbol: {decision.symbol}",
        f"- Source: {decision.source}",
        f"- as_of: {stamp}",
        f"- Decision: {decision.action}",
        f"- Wait reason: {', '.join(decision.reasons) or 'none'}",
        "",
        "| Stage | Signal | Latest close time | Status |",
        "| --- | --- | --- | --- |",
    ]
    for label, signal, close_time, status in zip(
        ("1d Bias", "4h Setup", "1h Trigger"),
        (decision.bias, decision.setup, decision.trigger),
        decision.latest_close_times,
        decision.statuses,
        strict=True,
    ):
        stamp = close_time.isoformat() if close_time is not None else "unavailable"
        lines.append(f"| {label} | {signal} | {stamp} | {status} |")
    return "\n".join(lines) + "\n\n" + render_watch_details(decision)
