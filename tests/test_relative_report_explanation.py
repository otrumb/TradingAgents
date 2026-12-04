import json
from copy import deepcopy
from decimal import Decimal
from pathlib import Path
from typing import Literal, assert_never

import pytest
from pydantic import ValidationError

from tests.test_crypto_relative import evidence
from tradingagents.reporting import write_report_tree


@pytest.mark.parametrize("language", ["English", "Vietnamese"])
@pytest.mark.parametrize(
    "prices,signal,ema20,ema50,momentum",
    [
        (range(1, 51), "ETH_OUTPERFORM", "40.5", "25.5", "0.162790697674418604651162791"),
        (range(50, 0, -1), "BTC_OUTPERFORM", "10.5", "25.5", "-0.875"),
        ([1] * 50, "NEUTRAL", "1", "1", "0"),
    ],
)
def test_saved_summary_exposes_exact_finalized_baseline_without_mutating_facts(
    tmp_path: Path,
    prices: range | list[int],
    signal: str,
    ema20: str,
    ema50: str,
    momentum: str,
    language: str,
) -> None:
    from tradingagents.relative_run import relative_signal

    source = evidence(Decimal(price) for price in prices)
    state = {
        "company_of_interest": "ETHUSD",
        "asset_type": "crypto",
        "trade_date": "2024-02-29",
        "final_rating": "Sell",
        "relative_bias_7d": "BTC_OUTPERFORM",
        "relative_bias_provenance": "structured",
        "crypto_relative_evidence": source.model_dump_json(),
        "final_trade_decision": "ETHBTC close 999; EMA20 999; EMA50 999; momentum 999",
    }
    original = deepcopy(state)
    journal_facts = relative_signal(state, "Sell")

    report = write_report_tree(
        state, "ETHUSD", tmp_path, html=False, settings={"output_language": language}
    )

    summary = (tmp_path / "0_summary" / "decision.md").read_text(encoding="utf-8")
    fields = dict(
        line.removeprefix("- ").split(": ", 1)
        for line in summary.splitlines()
        if line.startswith("- ") and ": " in line
    )
    assert fields["ETHBTC Close"] == str(prices[-1])
    assert fields["ETHBTC EMA20"] == ema20
    assert fields["ETHBTC EMA50"] == ema50
    assert fields["ETHBTC 7-Day Momentum (fraction)"] == momentum
    assert fields["Deterministic Baseline"] == signal
    assert fields["Relative 7-Day Bias"] == "BTC_OUTPERFORM"
    assert fields["Relative Bias Provenance"] == "structured"
    assert fields["Absolute Bias"] == "Sell"
    assert summary in report.read_text(encoding="utf-8")
    assert json.loads((tmp_path / "evidence" / "crypto_ethbtc_relative.json").read_text()) == (
        source.model_dump(mode="json")
    )
    assert state == original
    assert relative_signal(state, "Sell") == journal_facts


@pytest.mark.parametrize("history", ["missing", "empty", "short", "gap"])
@pytest.mark.parametrize("language", ["English", "Vietnamese"])
def test_unavailable_history_never_displays_partial_baseline_metrics(
    tmp_path: Path, history: Literal["missing", "empty", "short", "gap"], language: str
) -> None:
    source = evidence(Decimal(price) for price in range(1, 52))
    raw = source.model_dump(mode="json")
    match history:
        case "missing":
            payload = ""
        case "empty":
            raw["daily_candles"] = []
            raw["daily_failure"] = {"kind": "transport", "detail": "offline"}
            payload = json.dumps(raw)
        case "short":
            raw["daily_candles"] = raw["daily_candles"][:49]
            payload = json.dumps(raw)
        case "gap":
            del raw["daily_candles"][20]
            payload = json.dumps(raw)
        case unreachable:
            assert_never(unreachable)
    state = {
        "company_of_interest": "ETHUSD",
        "asset_type": "crypto",
        "trade_date": "2024-02-29",
        "crypto_relative_evidence": payload,
    }

    before = deepcopy(state)
    write_report_tree(state, "ETHUSD", tmp_path, html=False, settings={"output_language": language})

    summary = (tmp_path / "0_summary" / "decision.md").read_text(encoding="utf-8")
    assert "Deterministic Baseline: UNAVAILABLE" in summary
    assert not any(line.startswith("- ETHBTC ") for line in summary.splitlines())
    assert state == before


@pytest.mark.parametrize("malformation", ["json", "nonfinite", "unfinished", "symbol"])
def test_malformed_relative_evidence_rejects_before_saving_summary(
    tmp_path: Path, malformation: Literal["json", "nonfinite", "unfinished", "symbol"]
) -> None:
    raw = evidence(Decimal(price) for price in range(1, 51)).model_dump(mode="json")
    match malformation:
        case "json":
            payload = "{"
        case "nonfinite":
            raw["daily_candles"][-1]["close"] = "NaN"
            payload = json.dumps(raw)
        case "unfinished":
            raw["daily_candles"][-1]["finality"] = "intraday_not_daily_close"
            payload = json.dumps(raw)
        case "symbol":
            raw["symbol"] = "ETHUSDT"
            payload = json.dumps(raw)
        case unreachable:
            assert_never(unreachable)
    state = {
        "company_of_interest": "ETHUSD",
        "asset_type": "crypto",
        "trade_date": "2024-02-29",
        "crypto_relative_evidence": payload,
    }

    with pytest.raises(ValidationError):
        write_report_tree(state, "ETHUSD", tmp_path, html=False)

    assert not (tmp_path / "0_summary" / "decision.md").exists()


@pytest.mark.parametrize("ticker,asset_type", [("BTCUSD", "crypto"), ("AAPL", "stock")])
def test_non_eth_reports_keep_existing_sections_without_relative_summary(
    tmp_path: Path, ticker: str, asset_type: str
) -> None:
    state = {
        "company_of_interest": ticker,
        "asset_type": asset_type,
        "final_rating": "Sell",
        "final_trade_decision": "Sell",
    }

    report = write_report_tree(state, ticker, tmp_path, html=False)

    assert not (tmp_path / "0_summary" / "decision.md").exists()
    assert "Sell" in (tmp_path / "5_portfolio" / "decision.md").read_text(encoding="utf-8")
    assert "ETHBTC" not in report.read_text(encoding="utf-8")
