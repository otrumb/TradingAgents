import json
from pathlib import Path

import pytest

from tests.settlement_fixtures import outcome as detailed_outcome
from tests.test_journal_audit import frame
from tradingagents.backtest_summary import summarize_entries
from tradingagents.journal_audit import AuditQuery, audit_journal
from tradingagents.memory import TradingMemoryLog, journal_records as codec
from tradingagents.memory.relative_signal import RelativeSignalError


def signal(ai: str = "ETH_OUTPERFORM") -> codec.JSONObject:
    return {
        "absolute_bias": "Underweight",
        "relative_bias_7d": ai,
        "baseline": {
            "method": "ethbtc-momentum",
            "version": 1,
            "lookback_days": 7,
            "return_7d": "-0.03",
            "neutral_threshold": "0.01",
            "bias": "BTC_OUTPERFORM",
        },
    }


def relative_frame(start: int, ai: str = "ETH_OUTPERFORM", alpha: float = 0.02) -> bytes:
    document = codec.decode(frame(start, alpha=alpha, benchmark=("binance_spot", "BTCUSDT")))[
        0
    ].document
    document["relative_signal"] = signal(ai)
    return codec.encode(document)


@pytest.mark.parametrize("detailed", [False, True])
def test_store_and_settle_preserve_decision_facts_and_unrelated_extensions(
    tmp_path: Path, detailed: bool
) -> None:
    path = tmp_path / "journal"
    journal = TradingMemoryLog({"memory_log_path": str(path)})
    facts = signal()
    journal.store_decision("ETHUSDT", "2026-01-01", "private", "Underweight", relative_signal=facts)
    document = codec.decode(path.read_bytes())[0].document
    document["unrelated"] = {"keep": [1, "x"]}
    path.write_bytes(codec.encode(document))

    outcome = detailed_outcome()
    assert journal.update_with_outcome(
        "ETHUSDT",
        "2026-01-01",
        outcome.raw_return,
        outcome.alpha_return,
        outcome.window_count,
        "lesson",
        detailed_outcome=outcome if detailed else None,
    )

    settled = codec.decode(path.read_bytes())[0]
    assert settled.document["relative_signal"] == facts
    assert settled.entry["relative_signal"] == facts
    assert settled.document["unrelated"] == {"keep": [1, "x"]}


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {**signal(), "absolute_bias": "Buy"},
        {**signal(), "relative_bias_7d": "Buy"},
        *(
            {**signal(), "baseline": {**signal()["baseline"], "return_7d": value}}
            for value in ["-0.030", "NaN", "1e-2", 0.01, "-0", "0.02"]
        ),
    ],
)
def test_malformed_reserved_extension_stays_opaque_through_settlement_and_rotation(
    tmp_path: Path, bad: codec.JSONValue
) -> None:
    path = tmp_path / "journal"
    document = codec.pending_document("2026-01-01", "ETHUSDT", "Underweight", "private")
    document["relative_signal"] = bad
    opaque = b"\x1e " + json.dumps(document, indent=None).encode() + b"\r\n"
    path.write_bytes(opaque)
    journal = TradingMemoryLog({"memory_log_path": str(path), "memory_log_max_entries": 1})
    assert codec.decode(opaque)[0].entry is None
    for day in ["2026-02-01", "2026-03-01"]:
        journal.store_decision("BTC", day, "Buy")
        journal.update_with_outcome("BTC", day, 0.01, 0.02, 7, "lesson")
    assert path.read_bytes().startswith(opaque)


def test_invalid_new_facts_reject_before_append(tmp_path: Path) -> None:
    path = tmp_path / "journal"
    journal = TradingMemoryLog({"memory_log_path": str(path)})
    with pytest.raises(RelativeSignalError):
        journal.store_decision("ETHUSDT", "2026-01-01", "Buy", "Buy", relative_signal=signal())
    assert not path.exists()


@pytest.mark.parametrize(
    "bias,provenance",
    [("ETH_OUTPERFORM", "structured"), ("REVIEW", None)],
)
def test_record_decision_stores_ema_baseline_and_independent_relative_bias(
    tmp_path, bias, provenance
):
    from decimal import Decimal

    from tests.test_crypto_relative import evidence
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    graph = object.__new__(TradingAgentsGraph)
    graph.config = {"results_dir": str(tmp_path)}
    graph.selected_analysts = ()
    graph.memory_log = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal")})
    from tradingagents.graph.propagation import Propagator

    initial = Propagator().create_initial_state("ETHUSD", "2024-02-29", "crypto")
    state = {
        **initial,
        "investment_plan": "analysis",
        "trader_investment_plan": "analysis",
        "company_of_interest": "ETHUSD",
        "asset_type": "crypto",
        "trade_date": "2024-02-29",
        "final_trade_decision": "**Rating**: Sell",
        "final_rating": "Sell",
        "relative_bias_7d": bias,
        "crypto_relative_evidence": evidence(
            Decimal(i) for i in range(50, 0, -1)
        ).model_dump_json(),
    }
    if provenance is not None:
        state["relative_bias_provenance"] = provenance

    graph.record_decision("ETHUSD", "2024-02-29", state)

    entry = graph.memory_log.load_entries()[0]
    assert entry["relative_signal"]["absolute_bias"] == entry["rating"] == "Sell"
    assert entry["relative_signal"]["relative_bias_7d"] == bias
    assert entry["relative_signal"]["relative_bias_provenance"] == (
        provenance or "missing_or_schema_failure"
    )
    assert entry["relative_signal"]["baseline"]["bias"] == "BTC_OUTPERFORM"


@pytest.mark.parametrize(
    "bias,provenance",
    [
        ("ETH_OUTPERFORM", "structured"),
        ("REVIEW", "structured_review"),
        ("BTC_OUTPERFORM", "fallback_parsed"),
        ("REVIEW", "fallback_parsed"),
        ("REVIEW", "missing_or_schema_failure"),
    ],
)
def test_relative_provenance_survives_journal_codec(bias, provenance):
    document = codec.pending_document("2026-01-01", "ETHUSDT", "Underweight", "private")
    facts = {**signal(bias), "relative_bias_provenance": provenance}
    document["relative_signal"] = facts

    record = codec.decode(codec.encode(document))[0]

    assert record.entry["relative_signal"] == facts


@pytest.mark.parametrize(
    "bias,provenance",
    [
        ("REVIEW", "structured"),
        ("ETH_OUTPERFORM", "structured_review"),
        ("ETH_OUTPERFORM", "missing_or_schema_failure"),
        ("REVIEW", "unknown"),
        ("REVIEW", None),
    ],
)
def test_relative_provenance_rejects_invalid_or_inconsistent_facts(bias, provenance):
    from tradingagents.memory.relative_signal import validate_relative_signal

    with pytest.raises(RelativeSignalError):
        validate_relative_signal(
            {**signal(bias), "relative_bias_provenance": provenance}, "Underweight"
        )


def test_paired_selection_opposite_predictions_exact_alpha_and_missing_extension(
    tmp_path: Path,
) -> None:
    path = tmp_path / "journal"
    alpha = 1.2345678901234567e-19
    path.write_bytes(
        frame(0, benchmark=("binance_spot", "BTCUSDT"))
        + relative_frame(8, alpha=alpha)
        + relative_frame(9, "BTC_OUTPERFORM", -0.5)
        + relative_frame(15, "BTC_OUTPERFORM", -0.5)
        + relative_frame(16, alpha=alpha)
    )

    audit = audit_journal(path, AuditQuery(min_sample=1))
    entries = [r.entry for r in codec.decode(path.read_bytes()) if r.entry is not None]
    comparison = audit.relative_comparison

    assert comparison == summarize_entries(entries, min_sample=1).relative_comparison
    assert (comparison.candidates, comparison.count, comparison.excluded_overlap) == (5, 3, 2)
    assert (comparison.ai.count, comparison.ai.hit_rate, comparison.ai.mean_alpha_hex) == (
        2,
        1,
        alpha.hex(),
    )
    assert (
        comparison.baseline.count,
        comparison.baseline.hit_rate,
        comparison.baseline.mean_alpha_hex,
    ) == (2, 0, (-alpha).hex())
    payload = json.loads(audit.render_json())["relative_comparison"]
    assert payload == comparison.aggregate()
    assert "private" not in audit.render_json()
    assert "physical_index" not in json.dumps(payload)


@pytest.mark.parametrize("ai", ["NEUTRAL", "REVIEW"])
def test_unscored_ai_keeps_same_selected_window_for_baseline(tmp_path: Path, ai: str) -> None:
    path = tmp_path / "journal"
    path.write_bytes(relative_frame(0, ai) + relative_frame(0, "BTC_OUTPERFORM", -0.5))
    comparison = audit_journal(path, AuditQuery(min_sample=1)).relative_comparison
    assert (comparison.count, comparison.excluded_overlap) == (1, 1)
    assert comparison.ai.count == 0
    assert comparison.baseline.count == 1
    assert comparison.baseline.mean_alpha == -0.02


def test_neutral_baseline_is_unscored_at_inclusive_threshold(tmp_path: Path) -> None:
    path = tmp_path / "journal"
    document = codec.decode(relative_frame(0))[0].document
    document["relative_signal"]["baseline"].update(return_7d="-0.01", bias="NEUTRAL")
    path.write_bytes(codec.encode(document))

    comparison = audit_journal(path).relative_comparison

    assert comparison.count == comparison.ai.count == 1
    assert comparison.baseline.count == 0
    assert comparison.baseline.mean_alpha is None


def test_btc_ai_and_eth_baseline_score_opposite_directions(tmp_path: Path) -> None:
    path = tmp_path / "journal"
    document = codec.decode(relative_frame(0, "BTC_OUTPERFORM", -0.125))[0].document
    document["relative_signal"]["baseline"].update(return_7d="0.02", bias="ETH_OUTPERFORM")
    path.write_bytes(codec.encode(document))

    comparison = audit_journal(path, AuditQuery(min_sample=1)).relative_comparison

    assert (comparison.ai.hit_rate, comparison.ai.mean_alpha) == (1, 0.125)
    assert (comparison.baseline.hit_rate, comparison.baseline.mean_alpha) == (0, -0.125)


@pytest.mark.parametrize(
    "field,value",
    [
        ("asset", {"provider": "yahoo", "symbol": "ETHUSDT"}),
        ("benchmark", {"provider": "cash", "symbol": "USDT"}),
        ("window", {"kind": "trading_sessions", "count": 7}),
    ],
)
def test_other_measurements_do_not_enter_relative_comparison(
    tmp_path: Path, field: str, value: codec.JSONObject
) -> None:
    path = tmp_path / "journal"
    document = codec.decode(relative_frame(0))[0].document
    document["outcome"][field].update(value)
    path.write_bytes(codec.encode(document))

    assert audit_journal(path).relative_comparison.candidates == 0
