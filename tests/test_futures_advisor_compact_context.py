import json
from datetime import datetime, timedelta, tzinfo
from decimal import Decimal
from pathlib import Path
from typing import Literal

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from tests.test_futures_advisor_evidence import STAMP, _live_watch, _positioning
from tests.test_futures_outlook import RetryModel, payload
from tests.test_futures_outlook_lifecycle import initial_state
from tradingagents.agents.analysts import crypto_analyst
from tradingagents.agents.futures_outlook import create_futures_outlook
from tradingagents.dataflows import crypto_context
from tradingagents.dataflows.crypto_live_models import LiveCryptoContext, LiveSourceSnapshot
from tradingagents.dataflows.crypto_models import Metric, SnapshotRequest, SourceFailure
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.futures_advisor_evidence import binance_advisor_context
from tradingagents.dataflows.futures_outlook_models import prepare_outlook_input
from tradingagents.graph.analyst_execution import ANALYST_NODE_SPECS
from tradingagents.graph.setup import _analyst_graph
from tradingagents.reporting import write_report_tree


def test_oversized_raw_options_reach_sidecar_but_not_futures_input(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class AnalystClock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> datetime:
            assert tz is not None
            return STAMP.astimezone(tz)

    source = _live_watch()
    collected = STAMP + timedelta(seconds=1)
    observed = collected + timedelta(milliseconds=461)
    verified = collected + timedelta(milliseconds=1071)
    positioning = LiveCryptoContext.model_validate_json(_positioning(collected, observed=observed))
    premium, *other_rows = positioning.snapshots
    irrelevant = premium.metrics[0].model_copy(update={"name": "UNUSED_BINANCE_METRIC"})
    premium = premium.model_copy(
        update={
            "premium_index_server_time": verified,
            "metrics": (*premium.metrics, irrelevant),
        }
    )
    options = LiveSourceSnapshot(
        source="deribit",
        venue="Deribit",
        endpoint="https://www.deribit.com/api/v2/public/get_book_summary_by_currency",
        fetched_at=collected,
        observed_at=observed,
        resolution="instant",
        coverage="BTC options",
        metrics=tuple(
            Metric(
                name="option_open_interest",
                value=Decimal(index),
                unit="contracts",
                observed_at=observed,
                resolution="instant",
                coverage=f"BTC-OPTION-{index}",
            )
            for index in range(4000)
        ),
    )
    context = LiveCryptoContext(asset="BTC", snapshots=(options, premium, *other_rows))
    requests: list[SnapshotRequest] = []

    def collect(request: SnapshotRequest) -> LiveCryptoContext:
        requests.append(request)
        return context

    monkeypatch.setattr(crypto_analyst, "datetime", AnalystClock)
    monkeypatch.setattr(crypto_context, "collect_crypto_context", collect)
    state = initial_state("BTCUSDT")
    state["trade_date"] = STAMP.date().isoformat()
    state["crypto_futures_watch_evidence"] = source.model_dump_json()
    state["crypto_futures_watch_data"] = evaluate_watch(source).model_dump_json()
    analyst = _analyst_graph(
        ANALYST_NODE_SPECS["crypto"],
        crypto_analyst.create_crypto_analyst(FakeListChatModel(responses=["Assessment"])),
        2,
    )
    state.update(analyst.invoke(state))
    model = RetryModel([payload(source, "balanced")])
    outlook = create_futures_outlook(model)(state).outlook
    assert outlook is not None and outlook.status == "available"
    state["crypto_futures_outlook_data"] = outlook.model_dump_json()
    write_report_tree(
        state, "BTC-USD", tmp_path, html=False, settings={"output_language": "English"}
    )

    assert len(requests) == model.calls == 1
    assert len(state["crypto_context_data"]) > 1_000_000
    compact = state["crypto_futures_advisor_context"]
    assert "BTC-OPTION-" not in compact and "UNUSED_BINANCE_METRIC" not in compact
    raw_sidecar = tmp_path / "evidence" / "crypto_context.json"
    assert LiveCryptoContext.model_validate_json(raw_sidecar.read_bytes()) == context
    report = (tmp_path / "0_summary" / "decision.md").read_text(encoding="utf-8")
    (later_mark,) = [line for line in report.splitlines() if line.startswith("- Later mark:")]
    assert "102.00 USDT" in later_mark and "premiumIndex" in later_mark

    advisor_context = json.loads(model.prompt.rsplit("\n", 1)[1])["context"]
    reference = advisor_context["price_reference"]
    assert (reference["source"], Decimal(reference["value_usdt"])) == ("binance_usdm_mark", 102)
    rows = {row["name"]: row for row in advisor_context["binance_usdm_context"]}
    for name, value in (("mark_price", 102), ("index_price", 100), ("mark_index_basis_pct", 2)):
        assert Decimal(rows[name]["value"]) == value
        assert datetime.fromisoformat(rows[name]["observed_at"]) == observed
        assert datetime.fromisoformat(rows[name]["collected_at"]) == collected
        assert datetime.fromisoformat(rows[name]["premium_index_server_time"]) == verified
    assert "BTC-OPTION-" not in model.prompt
    assert "UNUSED_BINANCE_METRIC" not in model.prompt


@pytest.mark.parametrize(
    ("case", "expected_source"),
    [
        ("legacy", "binance_usdm_mark"),
        ("legacy_oversized", "binance_usdm_closed_bar"),
        ("empty", "binance_usdm_closed_bar"),
        ("malformed", "binance_usdm_closed_bar"),
        ("null", "binance_usdm_closed_bar"),
        ("historical", "binance_usdm_closed_bar"),
        ("oversized", "binance_usdm_closed_bar"),
        ("no_candidates", "binance_usdm_closed_bar"),
    ],
)
def test_futures_uses_legacy_only_when_compact_channel_is_absent(
    case: str, expected_source: str
) -> None:
    source = _live_watch()
    if case == "historical":
        source = source.model_copy(
            update={"as_of": source.cutoff, "server_time": None, "observable_at": source.cutoff}
        )
    state = initial_state("BTCUSDT")
    state["trade_date"] = STAMP.date().isoformat()
    state["crypto_futures_watch_evidence"] = source.model_dump_json()
    state["crypto_futures_watch_data"] = evaluate_watch(source).model_dump_json()
    legacy = _positioning(STAMP, observed=STAMP)
    state["crypto_context_data"] = legacy + (" " * 1_000_000 if case == "legacy_oversized" else "")
    compact = {
        "empty": "",
        "malformed": "{",
        "null": "null",
        "historical": binance_advisor_context(
            LiveCryptoContext.model_validate_json(legacy)
        ).model_dump_json(),
        "oversized": '{"asset":"BTC","snapshots":[]}' + " " * 1_000_000,
        "no_candidates": '{"asset":"BTC","snapshots":[]}',
    }
    if case in compact:
        state["crypto_futures_advisor_context"] = compact[case]
    model = RetryModel([payload(source, "balanced")])

    result = create_futures_outlook(model)(state).outlook

    assert result is not None and result.status == "available" and model.calls == 1
    context = json.loads(model.prompt.rsplit("\n", 1)[1])["context"]
    assert context["price_reference"]["source"] == expected_source


@pytest.mark.parametrize("collision", ["row", "wrong_coverage", "wrong_source", "failed", "metric"])
def test_compact_projection_preserves_premium_duplicate_guards(
    collision: Literal["row", "wrong_coverage", "wrong_source", "failed", "metric"],
) -> None:
    source = _live_watch()
    watch = evaluate_watch(source)
    legacy = LiveCryptoContext.model_validate_json(_positioning(STAMP, observed=STAMP))
    premium, *other_rows = legacy.snapshots
    mark = next(metric for metric in premium.metrics if metric.name == "mark_price")
    if collision == "metric":
        rows = (premium.model_copy(update={"metrics": (*premium.metrics, mark)}),)
    else:
        collision_row = premium.model_copy(
            update={
                "row": {},
                "wrong_coverage": {"coverage": "ETHUSDT"},
                "wrong_source": {"source": "deribit", "venue": "Deribit"},
                "failed": {
                    "failure": SourceFailure(kind="http", detail="synthetic failure"),
                    "metrics": (),
                },
            }[collision]
        )
        rows = (premium, collision_row)
    legacy = legacy.model_copy(update={"snapshots": (*rows, *other_rows)})
    compact = binance_advisor_context(legacy).model_dump_json()

    projected = prepare_outlook_input(
        source, watch, {"crypto_futures_advisor_context": compact}
    ).context

    assert (
        projected
        == prepare_outlook_input(source, watch, {"crypto_context_data": legacy.render()}).context
    )
    assert projected.price_reference is not None
    assert projected.price_reference.source == "binance_usdm_closed_bar"
