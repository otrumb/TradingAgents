import copy
import re
from decimal import Decimal
from pathlib import Path

import pytest

from tests.crypto_watch_fixtures import watch_wire as watch_wire
from tradingagents.crypto_report import without_json_dumps
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchRequest, WatchSnapshot
from tradingagents.dataflows.crypto_watch_report import render_watch_details
from tradingagents.reporting import write_report_tree
from tradingagents.spot_plan import render_spot_plan


@pytest.mark.parametrize("dump", ['{"rows": [1, 2]}', '[{"price": "1.234567890123"}]'])
@pytest.mark.parametrize("fence", ["", "```json\n", "~~~json\n"])
def test_json_containers_removed_without_changing_prose_or_links(dump: str, fence: str) -> None:
    suffix = fence[:3] if fence else ""
    prose = "BUY is quoted by analyst. [source](https://example.com) {unparsed}"
    result = without_json_dumps(f"{prose}\n{fence}{dump}\n{suffix}")
    assert result == prose


def test_crypto_saved_reports_remove_dumps_without_mutating_state(tmp_path: Path) -> None:
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "crypto_report": 'Observed\n```json\n{"sources": [{"rows": [1, 2]}]}\n```',
        "investment_debate_state": {"bull_history": 'Bias\n[{"raw": true}]'},
    }
    original = copy.deepcopy(state)
    write_report_tree(state, "BTC-USD", tmp_path)
    for path in [*tmp_path.rglob("*.md"), tmp_path / "complete_report.html"]:
        text = path.read_text(encoding="utf-8")
        assert "```" not in text
        assert '"sources"' not in text and '"raw"' not in text
        assert "[{" not in text
    assert state == original


@pytest.mark.parametrize("action", ["Buy", "Sell", "Hold"])
def test_trader_bias_projection_is_idempotent_and_stock_is_unchanged(action: str) -> None:
    text = f"**Action**: {action}\nFINAL TRANSACTION PROPOSAL: **{action.upper()}**"
    state = {"asset_type": "crypto", "company_of_interest": "BTC-USD"}
    result = render_spot_plan(state, text, "Trader")
    fields = dict(re.findall(r"\*\*([^*]+)\*\*: ([^\n]+)", result))
    assert fields["Directional Bias"] == action
    assert "Action" not in fields
    assert "FINAL TRANSACTION PROPOSAL" not in result
    assert render_spot_plan(state, result, "Trader") == result
    assert render_spot_plan({"asset_type": "stock"}, text, "Trader") == text


def test_futures_display_rounding_preserves_exact_sidecar(watch_wire, tmp_path: Path) -> None:
    from tradingagents.dataflows.crypto_watch import collect_watch

    watch_wire["rows"]["1h"][-1][4] = "246.1234567890123456789012345"
    snapshot = collect_watch(WatchRequest(asset="BTC", timeout_seconds=7))
    decision = evaluate_watch(snapshot)
    precise = Decimal("123.4567890123456789012345678")
    condition = decision.conditions[0].model_copy(update={"observed": precise})
    decision = decision.model_copy(update={"conditions": (condition, *decision.conditions[1:])})
    report = render_watch_details(decision)
    number = re.search(rf"{re.escape(condition.name)}: ([^ ]+)", report)
    assert number is not None
    assert Decimal(number.group(1)) == Decimal("123.457")
    assert decision.conditions[0].observed == precise
    # Writer validates decisions against evidence; use the unmodified decision there.
    original = evaluate_watch(snapshot)
    assert original.latest_closes[-1] == Decimal("246.1234567890123456789012345")
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "market_report": "Repeated claim.\n\nRepeated claim.\n\nFINAL TRANSACTION PROPOSAL: BUY",
        "crypto_futures_watch_evidence": snapshot.model_dump_json(),
        "crypto_futures_watch_data": original.model_dump_json(),
    }
    write_report_tree(state, "BTC-USD", tmp_path)
    assert (
        WatchSnapshot.model_validate_json(
            (tmp_path / "evidence/crypto_futures_watch.json").read_text()
        )
        == snapshot
    )
    assert (
        WatchDecision.model_validate_json(
            (tmp_path / "evidence/crypto_futures_watch_decision.json").read_text()
        )
        == original
    )
    write_report_tree(
        {"asset_type": "crypto", "company_of_interest": "BTC-USD"}, "BTC-USD", tmp_path
    )
    assert not (tmp_path / "evidence/crypto_futures_watch.json").exists()
    assert not (tmp_path / "evidence/crypto_futures_watch_decision.json").exists()
