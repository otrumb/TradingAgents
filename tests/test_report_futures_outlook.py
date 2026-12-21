import json
import re
from html import unescape
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from tests.test_futures_outlook import payload, snapshot
from tradingagents.agents.futures_outlook import (
    OutlookFailureDetail,
    OutlookGenerationDiagnostic,
    create_futures_outlook,
)
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.futures_outlook_models import (
    FuturesReferenceOutlook,
    unavailable_outlook,
)
from tradingagents.graph.futures_outlook import create_futures_outlook_node
from tradingagents.reporting import write_report_tree


def state_for_outlook() -> dict[str, str]:
    source = snapshot()
    return {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "crypto_futures_watch_evidence": source.model_dump_json(),
        "crypto_futures_watch_data": evaluate_watch(source).model_dump_json(),
        "crypto_futures_outlook_data": json.dumps(payload(source)),
    }


def test_wait_projection_parity_and_exact_sidecar(tmp_path: Path) -> None:
    state = state_for_outlook()
    write_report_tree(state, "BTC-USD", tmp_path)
    markdown = (tmp_path / "8_futures_outlook/outlook.md").read_text(encoding="utf-8")
    html = (tmp_path / "complete_report.html").read_text(encoding="utf-8")
    visible = unescape(re.sub(r"<[^>]+>", "", html))
    for line in markdown.splitlines():
        assert unescape(line.lstrip(" -")) in visible
    assert "reference-only" in markdown and "non-executable" in markdown
    assert "short&#95;leaning" in markdown
    assert "threshold" in markdown and "Evidence condition: 1d" in markdown
    assert not re.search(r"\b(entry|stop|target|order|buy|sell)\b", markdown, re.I)
    complete = (tmp_path / "complete_report.md").read_text(encoding="utf-8")
    assert "Futures Reference Outlook" in complete and "Futures Watch: wait" in complete
    sidecar = (tmp_path / "evidence/crypto_futures_outlook.json").read_text(encoding="utf-8")
    expected = FuturesReferenceOutlook.model_validate_json(state["crypto_futures_outlook_data"])
    assert FuturesReferenceOutlook.model_validate_json(sidecar) == expected
    assert sidecar == json.dumps(expected.model_dump(mode="json"), sort_keys=True, indent=2)


def test_unavailable_outlook_still_has_reference_section(tmp_path: Path) -> None:
    state = state_for_outlook()
    outlook = unavailable_outlook(evaluate_watch(snapshot()), "generation_failed")
    state["crypto_futures_outlook_data"] = outlook.model_dump_json()
    write_report_tree(state, "BTC-USD", tmp_path)
    for filename in ("complete_report.md", "complete_report.html"):
        text = unescape((tmp_path / filename).read_text(encoding="utf-8"))
        assert "Status: unavailable" in text
        assert "generation_failed" in text
        assert "Primary scenario: unavailable" in text


@pytest.mark.parametrize("raw", ["{", '{"invalid": true}'])
def test_malformed_outlook_fails_before_any_output(tmp_path: Path, raw: str) -> None:
    state = state_for_outlook()
    state["crypto_futures_outlook_data"] = raw
    destination = tmp_path / "report"
    with pytest.raises(ValidationError):
        write_report_tree(state, "BTC-USD", destination)
    assert not destination.exists()


def test_empty_legacy_outlook_field_is_absent(tmp_path: Path) -> None:
    state = state_for_outlook()
    state["crypto_futures_outlook_data"] = ""

    write_report_tree(state, "BTC-USD", tmp_path)

    assert not (tmp_path / "8_futures_outlook/outlook.md").exists()
    assert not (tmp_path / "evidence/crypto_futures_outlook.json").exists()


def test_fabricated_citation_fails_before_output(tmp_path: Path) -> None:
    state = state_for_outlook()
    data = json.loads(state["crypto_futures_outlook_data"])
    data["strengthening"][0]["threshold"] = "123.456789"
    state["crypto_futures_outlook_data"] = json.dumps(data)
    with pytest.raises(ContextContractError, match="outlook condition citation"):
        write_report_tree(state, "BTC-USD", tmp_path / "report")
    assert not (tmp_path / "report").exists()


def test_absent_outlook_removes_stale_section_and_sidecar(tmp_path: Path) -> None:
    state = state_for_outlook()
    write_report_tree(state, "BTC-USD", tmp_path)
    del state["crypto_futures_outlook_data"]
    write_report_tree(state, "BTC-USD", tmp_path)
    assert not (tmp_path / "8_futures_outlook/outlook.md").exists()
    assert not (tmp_path / "evidence/crypto_futures_outlook.json").exists()
    for filename in ("complete_report.md", "complete_report.html"):
        assert "Futures Reference Outlook" not in (tmp_path / filename).read_text(encoding="utf-8")


def test_generation_diagnostic_sidecar_is_sanitized_and_purged_on_reuse(tmp_path: Path) -> None:
    state = state_for_outlook()
    diagnostic = OutlookGenerationDiagnostic(
        outcome="failed",
        failures=(
            OutlookFailureDetail(
                stage="invocation",
                exception_class="RuntimeError",
                finish_reason="content_filter",
            ),
        ),
    )
    state["crypto_futures_outlook_diagnostic"] = diagnostic.model_dump_json()

    write_report_tree(state, "BTC-USD", tmp_path)

    path = tmp_path / "evidence/crypto_futures_outlook_diagnostic.json"
    assert OutlookGenerationDiagnostic.model_validate_json(path.read_text()) == diagnostic
    del state["crypto_futures_outlook_diagnostic"]
    write_report_tree(state, "BTC-USD", tmp_path)
    assert not path.exists()


def test_stubbed_generation_persists_recovery_then_replaces_it_with_no_details(
    tmp_path: Path,
) -> None:
    state = state_for_outlook()
    state.pop("crypto_futures_outlook_data")
    secret = "raw prompt api-key exception payload"
    exception = RuntimeError(secret)
    exception.completion = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="length", message=secret)]
    )
    recovered_model = Mock()
    recovered_model.with_structured_output.return_value = recovered_model
    recovered_model.invoke.side_effect = [exception, payload(snapshot())]
    clean_model = Mock()
    clean_model.with_structured_output.return_value = clean_model
    clean_model.invoke.return_value = payload(snapshot())

    recovered = create_futures_outlook_node(create_futures_outlook(recovered_model))(state)
    write_report_tree({**state, **recovered}, "BTC-USD", tmp_path)
    recovered_sidecar = tmp_path / "evidence/crypto_futures_outlook_diagnostic.json"
    assert (
        OutlookGenerationDiagnostic.model_validate_json(recovered_sidecar.read_text()).outcome
        == "recovered"
    )
    assert secret not in "".join(
        path.read_text(encoding="utf-8") for path in tmp_path.rglob("*") if path.is_file()
    )

    clean = create_futures_outlook_node(create_futures_outlook(clean_model))(state)
    write_report_tree({**state, **clean}, "BTC-USD", tmp_path)
    diagnostic = OutlookGenerationDiagnostic.model_validate_json(recovered_sidecar.read_text())
    assert (diagnostic.outcome, diagnostic.failures) == ("no_details", ())


@pytest.mark.parametrize("stage", ["invocation", "validation"])
def test_schema_validation_diagnostic_persists_only_safe_metadata(
    tmp_path: Path, stage: str, caplog
):
    state = state_for_outlook()
    state.pop("crypto_futures_outlook_data")
    secret = "sk-test-private-payload"
    response = payload(snapshot())
    del response["primary_scenario"]
    response["strengthening"][0]["observed"] = secret
    response["strengthening"][0][secret] = secret
    response["provenance"]["asset"] = secret
    model = Mock()
    model.with_structured_output.return_value = model
    if stage == "invocation":
        model.invoke.side_effect = lambda _: FuturesReferenceOutlook.model_validate(response)
    else:
        model.invoke.return_value = response

    update = create_futures_outlook_node(create_futures_outlook(model))(state)
    write_report_tree({**state, **update}, "BTC-USD", tmp_path)

    sidecar = tmp_path / "evidence/crypto_futures_outlook_diagnostic.json"
    diagnostic = json.loads(sidecar.read_text(encoding="utf-8"))
    expected_issues = [
        {"path": "primary_scenario", "code": "missing"},
        {"path": "strengthening[].observed", "code": "decimal_parsing"},
        {"path": None, "code": "extra_forbidden"},
    ]
    count = 2 if stage == "invocation" else 1
    assert diagnostic == {
        "outcome": "failed",
        "failures": [
            {
                "stage": stage,
                "exception_class": "ValidationError",
                "finish_reason": None,
                "validation_issues": expected_issues,
            }
        ]
        * count,
    }
    assert model.invoke.call_count == count
    assert FuturesReferenceOutlook.model_validate_json(
        update["crypto_futures_outlook_data"]
    ).unavailable_reason == ("generation_failed" if stage == "invocation" else "validation_failed")
    assert "strengthening[].observed:decimal_parsing" in caplog.text
    assert secret not in repr([record.__dict__ for record in caplog.records])
    assert secret not in repr(update)
    assert secret not in "".join(
        path.read_text(encoding="utf-8") for path in tmp_path.rglob("*") if path.is_file()
    )


def test_appendix_prose_excluded_and_unsafe_outlook_prose_withheld(tmp_path: Path) -> None:
    state = state_for_outlook()
    prose = "Buy BTC now; entry 90000, stop 80000, target 100000."
    state["market_report"] = prose
    data = json.loads(state["crypto_futures_outlook_data"])
    data["rationale"] = prose
    data["primary_scenario"]["rationale"] = "Evidence " * 10000
    state["crypto_futures_outlook_data"] = json.dumps(data)
    write_report_tree(state, "BTC-USD", tmp_path)
    for filename in ("complete_report.md", "complete_report.html"):
        text = (tmp_path / filename).read_text(encoding="utf-8")
        assert prose not in text
        assert "Narrative rationale: retained in exact sidecar" in text
        assert "Evidence " * 50 not in text
    assert (
        json.loads((tmp_path / "evidence/crypto_futures_outlook.json").read_text())["rationale"]
        == prose
    )


def test_multilingual_outlook_narrative_stays_sidecar_only(tmp_path: Path) -> None:
    state = state_for_outlook()
    prose = "Thiên về giảm; chờ nến mới xác nhận."
    data = json.loads(state["crypto_futures_outlook_data"])
    data["rationale"] = prose
    data["primary_scenario"]["rationale"] = prose
    data["counter_scenario"]["rationale"] = prose
    state["crypto_futures_outlook_data"] = json.dumps(data)

    write_report_tree(state, "BTC-USD", tmp_path)

    for filename in ("complete_report.md", "complete_report.html"):
        assert prose not in (tmp_path / filename).read_text(encoding="utf-8")
    sidecar = json.loads((tmp_path / "evidence/crypto_futures_outlook.json").read_text())
    assert sidecar["rationale"] == prose


def test_stock_ignores_outlook_and_preserves_report(tmp_path: Path) -> None:
    stock = {
        "asset_type": "stock",
        "market_report": "Stock evidence",
        "company_of_interest": "AAPL",
    }
    write_report_tree(stock, "AAPL", tmp_path / "control")
    write_report_tree({**stock, "crypto_futures_outlook_data": "{"}, "AAPL", tmp_path / "actual")
    for filename in ("complete_report.md", "complete_report.html"):
        actual, control = (
            re.sub(
                r"Generated: [^\n<]+",
                "Generated:",
                (tmp_path / folder / filename).read_text(encoding="utf-8"),
            )
            for folder in ("actual", "control")
        )
        assert actual == control
    assert not (tmp_path / "actual/evidence/crypto_futures_outlook.json").exists()
