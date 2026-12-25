import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import BaseModel, ValidationError

from tests.test_futures_outlook import payload, snapshot
from tradingagents.agents.futures_outlook import (
    OutlookGenerationDiagnostic,
    create_futures_outlook,
    generate_futures_outlook,
)
from tradingagents.agents.outlook_diagnostics import outlook_failure_detail
from tradingagents.agents.outlook_validation_diagnostics import (
    OutlookValidationIssue,
    outlook_validation_issues,
)
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook

SECRET = "prompt raw-output api-key credential exception-secret"


@pytest.mark.parametrize(
    ("stage", "exception", "reason", "calls"),
    [
        ("binding", RuntimeError(SECRET), "generation_failed", 0),
        ("binding", NotImplementedError(SECRET), "unsupported_provider", 0),
        ("binding", AttributeError(SECRET), "unsupported_provider", 0),
        ("invocation", RuntimeError(SECRET), "generation_failed", 2),
        ("empty_result", None, "generation_failed", 2),
        ("validation", None, "validation_failed", 1),
        ("semantic_validation", None, "semantic_mismatch", 1),
        ("input_validation", None, "semantic_mismatch", 0),
    ],
)
def test_failure_logs_stage_without_sensitive_text(stage, exception, reason, calls, caplog):
    source = snapshot()
    decision = evaluate_watch(source)
    before = decision.model_dump_json()
    response = payload(source)
    response["rationale"] = SECRET
    if stage == "semantic_validation":
        response["strengthening"][0]["threshold"] = "999"
    if stage == "input_validation":
        source = snapshot(1, wait=False)
    model = Mock()
    model.with_structured_output.return_value = model
    model.invoke.return_value = (
        None
        if stage == "empty_result"
        else {"secret": SECRET}
        if stage == "validation"
        else response
    )
    if stage == "binding":
        model.with_structured_output.side_effect = exception
    if stage == "invocation":
        model.invoke.side_effect = exception

    with caplog.at_level(logging.WARNING):
        result = generate_futures_outlook(source, decision, model)

    assert result.unavailable_reason == reason
    assert decision.model_dump_json() == before
    assert model.invoke.call_count == calls
    assert len(caplog.records) == (2 if calls == 2 else 1)
    for record in caplog.records:
        assert f"stage={stage}" in record.getMessage()
        if exception is not None:
            assert f"exception_class={type(exception).__name__}" in record.getMessage()
        assert "finish_reason" not in record.getMessage()
        assert record.exc_info is None
        assert record.stack_info is None
    assert SECRET not in caplog.text
    assert SECRET not in repr([record.__dict__ for record in caplog.records])


@pytest.mark.parametrize(
    ("field", "stage"),
    [
        ("crypto_futures_watch_data", "watch_validation"),
        ("crypto_futures_watch_evidence", "evidence_validation"),
    ],
)
def test_adapter_validation_logs_no_evidence_or_exception_text(field, stage, caplog):
    source = snapshot()
    state = {
        "crypto_futures_watch_data": evaluate_watch(source).model_dump_json(),
        "crypto_futures_watch_evidence": source.model_dump_json(),
    }
    state[field] = SECRET
    model = Mock()

    with caplog.at_level(logging.WARNING):
        result = create_futures_outlook(model)(state)

    if field == "crypto_futures_watch_data":
        assert result.outlook is None
    else:
        assert result.outlook.unavailable_reason == "validation_failed"
    assert result.diagnostic.outcome == "failed"
    assert result.diagnostic.failures[0].stage == stage
    model.with_structured_output.assert_not_called()
    assert len(caplog.records) == 1
    assert f"stage={stage} exception_class=ValidationError" in caplog.text
    assert SECRET not in repr(caplog.records[0].__dict__)


def test_first_failure_recovered_is_sanitized_and_clean_success_has_no_details():
    source = snapshot()
    state = {
        "crypto_futures_watch_data": evaluate_watch(source).model_dump_json(),
        "crypto_futures_watch_evidence": source.model_dump_json(),
    }
    exception = RuntimeError(SECRET)
    exception.completion = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="length", message=SECRET)],
        usage=SECRET,
    )
    recovered_model = Mock()
    recovered_model.with_structured_output.return_value = recovered_model
    recovered_model.invoke.side_effect = [exception, payload(source)]
    clean_model = Mock()
    clean_model.with_structured_output.return_value = clean_model
    clean_model.invoke.return_value = payload(source)

    recovered = create_futures_outlook(recovered_model)(state)
    clean = create_futures_outlook(clean_model)(state)

    assert recovered.outlook.status == "available"
    assert recovered.diagnostic.model_dump(mode="json") == {
        "outcome": "recovered",
        "failures": [
            {
                "stage": "invocation",
                "exception_class": "RuntimeError",
                "finish_reason": "length",
            }
        ],
    }
    assert clean.outlook.status == "available"
    assert clean.diagnostic.model_dump(mode="json") == {
        "outcome": "no_details",
        "failures": [],
    }
    assert SECRET not in recovered.diagnostic.model_dump_json()


@pytest.mark.parametrize("finish_reason", ["length", "content_filter", SECRET, None, [SECRET]])
def test_only_available_allowlisted_finish_reason_is_logged(finish_reason, caplog):
    source = snapshot()
    exception = RuntimeError(SECRET)
    exception.completion = SimpleNamespace(
        choices=[SimpleNamespace(finish_reason=finish_reason, message=SECRET)],
        usage=SECRET,
    )
    model = Mock()
    model.with_structured_output.return_value = model
    model.invoke.side_effect = exception

    with caplog.at_level(logging.WARNING):
        result = generate_futures_outlook(source, evaluate_watch(source), model)

    assert result.unavailable_reason == "generation_failed"
    assert model.invoke.call_count == 2
    assert len(caplog.records) == 2
    for record in caplog.records:
        assert "exception_class=RuntimeError" in record.getMessage()
        if isinstance(finish_reason, str) and finish_reason in {"length", "content_filter"}:
            assert f"finish_reason={finish_reason}" in record.getMessage()
        else:
            assert "finish_reason" not in record.getMessage()
    assert SECRET not in repr([record.__dict__ for record in caplog.records])


def test_unrelated_pydantic_validation_error_does_not_attribute_outlook_path(caplog):
    class ProviderResponse(BaseModel):
        rationale: int

    source = snapshot()
    state = {
        "crypto_futures_watch_data": evaluate_watch(source).model_dump_json(),
        "crypto_futures_watch_evidence": source.model_dump_json(),
    }
    model = Mock()
    model.with_structured_output.return_value = model
    model.invoke.side_effect = lambda _: ProviderResponse.model_validate({"rationale": SECRET})

    result = create_futures_outlook(model)(state)

    assert result.diagnostic.outcome == "failed"
    assert len(result.diagnostic.failures) == 2
    assert all(not failure.validation_issues for failure in result.diagnostic.failures)
    assert SECRET not in result.diagnostic.model_dump_json()
    assert SECRET not in repr([record.__dict__ for record in caplog.records])


def test_model_level_validation_error_recovers_on_existing_retry():
    source = snapshot()
    state = {
        "crypto_futures_watch_data": evaluate_watch(source).model_dump_json(),
        "crypto_futures_watch_evidence": source.model_dump_json(),
    }
    invalid = payload(source)
    invalid["status"] = "unavailable"
    with pytest.raises(ValidationError) as failure:
        FuturesReferenceOutlook.model_validate(invalid)
    model = Mock()
    model.with_structured_output.return_value = model
    model.invoke.side_effect = [failure.value, payload(source)]

    result = create_futures_outlook(model)(state)

    assert result.outlook.status == "available"
    assert result.diagnostic.outcome == "recovered"
    assert [
        (issue.path, issue.code) for issue in result.diagnostic.failures[0].validation_issues
    ] == [("$", "value_error")]


class DerivedContractError(ContextContractError):
    pass


@pytest.mark.parametrize(
    ("title", "loc", "cause", "expected"),
    [
        ("FuturesReferenceOutlook", (), ValueError(f"outlook symbol {SECRET}"), "$"),
        (
            "FuturesReferenceOutlook",
            (),
            ContextContractError(field=f"outlook symbol {SECRET}"),
            "$",
        ),
        ("FuturesReferenceOutlook", (), DerivedContractError(field="outlook symbol"), "$"),
        (
            "FuturesReferenceOutlook",
            ("symbol",),
            ContextContractError(field="outlook symbol"),
            "symbol",
        ),
        ("ProviderResponse", (), ContextContractError(field="outlook symbol"), None),
    ],
)
def test_unattributable_validation_error_does_not_persist_reason(
    title: str, loc: tuple[str, ...], cause: ValueError, expected: str | None
) -> None:
    error = ValidationError.from_exception_data(
        title, [{"type": "value_error", "loc": loc, "ctx": {"error": cause}, "input": SECRET}]
    )
    detail = outlook_failure_detail("parse_error", error)

    assert detail.model_dump(mode="json").get("validation_issues") == (
        [{"path": expected, "code": "value_error"}] if expected is not None else None
    )
    assert SECRET not in detail.model_dump_json()


@pytest.mark.parametrize("key", ["path", "code", "reason"])
def test_diagnostic_rejects_untrusted_validation_metadata(key: str):
    issue = {"path": "rationale", "code": "missing"}
    issue[key] = SECRET
    with pytest.raises(ValidationError) as exc:
        OutlookGenerationDiagnostic.model_validate(
            {
                "outcome": "failed",
                "failures": [
                    {
                        "stage": "invocation",
                        "exception_class": "ValidationError",
                        "validation_issues": [issue],
                    }
                ],
            }
        )
    assert SECRET not in str(exc.value)


def test_legacy_diagnostic_round_trips_without_new_fields():
    legacy = {
        "outcome": "failed",
        "failures": [
            {"stage": "invocation", "exception_class": "ValidationError", "finish_reason": None},
            {
                "stage": "parse_error",
                "exception_class": "ValidationError",
                "finish_reason": "tool_calls",
                "validation_issues": [
                    {"path": "$", "code": "value_error"},
                    {"path": "$", "code": "value_error", "reason": "available_content"},
                ],
            },
        ],
    }
    diagnostic = OutlookGenerationDiagnostic.model_validate(legacy)
    assert diagnostic.model_dump(mode="json") == legacy


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"leaning": "unavailable"}, ("leaning_unavailable", "primary_leaning_mismatch")),
        ({"as_of": None}, ("as_of_missing",)),
        ({"primary_scenario": None}, ("primary_scenario_missing",)),
        ({"counter_scenario": None}, ("counter_scenario_missing",)),
        ({"leaning": "balanced"}, ("primary_leaning_mismatch",)),
        ({"strengthening": []}, ("strengthening_empty",)),
        ({"weakening_invalidation": []}, ("weakening_invalidation_empty",)),
        ({"review_point": "unavailable"}, ("review_point_unavailable",)),
        ({"provenance": {"generation": "unavailable"}}, ("generation_not_structured_llm",)),
        ({"unavailable_reason": "generation_failed"}, ("unavailable_reason_present",)),
        (
            {
                "as_of": None,
                "primary_scenario": None,
                "counter_scenario": None,
                "strengthening": [],
                "watch_action": "consider_long",
            },
            (
                "as_of_missing",
                "primary_scenario_missing",
                "counter_scenario_missing",
                "strengthening_empty",
            ),
        ),
    ],
)
def test_available_prerequisites(changes, expected):
    invalid = {**payload(snapshot()), **changes, "rationale": SECRET}
    with pytest.raises(ValidationError) as failure:
        FuturesReferenceOutlook.model_validate(invalid)
    (issue,) = outlook_validation_issues(failure.value)
    assert issue.model_dump(mode="json") == {
        "path": "$",
        "code": "value_error",
        "reason": "available_content",
        "violations": list(expected),
    }
    assert OutlookValidationIssue.model_validate_json(issue.model_dump_json()) == issue

    with pytest.raises(ValidationError) as mismatch:
        FuturesReferenceOutlook.model_validate({**invalid, "symbol": "ETHUSDT"})
    assert [i.reason for i in outlook_validation_issues(mismatch.value)] == ["symbol_mismatch"]


@pytest.mark.parametrize("details", [(SECRET,), ("as_of_missing",) * 2, ("as_of_missing",) * 11])
def test_untrusted_available_details(details):
    with pytest.raises(ValidationError) as rejected:
        OutlookValidationIssue(
            code="value_error", path="$", reason="available_content", violations=details
        )
    assert SECRET not in str(rejected.value)
    with pytest.raises(ValidationError) as failure:
        FuturesReferenceOutlook.model_validate({**payload(snapshot()), "as_of": None})
    cause = failure.value.errors()[0]["ctx"]["error"]
    cause.violations = details
    assert outlook_validation_issues(failure.value)[0].model_dump() == {
        "code": "value_error",
        "path": "$",
        "reason": "available_content",
    }


def test_context_cannot_supply_available_details():
    cause = ContextContractError(field="available outlook content")
    error = ValidationError.from_exception_data(
        "FuturesReferenceOutlook",
        [
            {
                "type": "value_error",
                "loc": (),
                "input": SECRET,
                "ctx": {"error": cause, "violations": ("as_of_missing",), "secret": SECRET},
            }
        ],
    )
    assert outlook_validation_issues(error)[0].model_dump() == {
        "code": "value_error",
        "path": "$",
        "reason": "available_content",
    }
    with pytest.raises(ValidationError):
        OutlookValidationIssue(
            code="value_error", path="$", reason="symbol_mismatch", violations=("as_of_missing",)
        )
