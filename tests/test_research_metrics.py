import json
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from cli import run
from cli.research_metrics import (
    SIDECAR_NAME,
    PipelineTiming,
    summarize_research,
    write_research_metrics,
)
from cli.stats_handler import StatsCallbackHandler
from tradingagents.agents.state import AgentState


def test_observed_usage_preserves_zero_and_leaves_unreported_tokens_unknown() -> None:
    stats = StatsCallbackHandler()
    missing = LLMResult(generations=[[ChatGeneration(message=AIMessage(content="unreported"))]])
    reported = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content="reported",
                        usage_metadata={"input_tokens": 9, "output_tokens": 0, "total_tokens": 9},
                    )
                )
            ]
        ]
    )

    stats.on_llm_end(missing)
    assert stats.observed_token_usage()["input_tokens"] is None
    assert stats.observed_token_usage()["output_tokens"] is None
    stats.on_llm_end(reported)
    stats.on_llm_end(missing)

    assert stats.observed_token_usage() == {
        "input_tokens": 9,
        "output_tokens": 0,
        "input_reporting_responses": 1,
        "output_reporting_responses": 1,
    }
    assert stats.get_stats() == {"llm_calls": 0, "tool_calls": 0, "tokens_in": 9, "tokens_out": 0}


@pytest.mark.parametrize("save", [True, False])
def test_sidecar_is_not_added_to_an_existing_or_unsaved_report(tmp_path: Path, save: bool) -> None:
    destination = tmp_path / "run"
    if save:
        destination.mkdir()
    report = destination / "complete_report.md"
    if save:
        report.write_text("report", encoding="utf-8")
    graph = Mock(
        default_report_path=Mock(return_value=destination), save_reports=Mock(return_value=report)
    )
    metrics = summarize_research(
        {},
        PipelineTiming(1, datetime(2024, 1, 1, tzinfo=UTC)),
        analyst_times=None,
        token_usage=StatsCallbackHandler().observed_token_usage(),
    )

    run._offer_reports({}, graph, "BTC-USD", save=save, show=False, html=False, metrics=metrics)

    assert list(destination.glob("*")) == ([report] if save else [])
    assert destination.exists() is save


def test_sidecar_writer_refuses_to_overwrite_an_existing_file(tmp_path: Path) -> None:
    metrics = summarize_research(
        {},
        PipelineTiming(1, datetime(2024, 1, 1, tzinfo=UTC)),
        analyst_times=None,
        token_usage=StatsCallbackHandler().observed_token_usage(),
    )
    write_research_metrics(tmp_path, metrics)
    newer_metrics = {**metrics, "pipeline_elapsed_seconds": 2.0}

    with pytest.raises(FileExistsError):
        write_research_metrics(tmp_path, newer_metrics)


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        pytest.param({"spot_advisor_diagnostic": "success"}, (True, True, "success"), id="success"),
        pytest.param(
            {"spot_advisor_diagnostic": "filtered_advice"},
            (True, False, "filtered_advice"),
            id="filtered",
        ),
        pytest.param(
            {"spot_advisor_diagnostic": "no_usable_advice"},
            (False, False, "no_usable_advice"),
            id="valid-pm-without-advisor",
        ),
        pytest.param(
            {"spot_advisor_diagnostic": "structured_unavailable"},
            (False, False, "structured_unavailable"),
            id="unavailable",
        ),
        pytest.param(
            {"spot_advisor_data": '{"rationale":"Legacy advice"}'},
            (None, None, None),
            id="legacy-advice-without-diagnostic",
        ),
        pytest.param({"spot_advisor_diagnostic": ""}, (None, None, None), id="not-requested"),
        pytest.param(
            {"spot_advisor_diagnostic": "unknown legacy value"},
            (None, None, None),
            id="unknown-diagnostic",
        ),
    ],
)
def test_sidecar_separates_spot_structure_from_display(
    state: AgentState, expected: tuple[bool | None, bool | None, str | None], tmp_path: Path
) -> None:
    metrics = summarize_research(
        state,
        PipelineTiming(1, datetime(2024, 1, 1, tzinfo=UTC)),
        analyst_times=None,
        token_usage=StatsCallbackHandler().observed_token_usage(),
    )
    write_research_metrics(tmp_path, metrics)
    saved = json.loads((tmp_path / SIDECAR_NAME).read_text(encoding="utf-8"))

    assert saved["spot_advisor_structured_success"] is expected[0]
    assert saved["spot_advisor_display_success"] is expected[1]
    assert saved["spot_advisor_diagnostic"] == expected[2]
