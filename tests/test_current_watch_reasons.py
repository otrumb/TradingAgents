from pathlib import Path

import pytest

from tests.test_crypto_forecast import forecast
from tests.test_forecast_integration import state
from tests.test_report_measurement_integration import store
from tradingagents.forecast_journal import run_facts
from tradingagents.memory import TradingMemoryLog
from tradingagents.report_measurements import ReportContext, measurement_parts, report_context


@pytest.mark.parametrize("current_forecast", [False, True])
def test_current_watch_reasons_never_come_from_matching_historical_wait(
    tmp_path: Path, current_forecast: bool
) -> None:
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    historical = forecast("wait")
    historical = historical.model_copy(
        update={
            "decision": historical.decision.model_copy(update={"reasons": ("timeframe_conflict",)})
        }
    )
    store(journal, historical)
    current = state()
    if not current_forecast:
        current.pop("crypto_futures_watch_data")
    _, live = run_facts(current)

    context = report_context(journal, current)
    assert context is not None
    context = context.model_copy(update={"entries": context.entries[:1]})
    if not current_forecast:
        # Legacy contexts can carry an action without a current forecast.
        context = context.model_copy(
            update={"snapshot": context.snapshot.model_copy(update={"watch_action": "wait"})}
        )
    expected = live.decision.reasons if live is not None else ()
    text = measurement_parts(context)[0][2][0][2]
    watch_line = next(
        line for line in text.splitlines() if line.startswith("- Current Futures Watch:")
    )
    assert (
        watch_line
        == f"- Current Futures Watch: wait; reasons={','.join(expected) or 'unavailable'}"
    )
    assert context.current_watch_reasons == expected
    legacy = context.model_dump()
    legacy.pop("current_watch_reasons")
    assert ReportContext.model_validate(legacy).current_watch_reasons == ()


def test_absent_current_forecast_compacts_matching_historical_wait(tmp_path: Path) -> None:
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    historical = forecast("wait")
    store(journal, historical)
    current = state()
    current.pop("crypto_futures_watch_data")

    context = report_context(journal, current)
    assert context is not None
    context = context.model_copy(
        update={
            "snapshot": context.snapshot.model_copy(
                update={
                    "watch_action": historical.decision.action,
                    "watch_reasons": historical.decision.reasons,
                }
            )
        }
    )

    text = measurement_parts(context)[0][2][0][2]

    assert "signal=wait; status=wait" not in text
    assert "Historical WAIT entry details: 1 compacted" in text
