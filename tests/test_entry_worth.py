from datetime import timedelta
from decimal import Decimal, localcontext
from pathlib import Path
from typing import Literal

import pytest
from pydantic import ValidationError

from tests.test_crypto_forecast import STAMP, forecast, series
from tests.test_forecast_integration import state
from tradingagents.dataflows.crypto_entry_worth import EntryWorthAssessment, classify_entry_worth
from tradingagents.dataflows.crypto_forecast_models import EntryAssessment, FuturesForecast
from tradingagents.dataflows.crypto_forecast_scoring import assess_entry, score_forecast
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.forecast_journal import settle_forecasts
from tradingagents.memory import TradingMemoryLog, journal_records as codec
from tradingagents.memory.journal_extensions import ExtensionError


def targeted(direction: Literal["long", "short"], target: str | None) -> FuturesForecast:
    data = forecast(direction).model_dump(mode="json")
    data["decision"]["latest_closes"] = [None, None, "50" if direction == "long" else "150"]
    plan = data["decision"]["hypothetical"]
    if target is not None:
        plan["target_candidate"] = {
            "symbol": "BTCUSDT",
            "price": target,
            "open_time": (STAMP - timedelta(hours=4)).isoformat(),
            "close_time": (STAMP - timedelta(milliseconds=1)).isoformat(),
            "basis": "high" if direction == "long" else "low",
        }
    return FuturesForecast.model_validate(data)


@pytest.mark.parametrize(
    "direction,target,worth,reward",
    [
        ("long", "120", "worthwhile", "20"),
        (
            "long",
            "119.999999999999999999999999999999",
            "not_worthwhile",
            "19.999999999999999999999999999999",
        ),
        ("short", "80", "worthwhile", "20"),
        (
            "short",
            "80.000000000000000000000000000001",
            "not_worthwhile",
            "19.999999999999999999999999999999",
        ),
    ],
)
@pytest.mark.parametrize("precision", [2, 28, 60])
def test_exact_2r_geometry_ignores_ambient_precision(
    direction: Literal["long", "short"], target: str, worth: str, reward: str, precision: int
) -> None:
    item = targeted(direction, target)
    entry = EntryAssessment(status="ready", expected_open=STAMP, entry_price=Decimal(100))
    with localcontext() as context:
        context.prec = precision
        result = classify_entry_worth(item, entry)
        restored = EntryWorthAssessment.model_validate_json(result.model_dump_json())
    assert result.risk == Decimal(10)
    assert result.reward == Decimal(reward)
    assert result.entry_worth == worth
    assert result.reward_risk_status == "available"
    assert restored == result


@pytest.mark.parametrize("direction,target", [("long", "100"), ("short", "101"), ("long", None)])
def test_unavailable_target_is_frozen(
    direction: Literal["long", "short"], target: str | None
) -> None:
    item = targeted(direction, target)
    result = classify_entry_worth(item, assess_entry(item, series(1), STAMP + timedelta(hours=1)))
    assert result.entry_worth == "unavailable"
    assert result.reward_risk_status == (
        "unavailable_no_decision_time_perpetual_target"
        if target is None
        else "unavailable_target_not_favorable_at_entry"
    )


@pytest.mark.parametrize(
    "status", ["wait", "missing_entry", "invalid_geometry", "wrong_hour", "bad_stop"]
)
def test_worth_requires_exact_ready_valid_entry(status: str) -> None:
    entries = {
        "wait": EntryAssessment(status="wait"),
        "missing_entry": EntryAssessment(status="missing_entry", expected_open=STAMP),
        "invalid_geometry": EntryAssessment(
            status="invalid_geometry", expected_open=STAMP, entry_price=100
        ),
        "wrong_hour": EntryAssessment(
            status="ready", expected_open=STAMP + timedelta(hours=1), entry_price=100
        ),
        "bad_stop": EntryAssessment(status="ready", expected_open=STAMP, entry_price=90),
    }
    with pytest.raises(ContextContractError):
        classify_entry_worth(forecast(), entries[status])


def test_model_rejects_forged_classification() -> None:
    item = targeted("long", "120")
    result = classify_entry_worth(item, assess_entry(item, series(1), STAMP + timedelta(hours=1)))
    data = result.model_dump(mode="json")
    data["entry_worth"] = "not_worthwhile"
    with pytest.raises(ValidationError, match="geometry/policy"):
        EntryWorthAssessment.model_validate(data)


def test_journal_requires_separate_entry_worth_outcome_writes_and_atomic_conflicts(
    tmp_path: Path,
) -> None:
    path = tmp_path / "journal.md"
    journal = TradingMemoryLog({"memory_log_path": str(path)})
    item = targeted("long", "120")
    score = score_forecast(item, series(), STAMP + timedelta(days=7))
    assessment = score.entry.model_dump(mode="json")
    worth = classify_entry_worth(item, score.entry).model_dump(mode="json")
    journal.store_decision(
        "BTCUSDT",
        "2026-01-01",
        "Rating: Buy",
        extensions={"futures_forecast": item.model_dump(mode="json")},
    )
    before = path.read_bytes()
    with pytest.raises(ExtensionError, match="persisted first"):
        journal.update_derived_extensions(
            "BTCUSDT",
            "2026-01-01",
            {"futures_entry_assessment": assessment, "futures_entry_worth": worth},
        )
    assert path.read_bytes() == before
    journal.update_derived_extensions(
        "BTCUSDT", "2026-01-01", {"futures_entry_assessment": assessment}
    )
    before = path.read_bytes()
    with pytest.raises(ExtensionError, match="worth must be persisted first"):
        journal.update_derived_extensions(
            "BTCUSDT",
            "2026-01-01",
            {"futures_entry_worth": worth, "futures_outcome": score.model_dump(mode="json")},
        )
    assert path.read_bytes() == before
    journal.update_derived_extensions("BTCUSDT", "2026-01-01", {"futures_entry_worth": worth})
    journal.update_derived_extensions(
        "BTCUSDT", "2026-01-01", {"futures_outcome": score.model_dump(mode="json")}
    )
    before = path.read_bytes()
    assert not journal.update_derived_extensions(
        "BTCUSDT", "2026-01-01", {"futures_entry_worth": worth}
    )
    assert path.read_bytes() == before
    other = targeted("long", "119")
    conflict = classify_entry_worth(other, score.entry).model_dump(mode="json")
    with pytest.raises(ExtensionError):
        journal.update_derived_extensions(
            "BTCUSDT", "2026-01-01", {"futures_entry_worth": conflict, "vendor": 1}
        )
    assert path.read_bytes() == before
    assert journal.load_entries()[0]["futures_entry_worth"] == worth


def test_worth_write_failure_prevents_scoring_and_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    journal.store_decision(
        "BTCUSDT",
        "2026-01-01",
        "Rating: Buy",
        extensions={"futures_forecast": forecast().model_dump(mode="json")},
    )
    update = journal.update_derived_extensions

    def fail_worth(ticker: str, date: str, extensions: codec.JSONObject) -> bool:
        if "futures_entry_worth" in extensions:
            assert journal.load_entries()[0]["futures_entry_assessment"]["status"] == "ready"
            raise OSError("forced worth write failure")
        return update(ticker, date, extensions)

    def forbidden_score(*args: FuturesForecast) -> None:
        pytest.fail("scoring ran before worth persistence")

    with monkeypatch.context() as patch:
        patch.setattr(journal, "update_derived_extensions", fail_worth)
        patch.setattr("tradingagents.forecast_journal.score_forecast", forbidden_score)
        with pytest.raises(OSError, match="forced worth write failure"):
            settle_forecasts(journal, state())
    assert "futures_outcome" not in journal.load_entries()[0]
    settle_forecasts(journal, state())
    assert "futures_entry_worth" in journal.load_entries()[0]
    assert "futures_outcome" in journal.load_entries()[0]


def test_legacy_v2_outcome_never_gets_retroactive_worth(tmp_path: Path) -> None:
    path = tmp_path / "journal.md"
    item = forecast()
    score = score_forecast(item, series(), STAMP + timedelta(days=7))
    document = codec.pending_document("2026-01-01", "BTCUSDT", "Buy", "old")
    document.update(
        {
            "futures_forecast": item.model_dump(mode="json"),
            "futures_outcome": score.model_dump(mode="json"),
        }
    )
    before = codec.encode(document)
    path.write_bytes(before)
    journal = TradingMemoryLog({"memory_log_path": str(path)})
    settle_forecasts(journal, state())
    assert path.read_bytes() == before
    worth = classify_entry_worth(item, score.entry).model_dump(mode="json")
    with pytest.raises(ExtensionError, match="outcome already exists"):
        journal.update_derived_extensions(
            "BTCUSDT",
            "2026-01-01",
            {
                "futures_entry_assessment": score.entry.model_dump(mode="json"),
                "futures_entry_worth": worth,
            },
        )
    assert path.read_bytes() == before


@pytest.mark.parametrize("kind", ["wait", "invalid", "missing"])
def test_unready_entries_never_persist_worth(tmp_path: Path, kind: str) -> None:
    item = forecast("wait") if kind == "wait" else forecast()
    data = item.model_dump(mode="json")
    if kind == "invalid":
        data["decision"]["hypothetical"]["invalidation"] = "100"
    if kind == "missing":
        item = forecast(stamp=STAMP - timedelta(hours=1))
    else:
        item = FuturesForecast.model_validate(data)
    journal = TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})
    journal.store_decision(
        "BTCUSDT",
        "2026-01-01" if kind != "missing" else "2025-12-31",
        "Rating: Buy",
        extensions={"futures_forecast": item.model_dump(mode="json")},
    )
    settle_forecasts(journal, state())
    entry = journal.load_entries()[0]
    assert "futures_entry_worth" not in entry
    if kind == "missing":
        assert "futures_entry_assessment" not in entry
        assert "futures_outcome" not in entry
    else:
        assert entry["futures_outcome"]["entry"]["status"] == (
            "wait" if kind == "wait" else "invalid_geometry"
        )
