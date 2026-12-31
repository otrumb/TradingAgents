"""Extension validation and lossless storage contracts."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from tests.test_crypto_forecast import STAMP, forecast, series
from tradingagents.dataflows.crypto_forecast_scoring import score_forecast
from tradingagents.memory import TradingMemoryLog, journal_records as codec
from tradingagents.memory.journal_extensions import ExtensionError


@pytest.fixture
def journal(tmp_path: Path) -> TradingMemoryLog:
    return TradingMemoryLog({"memory_log_path": str(tmp_path / "journal.md")})


def test_unknown_extensions_survive_spot_settlement(
    tmp_path: Path, journal: TradingMemoryLog
) -> None:
    journal.store_decision(
        "BTC",
        "2026-01-01",
        "Rating: Buy",
        extensions={"vendor": {"facts": [True, None, "exact", 5e-324]}},
    )
    journal.update_with_outcome("BTC", "2026-01-01", 0.1, 0.05, 5, "settled")

    document = json.loads((tmp_path / "journal.md").read_bytes()[1:])
    assert document["vendor"] == {"facts": [True, None, "exact", 5e-324]}
    assert document["outcome"]["raw_return"] == 0.1
    assert not journal.load_entries()[0]["pending"]


@pytest.mark.parametrize(
    "key", ["report_snapshot", "futures_forecast", "futures_entry_assessment", "futures_outcome"]
)
def test_known_extensions_reject_invalid_typed_facts(
    tmp_path: Path, journal: TradingMemoryLog, key: str
) -> None:
    with pytest.raises(ExtensionError, match="invalid typed facts"):
        journal.store_decision("BTC", "2026-01-01", "Rating: Buy", extensions={key: {}})
    assert not (tmp_path / "journal.md").exists()

    document = codec.pending_document("2026-01-01", "BTC", "Buy", "decision")
    document[key] = {}
    raw = codec.encode(document)
    record = codec.decode(raw)[0]
    assert record.entry is None and record.document is None
    assert record.raw == raw


def test_derived_retry_is_idempotent_and_preserves_other_spans(
    tmp_path: Path, journal: TradingMemoryLog
) -> None:
    path = tmp_path / "journal.md"
    opaque = b"\x1e{broken}\r\n"
    path.write_bytes(opaque)
    journal.store_decision("BTC", "2026-01-01", "Rating: Buy", extensions={"vendor": [1]})
    assert journal.update_derived_extensions("BTC", "2026-01-01", {"derived": {"score": 2}})
    before = path.read_bytes()

    assert not journal.update_derived_extensions("BTC", "2026-01-01", {"derived": {"score": 2}})
    assert path.read_bytes() == before
    assert before.startswith(opaque)
    document = codec.decode(before)[1].document
    assert document["vendor"] == [1]
    assert document["derived"] == {"score": 2}


@pytest.mark.parametrize(
    "extensions",
    [
        {"derived": 2, "new": True},
        {"derived": True},
        {"futures_forecast": {}},
        {"report_snapshot": {}},
        {"relative_signal": {}},
        {"outcome": None},
        {"rating": "Sell"},
        {"nonfinite": float("nan")},
    ],
)
def test_invalid_derived_update_changes_no_bytes(
    tmp_path: Path, journal: TradingMemoryLog, extensions: codec.JSONObject
) -> None:
    journal.store_decision("BTC", "2026-01-01", "Rating: Buy", extensions={"derived": 1})
    path = tmp_path / "journal.md"
    before = path.read_bytes()

    with pytest.raises(ValueError):
        journal.update_derived_extensions("BTC", "2026-01-01", extensions)

    assert path.read_bytes() == before
    assert not path.with_suffix(".tmp").exists()


def test_derived_updates_do_not_upgrade_legacy_records(tmp_path: Path) -> None:
    path = tmp_path / "journal.md"
    legacy = b"[2026-01-01 | BTC | Buy | pending]\n\nDECISION:\nold"
    path.write_bytes(legacy)
    journal = TradingMemoryLog({"memory_log_path": str(path)})

    assert not journal.update_derived_extensions("BTC", "2026-01-01", {"derived": 1})
    assert not journal.update_derived_extensions("ETH", "2026-01-01", {"derived": 1})
    assert path.read_bytes() == legacy


def test_concurrent_derived_updates_keep_both_facts(
    tmp_path: Path, journal: TradingMemoryLog
) -> None:
    journal.store_decision("BTC", "2026-01-01", "Rating: Buy")
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(journal.update_derived_extensions, "BTC", "2026-01-01", {key: 1})
            for key in ("first", "second")
        ]
        assert [future.result(timeout=5) for future in futures] == [True, True]

    assert journal.update_with_outcome("BTC", "2026-01-01", 0.1, 0.05, 5, "settled")
    assert journal.update_derived_extensions("BTC", "2026-01-01", {"third": 3})
    assert journal.load_entries()[0]["raw_return"] == 0.1
    document = codec.decode((tmp_path / "journal.md").read_bytes())[0].document
    assert (document["first"], document["second"], document["third"]) == (1, 1, 3)


@pytest.mark.parametrize(
    "stamp,delay,accepted",
    [
        (STAMP, timedelta(0), True),
        (STAMP - timedelta(days=1), timedelta(0), False),
        (STAMP + timedelta(days=1), timedelta(0), True),
        (STAMP + timedelta(days=1), timedelta(milliseconds=1), False),
        (STAMP + timedelta(days=1, milliseconds=1), timedelta(0), False),
        (STAMP + timedelta(days=2), timedelta(0), False),
        (datetime(2026, 1, 2, 1, tzinfo=timezone(timedelta(hours=2))), timedelta(0), True),
        (datetime(2026, 1, 1, 1, tzinfo=timezone(timedelta(hours=2))), timedelta(0), False),
    ],
)
def test_forecast_date_matches_journal_or_exclusive_utc_cutoff(
    tmp_path: Path, journal: TradingMemoryLog, stamp: datetime, delay: timedelta, accepted: bool
) -> None:
    decision = forecast("wait", stamp=stamp, observable=stamp + delay)
    extensions = {"futures_forecast": decision.model_dump(mode="json")}
    if accepted:
        journal.store_decision("BTCUSDT", "2026-01-01", "Rating: Buy", extensions=extensions)
        assert journal.load_entries()[0]["futures_forecast"] == extensions["futures_forecast"]
    else:
        with pytest.raises(ExtensionError, match="journal date mismatch"):
            journal.store_decision("BTCUSDT", "2026-01-01", "Rating: Buy", extensions=extensions)
        assert not (tmp_path / "journal.md").exists()

    document = codec.pending_document("2026-01-01", "BTCUSDT", "Buy", "decision")
    document.update(extensions)
    record = codec.decode(codec.encode(document))[0]
    assert (record.entry is not None) == accepted


@pytest.mark.parametrize("field", ["futures_entry_assessment", "futures_outcome"])
def test_derived_futures_facts_require_frozen_forecast(
    tmp_path: Path, journal: TradingMemoryLog, field: str
) -> None:
    score = score_forecast(forecast(), series(), datetime(2026, 1, 8, tzinfo=UTC))
    value = score.entry if field == "futures_entry_assessment" else score
    extensions = {field: value.model_dump(mode="json")}
    with pytest.raises(ExtensionError, match="frozen forecast"):
        journal.store_decision("BTCUSDT", "2026-01-01", "Rating: Buy", extensions=extensions)
    assert not (tmp_path / "journal.md").exists()

    journal.store_decision("BTCUSDT", "2026-01-01", "Rating: Buy")
    before = (tmp_path / "journal.md").read_bytes()
    with pytest.raises(ExtensionError, match="frozen forecast"):
        journal.update_derived_extensions("BTCUSDT", "2026-01-01", extensions)
    assert (tmp_path / "journal.md").read_bytes() == before

    document = codec.pending_document("2026-01-01", "BTCUSDT", "Buy", "decision")
    document.update(extensions)
    assert codec.decode(codec.encode(document))[0].entry is None
