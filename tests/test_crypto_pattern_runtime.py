import hashlib
import json
import socket
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from importlib.resources import files

import numpy as np
import pytest
import talib

from tradingagents.dataflows.crypto_models import ContextContractError, SourceFailure
from tradingagents.dataflows.crypto_pattern_catalog_v2 import load_pattern_catalog_v2
from tradingagents.dataflows.crypto_pattern_inputs import OHLCInputs, execute_talib, owned_fixture
from tradingagents.dataflows.crypto_pattern_models import PatternStreamKey
from tradingagents.dataflows.crypto_pattern_runtime import ClosedPatternStream, evaluate_stream
from tradingagents.dataflows.crypto_pattern_semantics import load_pattern_semantics
from tradingagents.dataflows.crypto_watch_models import WatchCandle

END = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def closed():
    data = owned_fixture()
    candles = tuple(
        WatchCandle(
            interval="1d",
            open_time=END - timedelta(days=160 - i),
            close_time=END - timedelta(days=159 - i, milliseconds=1),
            **{
                field: Decimal(str(getattr(data, field)[i]))
                for field in ("open", "high", "low", "close", "volume")
            },
        )
        for i in range(160)
    )
    return ClosedPatternStream(
        PatternStreamKey(asset="BTC", market="perpetual", timeframe="1d"),
        candles,
        END + timedelta(seconds=4),
        "/fapi/v1/klines",
    )


def forbid(*args, **kwargs):
    pytest.fail("Forbidden detector or network execution")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", forbid)


@pytest.mark.parametrize(
    "length,missing,failure,status",
    [
        (160, True, None, "missing_bars"),
        (20, False, None, "insufficient_history"),
        (0, False, None, "unavailable"),
        (160, False, SourceFailure(kind="transport", detail="offline"), "unavailable"),
    ],
)
def test_ineligible_stream_never_calls_detector(
    closed, monkeypatch, length, missing, failure, status
):
    for name in talib.get_function_groups()["Pattern Recognition"]:
        monkeypatch.setattr(talib, name, forbid)
    monkeypatch.setattr("tradingagents.dataflows.crypto_chart_runtime.detect_double_turns", forbid)
    candles = closed.candles[:length]
    if missing:
        candles = candles[:80] + candles[81:]
    result = evaluate_stream(replace(closed, candles=candles, failure=failure))
    assert (result.status, result.events, result.scan_coverage) == (status, (), None)


def test_all_61_run_once_with_owned_ohlc_and_default_args(closed, monkeypatch):
    calls = Counter()
    for name in talib.get_function_groups()["Pattern Recognition"]:
        detector = getattr(talib, name)

        def wrapped(*args, _name=name, _detector=detector, **kwargs):
            calls[_name] += 1
            assert len(args) == 4 and kwargs == {}
            assert all(
                a.dtype == np.float64 and a.flags.c_contiguous and a.flags.owndata for a in args
            )
            output = _detector(*args)
            for a in args:
                a[:] = 0
            return output

        monkeypatch.setattr(talib, name, wrapped)
    result = evaluate_stream(closed)
    assert calls == Counter(dict.fromkeys(talib.get_function_groups()["Pattern Recognition"], 1))
    assert result.status == "ok"
    coverage = result.scan_coverage
    assert coverage.error == ()
    assert set(result.chart_coverage.detected + result.chart_coverage.scanned_absent) == {
        "chart.double_top",
        "chart.double_bottom",
    }
    assert set(coverage.detected + coverage.scanned_absent) == {f"candles.{name}" for name in calls}
    for event in result.events:
        if event.event_type != "talib":
            continue
        expected = int(
            getattr(talib, event.pattern_id.removeprefix("candles."))(
                *(
                    np.array([float(getattr(c, field)) for c in closed.candles])
                    for field in ("open", "high", "low", "close")
                )
            )[-1]
        )
        assert event.raw_signal == expected
        assert event.status == "confirmed"
        assert event.signal_at == event.confirmation_at == closed.candles[-1].close_time
        assert event.observable_at == closed.observed_at
        reviewed = load_pattern_semantics().by_function[event.pattern_id.removeprefix("candles.")]
        assert event.direction == (
            ("bullish" if expected > 0 else "bearish")
            if reviewed.directional_semantics == "directional"
            else None
        )


@pytest.mark.parametrize("raw", [-200, -100, -1, 1, 100, 200])
def test_exact_signed_magnitude_and_latest_only(closed, monkeypatch, raw):
    def signal(*args):
        output = np.full(len(args[0]), -raw, dtype=np.int64)
        output[-1] = raw
        return output

    monkeypatch.setattr(talib, "CDLDOJI", signal)
    result = evaluate_stream(closed)
    events = [event for event in result.events if event.pattern_id == "candles.CDLDOJI"]
    assert len(events) == 1
    assert events[0].raw_signal == raw
    assert events[0].signal_at == closed.candles[-1].close_time
    assert events[0].direction is None


@pytest.mark.parametrize("invalid", ["exception", "list", "length", "float", "bool", "matrix"])
def test_partition_preserves_siblings_and_hides_error_messages(closed, monkeypatch, invalid):
    def broken(*args):
        match invalid:
            case "exception":
                raise RuntimeError("SECRET dependency message")
            case "list":
                return [0] * len(args[0])
            case "length":
                return np.zeros(1, dtype=np.int32)
            case "float":
                return np.zeros(len(args[0]), dtype=float)
            case "bool":
                return np.zeros(len(args[0]), dtype=bool)
            case "matrix":
                return np.zeros((len(args[0]), 1), dtype=np.int32)

    def absent(*args):
        output = np.ones(len(args[0]), dtype=np.int32)
        output[-1] = 0
        return output

    def detected(*args):
        return np.full(len(args[0]), -200, dtype=np.int32)

    monkeypatch.setattr(talib, "CDLDOJI", broken)
    monkeypatch.setattr(talib, "CDLHAMMER", absent)
    monkeypatch.setattr(talib, "CDLENGULFING", detected)
    result = evaluate_stream(closed)
    assert result.status == "execution_error"
    coverage = result.scan_coverage
    assert [(error.pattern_id, error.error_type) for error in coverage.error] == [
        ("candles.CDLDOJI", "RuntimeError" if invalid == "exception" else "ContextContractError")
    ]
    assert "candles.CDLHAMMER" in coverage.scanned_absent
    assert "candles.CDLENGULFING" in coverage.detected
    assert len(coverage.detected + coverage.scanned_absent) == 60
    assert "SECRET" not in result.model_dump_json()
    assert evaluate_stream(replace(closed, candles=())).status == "unavailable"


@pytest.mark.parametrize("index", [0, -1])
def test_rejects_any_unclosed_candle_before_detector_execution(closed, monkeypatch, index):
    for name in talib.get_function_groups()["Pattern Recognition"]:
        monkeypatch.setattr(talib, name, forbid)
    candles = list(closed.candles)
    candles[index] = candles[index].model_copy(
        update={"close_time": closed.observed_at + timedelta(seconds=1)}
    )
    with pytest.raises(ContextContractError, match="pattern observation before close"):
        evaluate_stream(replace(closed, candles=tuple(candles)))


def test_observation_before_final_close_rejected(closed):
    with pytest.raises(ContextContractError, match="pattern observation before close"):
        evaluate_stream(
            replace(closed, observed_at=closed.candles[-1].close_time - timedelta(microseconds=1))
        )


def test_all_real_detectors_ignore_changed_future_suffix():
    data = owned_fixture()
    prefix = OHLCInputs(*(getattr(data, field)[:128] for field in ("open", "high", "low", "close")))
    for entry in load_pattern_catalog_v2().entries:
        if entry.implementation != "talib":
            continue
        expected = execute_talib(entry, prefix)
        detector = getattr(talib, entry.function_name)
        for factor in (1, 7):
            arrays = tuple(
                np.concatenate((getattr(prefix, field), getattr(data, field)[128:] * factor))
                for field in ("open", "high", "low", "close")
            )
            assert int(detector(*arrays)[127]) == expected


def test_provenance_hashes_canonical_v2_catalog(closed):
    payload = json.loads(
        files("tradingagents.dataflows")
        .joinpath("catalogs/classic-crypto-v2.json")
        .read_text(encoding="utf-8")
    )
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()
    result = evaluate_stream(closed)
    assert result.provenance.dependency_version == "0.8.4"
    assert result.provenance.catalog_digest == "sha256:" + hashlib.sha256(canonical).hexdigest()
