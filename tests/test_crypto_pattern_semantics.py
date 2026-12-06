import hashlib
import json
from collections import Counter
from dataclasses import replace

import pytest
import talib
from pydantic import ValidationError

from tradingagents.dataflows import crypto_pattern_semantics as semantics
from tradingagents.dataflows.crypto_pattern_catalog_v2 import load_pattern_catalog_v2


def test_registry_covers_exact_installed_functions_and_executable_catalog() -> None:
    registry = semantics.load_pattern_semantics()
    catalog = load_pattern_catalog_v2()

    assert len(registry.entries) == len(registry.by_function) == 61
    assert set(registry.by_function) == set(talib.get_function_groups()["Pattern Recognition"])
    assert {(row.id, row.function_name) for row in registry.entries} == {
        (row.id, row.function_name) for row in catalog.entries if row.implementation == "talib"
    }
    assert Counter(
        (row.output_encoding, row.directional_semantics) for row in registry.entries
    ) == {
        ("bull_bear_sign", "directional"): 52,
        ("color_sign", "non_directional"): 3,
        ("boolean_presence", "non_directional"): 3,
        ("boolean_presence", "context_dependent"): 3,
    }


@pytest.mark.parametrize(
    ("function_name", "encoding", "direction"),
    [
        ("CDLHIGHWAVE", "color_sign", "non_directional"),
        ("CDLSHORTLINE", "color_sign", "non_directional"),
        ("CDLSPINNINGTOP", "color_sign", "non_directional"),
        ("CDLDOJI", "boolean_presence", "non_directional"),
        ("CDLLONGLEGGEDDOJI", "boolean_presence", "non_directional"),
        ("CDLRICKSHAWMAN", "boolean_presence", "non_directional"),
        ("CDLDRAGONFLYDOJI", "boolean_presence", "context_dependent"),
        ("CDLGRAVESTONEDOJI", "boolean_presence", "context_dependent"),
        ("CDLTAKURI", "boolean_presence", "context_dependent"),
    ],
)
def test_ambiguous_signs_never_claim_direction(
    function_name: str, encoding: str, direction: str
) -> None:
    row = semantics.load_pattern_semantics().by_function[function_name]

    assert (row.output_encoding, row.directional_semantics) == (encoding, direction)
    assert row.directional_semantics != "directional"


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "unknown", "count"])
def test_registry_rows_fail_closed(monkeypatch: pytest.MonkeyPatch, corruption: str) -> None:
    rows = list(semantics.SEMANTICS_ROWS)
    if corruption == "missing":
        rows.pop()
    elif corruption == "duplicate":
        rows[1] = rows[0]
    elif corruption == "unknown":
        rows[0] = ("CDLUNKNOWN", "bull_bear_sign", "directional")
    else:
        rows.append(("CDLUNKNOWN", "bull_bear_sign", "directional"))
    monkeypatch.setattr(semantics, "SEMANTICS_ROWS", tuple(rows))

    with pytest.raises(ValidationError):
        semantics.load_pattern_semantics()


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "unknown"])
def test_installed_registry_drift_fails_closed(
    monkeypatch: pytest.MonkeyPatch, corruption: str
) -> None:
    groups = talib.get_function_groups()
    names = list(groups["Pattern Recognition"])
    groups = groups | {"Pattern Recognition": names}
    if corruption == "missing":
        names.pop()
    elif corruption == "duplicate":
        names[1] = names[0]
    else:
        names[0] = "CDLUNKNOWN"
    monkeypatch.setattr(talib, "get_function_groups", lambda: groups)

    with pytest.raises(ValidationError, match="TA-Lib function registry"):
        semantics.load_pattern_semantics()


def test_version_drift_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(talib, "__version__", "0.8.5")

    with pytest.raises(ValidationError, match="installed package version"):
        semantics.load_pattern_semantics()


@pytest.mark.parametrize("field", ["id", "function_name"])
def test_executable_catalog_identity_drift_fails_closed(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    catalog = load_pattern_catalog_v2()
    entry = replace(catalog.entries[0], **{field: "unknown"})
    changed = replace(catalog, entries=(entry, *catalog.entries[1:]))
    monkeypatch.setattr(semantics, "load_pattern_catalog_v2", lambda: changed)

    with pytest.raises(ValidationError, match="executable catalog coverage"):
        semantics.load_pattern_semantics()


def test_directional_count_drift_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    rows = list(semantics.SEMANTICS_ROWS)
    rows[0] = (rows[0][0], "boolean_presence", "non_directional")
    monkeypatch.setattr(semantics, "SEMANTICS_ROWS", tuple(rows))

    with pytest.raises(ValidationError, match="classification counts"):
        semantics.load_pattern_semantics()


def test_unknown_lookup_fails_closed() -> None:
    registry = semantics.load_pattern_semantics()

    with pytest.raises(KeyError):
        registry.by_function["CDLUNKNOWN"]


def test_models_are_frozen_strict_and_forbid_extra_fields() -> None:
    registry = semantics.load_pattern_semantics()
    row = registry.by_function["CDLDOJI"]
    for model, field, value in (
        (row, "output_encoding", "bull_bear_sign"),
        (registry, "version", "wrong"),
    ):
        with pytest.raises(ValidationError, match="frozen_instance"):
            setattr(model, field, value)
    with pytest.raises(TypeError):
        registry.by_function["CDLDOJI"] = row
    for changes in (
        {"function_name": 123},
        {"output_encoding": "unknown"},
        {"directional_semantics": "bullish"},
        {"output_encoding": "boolean_presence", "directional_semantics": "directional"},
        {"unexpected": True},
    ):
        with pytest.raises(ValidationError):
            semantics.PatternSemantics.model_validate(row.model_dump() | changes)


def test_digest_is_canonical_versioned_and_independent_of_row_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = semantics.load_pattern_semantics()
    payload = {
        "version": "talib-candlestick-semantics-v1",
        "package_version": "0.8.4",
        "entries": [
            row.model_dump() for row in sorted(registry.entries, key=lambda row: row.function_name)
        ],
    }
    expected = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    monkeypatch.setattr(semantics, "SEMANTICS_ROWS", tuple(reversed(semantics.SEMANTICS_ROWS)))

    assert registry.version == payload["version"]
    assert registry.package_version == "0.8.4"
    assert registry.digest == expected
    assert semantics.load_pattern_semantics().digest == expected


def test_loading_semantics_never_executes_detectors(monkeypatch: pytest.MonkeyPatch) -> None:
    def detector_called() -> None:
        pytest.fail("semantics loading executed detector")

    for name in talib.get_function_groups()["Pattern Recognition"]:
        monkeypatch.setattr(talib, name, detector_called)

    assert len(semantics.load_pattern_semantics().entries) == 61
