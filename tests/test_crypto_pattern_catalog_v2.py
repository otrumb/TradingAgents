import json
from collections import Counter
from importlib.metadata import distribution
from importlib.resources import files
from pathlib import Path

import pytest
import talib
from pydantic import ValidationError

from tradingagents.dataflows.crypto_pattern_catalog_v2 import (
    CatalogV2Error,
    load_pattern_catalog_v2,
)

SOURCE = files("tradingagents.dataflows").joinpath("catalogs/classic-crypto-v2.json")


def test_v2_packaged_catalog_matches_installed_registry() -> None:
    catalog = load_pattern_catalog_v2()

    assert catalog.catalog_version == "classic-crypto-v2"
    assert catalog.package_version == distribution("TA-Lib").version == "0.8.4"
    assert len(catalog.entries) == 136
    assert Counter(entry.implementation for entry in catalog.entries) == {
        "talib": 61,
        "catalog_only": 75,
    }
    assert {
        entry.function_name for entry in catalog.entries if entry.implementation == "talib"
    } == set(talib.get_function_groups()["Pattern Recognition"])
    ids = [entry.id for entry in catalog.entries]
    assert ids == sorted(set(ids))


def test_taxonomy_has_chapter_provenance_and_no_executable_function() -> None:
    entries = [
        entry
        for entry in load_pattern_catalog_v2().entries
        if entry.implementation == "catalog_only"
    ]

    assert [entry.source_chapter for entry in entries] == list(range(2, 77))
    assert {entry.source_url for entry in entries} == {
        "https://www.thepatternsite.com/mybooks.html"
    }
    assert all(entry.function_name is None for entry in entries)
    assert all(
        "\u00ae" not in entry.display_name and not entry.display_name.endswith("*")
        for entry in entries
    )


def test_loading_does_not_execute_any_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    def detector_called() -> None:
        pytest.fail("catalog loading executed detector")

    for name in talib.get_function_groups()["Pattern Recognition"]:
        monkeypatch.setattr(talib, name, detector_called)

    assert len(load_pattern_catalog_v2().entries) == 136


@pytest.mark.parametrize(
    "corruption",
    [
        "count",
        "duplicate",
        "order",
        "registry",
        "split",
        "chapter",
        "source",
        "executable",
        "identity",
        "display_name",
        "catalog_version",
        "package_version",
        "columns",
        "extra",
    ],
)
def test_invalid_v2_catalog_is_rejected(tmp_path: Path, corruption: str) -> None:
    payload = json.loads(SOURCE.read_text(encoding="utf-8"))
    match corruption:
        case "count":
            payload["entries"].pop()
        case "duplicate":
            payload["entries"][1] = payload["entries"][0]
        case "order":
            payload["entries"].reverse()
        case "registry":
            payload["entries"][0][3] = "CDLMISSING"
        case "split":
            payload["entries"][61][2] = "talib"
        case "chapter":
            payload["entries"][61][5] = 1
        case "source":
            payload["entries"][61][4] = "https://example.com"
        case "executable":
            payload["entries"][61][3] = "CDLHAMMER"
        case "identity":
            payload["entries"][0][0] = "candles.CDL1"
        case "display_name":
            payload["entries"][61][1] += "*"
        case "catalog_version" | "package_version":
            payload[corruption] = "wrong"
        case "columns":
            payload["columns"].reverse()
        case "extra":
            payload["description"] = "forbidden field"
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises((CatalogV2Error, ValidationError)):
        load_pattern_catalog_v2(path)


def test_installed_talib_version_drift_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(talib, "__version__", "wrong")

    with pytest.raises(CatalogV2Error, match="installed package version"):
        load_pattern_catalog_v2()


def test_installed_registry_drift_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    groups = talib.get_function_groups()
    groups["Pattern Recognition"] = groups["Pattern Recognition"][:-1]
    monkeypatch.setattr(talib, "get_function_groups", lambda: groups)

    with pytest.raises(CatalogV2Error, match="TA-Lib function registry"):
        load_pattern_catalog_v2()


def test_non_callable_talib_function_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(talib, "CDLHAMMER", None)

    with pytest.raises(CatalogV2Error, match="TA-Lib entry"):
        load_pattern_catalog_v2()
