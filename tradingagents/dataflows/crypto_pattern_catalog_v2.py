"""Authoritative runtime catalog; loading neither certifies nor executes detectors.

Schema-v3 scanning uses the 61 TA-Lib entries. Bulkowski chapter titles remain
taxonomy-only entries without executable detectors.
"""

import re
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from importlib.resources import files
from pathlib import Path
from typing import Final, Literal, assert_never

import talib
from pydantic import BaseModel, ConfigDict

TALIB_VERSION: Final = "0.8.4"
BULKOWSKI_SOURCE: Final = "https://www.thepatternsite.com/mybooks.html"
TALIB_SOURCE: Final = "https://github.com/ta-lib/ta-lib-python"
Implementation = Literal["talib", "catalog_only"]
Row = tuple[str, str, Implementation, str | None, str, int | None]


class CatalogV2Error(ValueError):
    def __init__(self, field: str) -> None:
        self.field = field
        super().__init__(f"Invalid classic-crypto-v2 catalog: {field}")


class CatalogV2Wire(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    catalog_version: Literal["classic-crypto-v2"]
    package_version: Literal["0.8.4"]
    columns: tuple[str, ...]
    entries: tuple[Row, ...]


@dataclass(frozen=True, slots=True)
class PatternEntryV2:
    id: str
    display_name: str
    implementation: Implementation
    function_name: str | None
    source_url: str
    source_chapter: int | None


@dataclass(frozen=True, slots=True)
class PatternCatalogV2:
    catalog_version: Literal["classic-crypto-v2"]
    package_version: str
    entries: tuple[PatternEntryV2, ...]


def load_pattern_catalog_v2(path: Path | None = None) -> PatternCatalogV2:
    """Parse migration catalog and reject registry, identity, or provenance drift."""
    if version("TA-Lib") != TALIB_VERSION or talib.__version__ != TALIB_VERSION:
        raise CatalogV2Error("installed package version")
    source = (
        path if path is not None else files(__package__).joinpath("catalogs/classic-crypto-v2.json")
    )
    wire = CatalogV2Wire.model_validate_json(source.read_text(encoding="utf-8"))
    if wire.columns != (
        "id",
        "display_name",
        "implementation",
        "function_name",
        "source_url",
        "source_chapter",
    ):
        raise CatalogV2Error("columns")
    if Counter(row[2] for row in wire.entries) != {"talib": 61, "catalog_only": 75}:
        raise CatalogV2Error("implementation counts")
    ids = tuple(row[0] for row in wire.entries)
    if len(set(ids)) != 136 or ids != tuple(sorted(ids)):
        raise CatalogV2Error("unique sorted IDs")
    registry = talib.get_function_groups()["Pattern Recognition"]
    functions = tuple(row[3] for row in wire.entries if row[2] == "talib")
    if len(registry) != 61 or set(functions) != set(registry):
        raise CatalogV2Error("TA-Lib function registry")
    chapters = tuple(row[5] for row in wire.entries if row[2] == "catalog_only")
    if chapters != tuple(range(2, 77)):
        raise CatalogV2Error("Bulkowski chapters")
    entries = []
    for row in wire.entries:
        entry = PatternEntryV2(*row)
        if not entry.display_name.strip() or entry.display_name != entry.display_name.strip():
            raise CatalogV2Error("display name")
        match entry.implementation:
            case "talib":
                if (
                    entry.id != f"candles.{entry.function_name}"
                    or entry.source_url != TALIB_SOURCE
                    or entry.source_chapter is not None
                    or not callable(getattr(talib, entry.function_name or "", None))
                ):
                    raise CatalogV2Error("TA-Lib entry")
            case "catalog_only":
                slug = re.sub(r"[^a-z0-9]+", "_", entry.display_name.lower()).strip("_")
                if (
                    entry.id != f"chart.{slug}"
                    or entry.source_url != BULKOWSKI_SOURCE
                    or entry.function_name is not None
                    or "\u00ae" in entry.display_name
                    or entry.display_name.endswith("*")
                ):
                    raise CatalogV2Error("taxonomy-only entry")
            case unreachable:
                assert_never(unreachable)
        entries.append(entry)
    return PatternCatalogV2(wire.catalog_version, wire.package_version, tuple(entries))
