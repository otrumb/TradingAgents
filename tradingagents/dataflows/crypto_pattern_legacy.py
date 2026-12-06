"""Passive schema 2 JSON reader. Original bytes remain available for audit."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, JsonValue, TypeAdapter

from .crypto_models import ContextContractError

_JSON_OBJECT = TypeAdapter(dict[str, JsonValue])


class _LegacyCatalog(BaseModel):
    catalog_version: Literal["classic-crypto-v1"]


class _LegacyHeader(BaseModel):
    schema_version: Literal["2"]
    catalog: _LegacyCatalog
    streams: tuple[dict[str, JsonValue], ...]


@dataclass(frozen=True, slots=True)
class LegacyPatternEvidence:
    raw_bytes: bytes
    evidence_json: bytes
    label: Literal["legacy"] = "legacy"
    schema_version: Literal["2"] = "2"
    catalog_version: Literal["classic-crypto-v1"] = "classic-crypto-v1"

    @property
    def payload(self) -> dict[str, JsonValue]:
        """Return fresh parsed data so callers cannot alter retained evidence."""
        return _JSON_OBJECT.validate_json(self.evidence_json)


def read_legacy_pattern_evidence(raw: str | bytes) -> LegacyPatternEvidence:
    """Read sidecar JSON or JSON checkpoint state; never rescan or rewrite it."""
    original = raw.encode("utf-8") if isinstance(raw, str) else raw
    payload = _JSON_OBJECT.validate_json(original)
    evidence_json = original
    if "schema_version" not in payload:
        checkpoint = payload.get("checkpoint", payload)
        if not isinstance(checkpoint, dict):
            raise ContextContractError(field="legacy pattern checkpoint")
        channels = checkpoint.get("channel_values", checkpoint)
        if not isinstance(channels, dict):
            raise ContextContractError(field="legacy pattern channels")
        evidence = channels.get("crypto_pattern_evidence")
        if not isinstance(evidence, str) or not evidence:
            raise ContextContractError(field="legacy pattern evidence JSON")
        evidence_json = evidence.encode("utf-8")
    _LegacyHeader.model_validate_json(evidence_json)
    return LegacyPatternEvidence(raw_bytes=original, evidence_json=evidence_json)
