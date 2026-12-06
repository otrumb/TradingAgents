import json
import subprocess
import sys

import pytest
from pydantic import ValidationError

from tradingagents.dataflows.crypto_pattern_legacy import read_legacy_pattern_evidence

OLD = b'{ "schema_version": "2", "catalog": {"catalog_version":"classic-crypto-v1", "total_count":300}, "streams":[{"events":[{"pattern_id":"chart.double_bottom","status":"forming","raw_signal":-1}]}] }\n'
V3 = OLD.replace(b'"2"', b'"3"').replace(b"classic-crypto-v1", b"classic-crypto-v2")


@pytest.mark.parametrize("envelope", ["sidecar", "state", "channels", "checkpoint"])
@pytest.mark.parametrize("archive", [OLD, V3])
def test_passive_legacy_reader_preserves_bytes_and_historical_events(envelope, archive):
    raw = archive
    if envelope != "sidecar":
        state = {"crypto_pattern_evidence": archive.decode()}
        if envelope in {"channels", "checkpoint"}:
            state = {"channel_values": state}
        if envelope == "checkpoint":
            state = {"checkpoint": state}
        raw = json.dumps(state).encode()
    evidence = read_legacy_pattern_evidence(raw)
    assert evidence.label == "legacy"
    assert evidence.raw_bytes == raw
    assert evidence.evidence_json == archive
    assert evidence.payload["streams"] == [
        {"events": [{"pattern_id": "chart.double_bottom", "status": "forming", "raw_signal": -1}]}
    ]


def test_legacy_payload_mutation_cannot_change_retained_evidence():
    evidence = read_legacy_pattern_evidence(OLD)
    evidence.payload.clear()
    assert evidence.payload["schema_version"] == "2"


@pytest.mark.parametrize(
    "raw",
    [
        b"{}",
        b"not json",
        OLD.replace(b'"2"', b'"3"'),
        OLD.replace(b"classic-crypto-v1", b"classic-crypto-v2"),
    ],
)
def test_reader_rejects_nonlegacy_or_missing_evidence(raw):
    with pytest.raises((ValidationError, ValueError)):
        read_legacy_pattern_evidence(raw)


def test_reader_does_not_import_detector_in_fresh_process():
    code = """
import sys
class BlockDetectors:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"ta_patterns", "talib"}:
            raise AssertionError("detector import")
sys.meta_path.insert(0, BlockDetectors())
from tradingagents.dataflows.crypto_pattern_legacy import read_legacy_pattern_evidence
assert read_legacy_pattern_evidence(sys.argv[1]).label == "legacy"
"""
    result = subprocess.run(
        [sys.executable, "-c", code, OLD.decode()],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr
