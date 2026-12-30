import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import NoReturn

import pytest

from tradingagents.dataflows import (
    crypto_eth_c_preflight as evidence,
    crypto_watch_eth_c_holdout as cli,
    crypto_watch_p55d as replay,
)
from tradingagents.dataflows.crypto_p55d_paths import HourlyPaths
from tradingagents.dataflows.crypto_p55d_strategy import summarize
from tradingagents.dataflows.crypto_watch_benchmark import Window
from tradingagents.dataflows.crypto_watch_funding import FundingHistory
from tradingagents.dataflows.crypto_watch_models import WatchSeries, WatchSnapshot

START = datetime(2027, 1, 1, tzinfo=UTC)
END = datetime(2028, 1, 1, tzinfo=UTC)


def _unexpected(*_: Path | Window | datetime | WatchSnapshot | FundingHistory | None) -> NoReturn:
    pytest.fail("guard allowed access to an unexpected dependency")


def _args(root: Path, *mode: str) -> list[str]:
    return ["--archive-root", str(root / "archive"), "--funding-root", str(root / "funding"), *mode]


@pytest.fixture
def prepared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> evidence.PreparedHoldout:
    archive = WatchSnapshot(
        asset="ETH",
        symbol="ETHUSDT",
        cutoff=END,
        as_of=END,
        observable_at=END,
        server_time=None,
        series=(WatchSeries(interval="1d"), WatchSeries(interval="4h"), WatchSeries(interval="1h")),
    )
    funding = FundingHistory("ETHUSDT", {})
    inputs = (
        evidence.EvidenceFile(
            tmp_path / "synthetic.zip", "archive_zip", sha256(b"zip").hexdigest()
        ),
        evidence.EvidenceFile(
            tmp_path / "synthetic.zip.CHECKSUM", "archive_checksum", sha256(b"sidecar").hexdigest()
        ),
        evidence.EvidenceFile(
            tmp_path / "funding.json", "funding_wire", sha256(b"wire").hexdigest()
        ),
    )
    prepared = evidence.PreparedHoldout(archive, funding, inputs)

    def preflight(
        root: Path, funding_root: Path, window: Window, now: datetime
    ) -> evidence.PreparedHoldout:
        assert (root, funding_root) == (tmp_path / "archive", tmp_path / "funding")
        assert (window.start, window.end, now) == (START, END, END)
        return prepared

    monkeypatch.setattr(cli, "_utc_now", lambda: END)
    monkeypatch.setattr(evidence, "preflight", preflight)
    return prepared


@pytest.fixture
def synthetic_replay(prepared: evidence.PreparedHoldout, monkeypatch: pytest.MonkeyPatch) -> None:
    def audit(
        archive: WatchSnapshot, window: Window, history: FundingHistory
    ) -> replay.SymbolReport:
        assert archive is prepared.archive and history is prepared.funding
        assert (window.start, window.end) == (START, END)
        cell = summarize([], HourlyPaths.index(archive.series[2], END), history)
        return replay.SymbolReport(
            archive.symbol,
            0,
            0,
            0,
            {},
            {},
            {"B_neutral_bias": cell, "C_missing_trigger": cell},
            True,
        )

    monkeypatch.setattr(replay, "audit_symbol", audit)


@pytest.mark.parametrize(
    "now", [datetime(2026, 12, 31, tzinfo=UTC), datetime(2027, 12, 31, tzinfo=UTC)]
)
def test_early_exit_never_touches_pins_or_evidence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    now: datetime,
) -> None:
    monkeypatch.setattr(cli, "_utc_now", lambda: now)
    monkeypatch.setattr(cli, "_verify_pins", _unexpected)
    monkeypatch.setattr(evidence, "preflight", _unexpected)
    monkeypatch.setattr(replay, "audit_symbol", _unexpected)

    with pytest.raises(SystemExit) as exc:
        cli.main(_args(tmp_path, "--output-dir", str(tmp_path)))

    assert exc.value.code == 2
    assert "2028-01-01T00:00:00+00:00" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_modified_replay_dependency_blocks_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    read_bytes = Path.read_bytes

    def read_changed(path: Path) -> bytes:
        data = read_bytes(path)
        return data + b"\nchanged\n" if path.name == "crypto_watch_diagnostics.py" else data

    monkeypatch.setattr(Path, "read_bytes", read_changed)
    monkeypatch.setattr(cli, "_utc_now", lambda: END)
    monkeypatch.setattr(evidence, "preflight", _unexpected)

    with pytest.raises(SystemExit) as exc:
        cli.main(_args(tmp_path, "--preflight-only"))

    assert exc.value.code == 2
    assert "Checkout differs" in capsys.readouterr().err


def test_preflight_only_reports_evidence_but_never_scores_or_writes(
    tmp_path: Path,
    prepared: evidence.PreparedHoldout,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(replay, "audit_symbol", _unexpected)

    cli.main(_args(tmp_path, "--preflight-only"))

    document = json.loads(capsys.readouterr().out)
    assert document["status"] == "preflight_passed_not_scored"
    assert "verdict" not in document
    assert [item["sha256"] for item in document["inputs"]] == [
        file.sha256 for file in prepared.files
    ]
    assert list(tmp_path.iterdir()) == []


def test_evidence_failure_is_inconclusive_without_partial_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def reject(_root: Path, _funding_root: Path, _window: Window, _now: datetime) -> NoReturn:
        raise evidence.HoldoutEvidenceError("archive_missing", "synthetic missing candle")

    monkeypatch.setattr(cli, "_utc_now", lambda: END)
    monkeypatch.setattr(evidence, "preflight", reject)
    monkeypatch.setattr(replay, "audit_symbol", _unexpected)

    with pytest.raises(SystemExit) as exc:
        cli.main(_args(tmp_path, "--output-dir", str(tmp_path)))

    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "INCONCLUSIVE: archive_missing" in captured.err
    assert not captured.out and list(tmp_path.iterdir()) == []


def test_manifest_publication_failure_cleans_up_result(
    tmp_path: Path,
    synthetic_replay: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_publish(_path: Path, _target: Path) -> NoReturn:
        raise OSError("synthetic manifest publication failure")

    monkeypatch.setattr(Path, "rename", fail_publish)

    with pytest.raises(SystemExit) as exc:
        cli.main(_args(tmp_path, "--output-dir", str(tmp_path)))

    assert exc.value.code == 2
    assert "synthetic manifest publication failure" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_success_binds_exact_result_bytes_and_repeat_cannot_overwrite(
    tmp_path: Path,
    prepared: evidence.PreparedHoldout,
    synthetic_replay: None,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = _args(tmp_path, "--output-dir", str(tmp_path))

    cli.main(args)

    output = tmp_path / "eth-c-holdout-2027"
    result_bytes = (output / "result.json").read_bytes()
    manifest_bytes = (output / "manifest.json").read_bytes()
    result, manifest = json.loads(result_bytes), json.loads(manifest_bytes)
    assert (result["symbol"], result["cohort"]) == ("ETHUSDT", "C_missing_trigger")
    assert "B_neutral_bias" not in result_bytes.decode()
    assert result["verdict"]["status"] == "INCONCLUSIVE"
    assert result["verdict"]["live_authority"] is manifest["live_authority"] is False
    assert datetime.fromisoformat(manifest["start_inclusive_utc"]) == START
    for key in ("end_exclusive_utc", "run_started_at_utc", "run_finished_at_utc"):
        assert datetime.fromisoformat(manifest[key]) == END
    assert manifest["result"] == {"file": "result.json", "sha256": sha256(result_bytes).hexdigest()}
    assert "sha256" not in manifest and "sha256" not in result
    assert [item["sha256"] for item in manifest["inputs"]] == [
        file.sha256 for file in prepared.files
    ]

    monkeypatch.setattr(evidence, "preflight", _unexpected)
    monkeypatch.setattr(replay, "audit_symbol", _unexpected)
    with pytest.raises(SystemExit) as exc:
        cli.main(args)

    assert exc.value.code == 2
    assert "Refusing to overwrite" in capsys.readouterr().err
    assert (output / "result.json").read_bytes() == result_bytes
    assert (output / "manifest.json").read_bytes() == manifest_bytes
