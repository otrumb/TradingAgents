"""Run the locked ETHUSDT C holdout locally after the evidence cutoff."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from decimal import DecimalException
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypedDict

if TYPE_CHECKING:
    from .crypto_eth_c_preflight import EvidenceKind, PreparedHoldout

PROTOCOL_COMMIT: Final = "22b0e523ff66ba3142272fbc3632b8581a451f2c"
REPLAY_COMMIT: Final = "4732f68a947b5cdf8d114a850997e2d826628b08"
PROTOCOL_PATH: Final = "docs/futures-watch-eth-c-holdout.md"
START: Final = datetime(2027, 1, 1, tzinfo=UTC)
END: Final = datetime(2028, 1, 1, tzinfo=UTC)
SYMBOL: Final = "ETHUSDT"
COHORT: Final = "C_missing_trigger"
RUN_DIR: Final = "eth-c-holdout-2027"
REPO: Final = Path(__file__).resolve().parents[2]

# Transitive local imports of P5.5D, including module initializers and input models.
REPLAY_PATHS: Final = (
    "tradingagents/__init__.py",
    "tradingagents/report_language.py",
    *(
        f"tradingagents/dataflows/{name}.py"
        for name in (
            "__init__",
            "crypto_derivatives_models",
            "crypto_forecast_models",
            "crypto_forecast_scoring",
            "crypto_models",
            "crypto_p55d_paths",
            "crypto_p55d_strategy",
            "crypto_spot_models",
            "crypto_watch_ablation",
            "crypto_watch_archive",
            "crypto_watch_backtest",
            "crypto_watch_benchmark",
            "crypto_watch_benchmark_scoring",
            "crypto_watch_diagnostics",
            "crypto_watch_evaluator",
            "crypto_watch_funding",
            "crypto_watch_models",
            "crypto_watch_p51_archive",
            "crypto_watch_p55d",
            "crypto_watch_report",
            "crypto_watch_scenario_models",
        )
    ),
)


class HoldoutRunError(ValueError):
    pass


class ManifestInput(TypedDict):
    path: str
    kind: EvidenceKind
    sha256: str


def _manifest_inputs(prepared: PreparedHoldout) -> list[ManifestInput]:
    return [
        ManifestInput(path=str(file.path.absolute()), kind=file.kind, sha256=file.sha256)
        for file in prepared.files
    ]


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _verify_pins() -> None:
    """Compare checkout source to pinned blobs without depending on HEAD or index."""
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("GIT_")}
    env.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="", GIT_OPTIONAL_LOCKS="0")
    for commit, paths in ((PROTOCOL_COMMIT, (PROTOCOL_PATH,)), (REPLAY_COMMIT, REPLAY_PATHS)):
        for path in paths:
            source = REPO / path
            if source.resolve(strict=True) != source or not source.is_file():
                raise HoldoutRunError(f"Not a regular checkout file: {path}")
            try:
                pinned = subprocess.run(
                    ("git", "--no-replace-objects", "cat-file", "blob", f"{commit}:{path}"),
                    cwd=REPO,
                    env=env,
                    check=True,
                    capture_output=True,
                    timeout=15,
                ).stdout
            except (OSError, subprocess.SubprocessError) as exc:
                raise HoldoutRunError(f"Cannot verify {commit}:{path} with local Git") from exc
            # Allow Git's Windows checkout line endings, not arbitrary clean filters.
            if source.read_bytes().replace(b"\r\n", b"\n") != pinned:
                raise HoldoutRunError(f"Checkout differs from {commit}:{path}")


def _output_path(output_dir: Path) -> Path:
    root = output_dir.resolve(strict=True)
    if not root.is_dir() or root.is_relative_to(REPO) or root.anchor.startswith(("\\\\", "//")):
        raise HoldoutRunError(
            "--output-dir must be an existing local directory outside the checkout"
        )
    target = root / RUN_DIR
    if os.path.lexists(target):
        raise HoldoutRunError(f"Refusing to overwrite existing run: {target}")
    return target


def _record_run(target: Path, prepared: PreparedHoldout, started_at: datetime) -> None:
    from .crypto_eth_c_verdict import evaluate_verdict
    from .crypto_watch_benchmark import Window, _json_value
    from .crypto_watch_p55d import PROTOCOL as REPLAY_PROTOCOL, audit_symbol

    encode = partial(json.dumps, default=_json_value, indent=2, sort_keys=True, allow_nan=False)
    # Atomic reservation: only the caller that creates this directory may score or publish.
    target.mkdir(mode=0o700)
    completed = False
    try:
        report = audit_symbol(prepared.archive, Window(START, END), prepared.funding)
        if report.symbol != SYMBOL or COHORT not in report.strategy_168h_by_cohort:
            raise HoldoutRunError("Replay did not produce the locked ETHUSDT C cell")
        verdict = evaluate_verdict(report)
        cell = report.strategy_168h_by_cohort[COHORT]
        result = {
            "symbol": SYMBOL,
            "cohort": COHORT,
            "verdict": asdict(verdict),
            "proxy_full": {name: asdict(stats) for name, stats in cell.proxy_full.items()},
            "proxy_matched": {name: asdict(stats) for name, stats in cell.proxy_matched.items()},
        }
        result_bytes = (encode(result) + "\n").encode("utf-8")
        manifest = {
            "protocol_commit": PROTOCOL_COMMIT,
            "protocol_path": PROTOCOL_PATH,
            "replay_commit": REPLAY_COMMIT,
            "replay_protocol": REPLAY_PROTOCOL,
            "symbol": SYMBOL,
            "cohort": COHORT,
            "live_authority": False,
            "start_inclusive_utc": START,
            "end_exclusive_utc": END,
            "run_started_at_utc": started_at,
            "run_finished_at_utc": _utc_now(),
            "inputs": _manifest_inputs(prepared),
            "result": {"file": "result.json", "sha256": sha256(result_bytes).hexdigest()},
        }
        with (target / "result.json").open("xb") as stream:
            stream.write(result_bytes)
        staged = target / ".manifest.tmp"
        with staged.open("xb") as stream:
            stream.write((encode(manifest) + "\n").encode("utf-8"))
        # Manifest is the completion marker; never expose a partly written manifest.
        staged.rename(target / "manifest.json")
        completed = True
    finally:
        if not completed:
            shutil.rmtree(target)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--archive-root", required=True, type=Path)
    parser.add_argument("--funding-root", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--preflight-only", action="store_true", help="validate evidence without scoring"
    )
    mode.add_argument(
        "--output-dir", type=Path, help="authorize artifacts in an existing local directory"
    )
    args = parser.parse_args(argv)

    started_at = _utc_now()
    if started_at < END:
        parser.error(f"ETHUSDT C holdout is closed to access until {END.isoformat()}")
    try:
        _verify_pins()
        target = _output_path(args.output_dir) if args.output_dir is not None else None
        from .crypto_eth_c_preflight import HoldoutEvidenceError, preflight
        from .crypto_watch_benchmark import Window

        try:
            prepared = preflight(
                args.archive_root, args.funding_root, Window(START, END), started_at
            )
        except HoldoutEvidenceError as exc:
            parser.error(f"ETHUSDT C INCONCLUSIVE: {exc.status}; not scored: {exc}")

        if target is None:
            print(
                json.dumps(
                    {
                        "symbol": SYMBOL,
                        "cohort": COHORT,
                        "status": "preflight_passed_not_scored",
                        "live_authority": False,
                        "inputs": _manifest_inputs(prepared),
                    }
                )
            )
            return
        _record_run(target, prepared, started_at)
    except (OSError, ValueError, DecimalException, OverflowError) as exc:
        parser.error(f"ETHUSDT C holdout rejected: {exc}")


if __name__ == "__main__":
    main()
