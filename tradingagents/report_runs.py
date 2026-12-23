"""Completed report runs, independent of journal and forecast samples."""

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, Self

from pydantic import AwareDatetime, Field, ValidationError, model_validator

from tradingagents.dataflows.crypto_models import ContextContractError, FrozenModel
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.dataflows.symbols import normalize_symbol, safe_ticker_component
from tradingagents.report_delta import ReportSnapshot, WatchDetails


class ReportRunMetadata(FrozenModel):
    schema_version: Literal[1]
    ticker: str = Field(min_length=1, strict=True)
    trade_date: date = Field(strict=True)
    created_at: AwareDatetime
    snapshot: ReportSnapshot
    completed_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def consistent_run(self) -> Self:
        if (
            self.created_at.utcoffset() != timedelta(0)
            or normalize_symbol(self.ticker) != normalize_symbol(self.snapshot.ticker)
            or self.trade_date != self.snapshot.trade_date
        ):
            raise ContextContractError(field="report run identity/date/UTC timestamp")
        if self.completed_at is not None and (
            self.completed_at.utcoffset() != timedelta(0) or self.completed_at < self.created_at
        ):
            raise ContextContractError(
                field="report run completed_at must be UTC and >= created_at"
            )
        return self


@dataclass(frozen=True, slots=True)
class ReportRunSelection:
    metadata: ReportRunMetadata
    watch: WatchSnapshot | None


@dataclass(frozen=True, slots=True)
class _RunCandidate:
    directory: Path
    metadata: ReportRunMetadata


@dataclass(frozen=True, slots=True)
class _WatchArtifacts:
    snapshot: ReportSnapshot
    decision: WatchDecision
    evidence: WatchSnapshot | None


def _watch_artifacts(
    directory: Path, root: Path, *, require_evidence: bool
) -> _WatchArtifacts | None:
    snapshot_path = directory / "evidence" / "report_snapshot.json"
    decision_path = directory / "evidence" / "crypto_futures_watch_decision.json"
    evidence_path = directory / "evidence" / "crypto_futures_watch.json"
    try:
        paths = (snapshot_path, decision_path, evidence_path)
        checked = paths if require_evidence or evidence_path.exists() else paths[:2]
        resolved = tuple(path.resolve() for path in checked)
        if any(path.is_symlink() for path in checked) or any(
            not path.is_relative_to(directory) or not path.is_relative_to(root) for path in resolved
        ):
            return None
        snapshot = ReportSnapshot.model_validate_json(resolved[0].read_bytes(), strict=True)
        decision = WatchDecision.model_validate_json(resolved[1].read_bytes(), strict=True)
        evidence = (
            WatchSnapshot.model_validate_json(resolved[2].read_bytes(), strict=True)
            if len(resolved) == 3
            else None
        )
    except (OSError, RuntimeError, ValidationError):
        return None
    if evidence is not None and evaluate_watch(evidence) != decision:
        return None
    return _WatchArtifacts(snapshot=snapshot, decision=decision, evidence=evidence)


def _artifacts_match(artifacts: _WatchArtifacts | None, prior: ReportRunMetadata) -> bool:
    if artifacts is None:
        return False
    snapshot, decision = artifacts.snapshot, artifacts.decision
    return not (
        snapshot != prior.snapshot
        or normalize_symbol(decision.symbol) != normalize_symbol(prior.ticker)
        or decision.action != prior.snapshot.watch_action
        or WatchDetails.from_decision(decision) != prior.snapshot.watch_details
    )


def _latest_candidate(
    reports_dir: Path,
    destination: Path,
    current: ReportRunMetadata,
    *,
    same_day: bool,
) -> tuple[Path, _RunCandidate] | None:
    prefix = safe_ticker_component(current.ticker) + "_"
    candidates: list[tuple[AwareDatetime, str, _RunCandidate]] = []
    try:
        root = reports_dir.resolve()
        resolved_destination = destination.resolve()
    except (OSError, RuntimeError):
        return None
    for directory in reports_dir.glob(f"{prefix}*"):
        sidecar = directory / "evidence" / "report_run.json"
        try:
            candidate = directory.resolve()
            resolved_sidecar = sidecar.resolve()
            if (
                not directory.is_dir()
                or directory.is_symlink()
                or candidate == resolved_destination
                or sidecar.is_symlink()
                or not resolved_sidecar.is_relative_to(candidate)
                or not resolved_sidecar.is_relative_to(root)
            ):
                continue
            prior = ReportRunMetadata.model_validate_json(
                resolved_sidecar.read_bytes(), strict=True
            )
        except (OSError, RuntimeError, ValidationError):
            continue
        eligible_date = (
            prior.trade_date == current.trade_date
            if same_day
            else prior.trade_date <= current.trade_date
        )
        if (
            normalize_symbol(prior.ticker) == normalize_symbol(current.ticker)
            and eligible_date
            and prior.created_at < current.created_at
        ):
            candidates.append((prior.created_at, directory.name, _RunCandidate(candidate, prior)))
    if not candidates:
        return None
    return root, max(candidates, key=lambda item: (item[0], item[1]))[2]


def latest_saved_run(
    reports_dir: Path,
    destination: Path,
    current: ReportRunMetadata,
    current_watch: WatchSnapshot | None,
) -> ReportRunSelection | None:
    selected = _latest_candidate(reports_dir, destination, current, same_day=False)
    if selected is None:
        return None
    root, candidate = selected
    prior = candidate.metadata
    artifacts = _watch_artifacts(candidate.directory, root, require_evidence=True)
    matched = _artifacts_match(artifacts, prior)
    watch = artifacts.evidence if matched and artifacts is not None else None
    if matched and artifacts is not None and prior.snapshot.watch_reasons is None:
        prior = prior.model_copy(
            update={
                "snapshot": prior.snapshot.model_copy(
                    update={"watch_reasons": artifacts.decision.reasons}
                )
            }
        )
    if (
        watch is not None
        and current_watch is not None
        and (
            watch.cutoff is None
            or current_watch.cutoff is None
            or watch.cutoff >= current_watch.cutoff
        )
    ):
        watch = None
    return ReportRunSelection(metadata=prior, watch=watch)


def latest_prior_run(
    reports_dir: Path, destination: Path, current: ReportRunMetadata
) -> ReportRunMetadata | None:
    """Read only matching sibling sidecars; timestamps, never mtimes, order runs."""
    selected = _latest_candidate(reports_dir, destination, current, same_day=True)
    if selected is None:
        return None
    root, candidate = selected
    prior = candidate.metadata
    if prior.snapshot.watch_reasons is not None:
        return prior
    artifacts = _watch_artifacts(candidate.directory, root, require_evidence=False)
    if not _artifacts_match(artifacts, prior) or artifacts is None:
        return prior
    return prior.model_copy(
        update={
            "snapshot": prior.snapshot.model_copy(
                update={"watch_reasons": artifacts.decision.reasons}
            )
        }
    )


def write_run_metadata(path: Path, metadata: ReportRunMetadata) -> None:
    """Publish completion marker with atomic replacement on the same filesystem."""
    destination = path / "evidence" / "report_run.json"
    destination.parent.mkdir(exist_ok=True)
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(metadata.model_dump_json(indent=2).encode("utf-8"))
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
