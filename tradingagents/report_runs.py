"""Completed report runs, independent of journal and forecast samples."""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, Self

from pydantic import AwareDatetime, Field, ValidationError, model_validator

from tradingagents.dataflows.crypto_models import ContextContractError, FrozenModel
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import FuturesReferenceOutlook, ReviewPoint
from tradingagents.dataflows.symbols import normalize_symbol, safe_ticker_component
from tradingagents.report_delta import ReportSnapshot, WatchDetails
from tradingagents.report_futures_outlook import validated_outlook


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
    outlook: FuturesReferenceOutlook | None = None

    @property
    def review_point(self) -> ReviewPoint | None:
        return self.outlook.review_point if self.outlook is not None else None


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


def _snapshot_matches(directory: Path, root: Path, prior: ReportSnapshot) -> bool:
    path = directory / "evidence" / "report_snapshot.json"
    try:
        resolved = path.resolve(strict=True)
        return (
            not path.is_symlink()
            and resolved.is_relative_to(directory)
            and resolved.is_relative_to(root)
            and ReportSnapshot.model_validate_json(resolved.read_bytes(), strict=True) == prior
        )
    except (OSError, RuntimeError, ValidationError):
        return False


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


def _run_candidates(
    reports_dir: Path,
    destination: Path,
    current: ReportRunMetadata,
) -> Iterator[tuple[Path, _RunCandidate]]:
    prefix = safe_ticker_component(current.ticker) + "_"
    try:
        root = reports_dir.resolve()
        resolved_destination = destination.resolve()
    except (OSError, RuntimeError):
        return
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
        if (
            normalize_symbol(prior.ticker) == normalize_symbol(current.ticker)
            and prior.trade_date <= current.trade_date
            and prior.created_at < current.created_at
        ):
            yield root, _RunCandidate(candidate, prior)


def _saved_outlook(
    candidate: _RunCandidate, root: Path, artifacts: _WatchArtifacts
) -> FuturesReferenceOutlook | None:
    watch = artifacts.evidence
    prior = candidate.metadata
    if watch is None or prior.snapshot.outlook_leaning in (None, "unavailable"):
        return None
    path = candidate.directory / "evidence" / "crypto_futures_outlook.json"
    try:
        resolved = path.resolve(strict=True)
        if (
            path.is_symlink()
            or not resolved.is_relative_to(candidate.directory)
            or not resolved.is_relative_to(root)
        ):
            return None
        outlook = validated_outlook(
            {
                "asset_type": "crypto",
                "company_of_interest": prior.ticker,
                "crypto_futures_watch_evidence": watch.model_dump_json(),
                "crypto_futures_watch_data": artifacts.decision.model_dump_json(),
                "crypto_futures_outlook_data": resolved.read_text(encoding="utf-8"),
            }
        )
    except (OSError, RuntimeError, ValueError):
        return None
    if outlook is not None and outlook.leaning == prior.snapshot.outlook_leaning:
        return outlook
    return None


def latest_saved_run(
    reports_dir: Path,
    destination: Path,
    current: ReportRunMetadata,
    current_watch: WatchSnapshot | None,
) -> ReportRunSelection | None:
    selected = max(
        _run_candidates(reports_dir, destination, current),
        key=lambda item: (item[1].metadata.created_at, item[1].directory.name),
        default=None,
    )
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
    outlook = (
        _saved_outlook(candidate, root, artifacts)
        if watch is not None
        and artifacts is not None
        and (prior.completed_at is None or prior.completed_at < current.created_at)
        else None
    )
    return ReportRunSelection(metadata=prior, watch=watch, outlook=outlook)


def latest_prior_run(
    reports_dir: Path, destination: Path, current: ReportRunMetadata
) -> ReportRunMetadata | None:
    """Read only matching sibling sidecars; timestamps, never mtimes, order runs."""
    selected = max(
        (
            item
            for item in _run_candidates(reports_dir, destination, current)
            if item[1].metadata.trade_date == current.trade_date
        ),
        key=lambda item: (item[1].metadata.created_at, item[1].directory.name),
        default=None,
    )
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


def latest_saved_prior_date(
    reports_dir: Path,
    destination: Path,
    current: ReportRunMetadata,
    current_watch: WatchSnapshot | None,
) -> ReportSnapshot | None:
    """Select latest authenticated prior analysis date, known before this run's evidence."""
    observable = current_watch.observable_at if current_watch is not None else None
    before = min(current.created_at, observable) if observable is not None else current.created_at
    candidates = sorted(
        (
            item
            for item in _run_candidates(reports_dir, destination, current)
            if item[1].metadata.trade_date < current.trade_date
            and (completed := item[1].metadata.completed_at) is not None
            and completed < before
        ),
        key=lambda item: (
            item[1].metadata.trade_date,
            item[1].metadata.created_at,
            item[1].directory.name,
        ),
        reverse=True,
    )
    for root, candidate in candidates:
        prior = candidate.metadata
        artifacts = _watch_artifacts(candidate.directory, root, require_evidence=True)
        if not (
            artifacts is not None and artifacts.snapshot == prior.snapshot
        ) and not _snapshot_matches(candidate.directory, root, prior.snapshot):
            continue
        watch = artifacts.evidence if artifacts is not None else None
        comparable = (
            _artifacts_match(artifacts, prior)
            and watch is not None
            and watch.cutoff is not None
            and watch.observable_at is not None
            and prior.completed_at is not None
            and watch.observable_at <= prior.completed_at
            and current_watch is not None
            and current_watch.cutoff is not None
            and watch.cutoff < current_watch.cutoff
        )
        outlook_verified = (
            comparable
            and artifacts is not None
            and _saved_outlook(candidate, root, artifacts) is not None
        )
        return prior.snapshot.model_copy(
            update={
                "watch_details": prior.snapshot.watch_details if comparable else None,
                "outlook_leaning": prior.snapshot.outlook_leaning if outlook_verified else None,
            }
        )
    return None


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
