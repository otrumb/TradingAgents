"""Completed report runs, independent of journal and forecast samples."""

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

    @model_validator(mode="after")
    def consistent_run(self) -> Self:
        if (
            self.created_at.utcoffset() != timedelta(0)
            or normalize_symbol(self.ticker) != normalize_symbol(self.snapshot.ticker)
            or self.trade_date != self.snapshot.trade_date
        ):
            raise ContextContractError(field="report run identity/date/UTC timestamp")
        return self


def _recover_watch_reasons(
    directory: Path, root: Path, prior: ReportRunMetadata
) -> ReportRunMetadata:
    if prior.snapshot.watch_reasons is not None:
        return prior
    snapshot_path = directory / "evidence" / "report_snapshot.json"
    decision_path = directory / "evidence" / "crypto_futures_watch_decision.json"
    evidence_path = directory / "evidence" / "crypto_futures_watch.json"
    try:
        resolved_snapshot = snapshot_path.resolve()
        resolved_decision = decision_path.resolve()
        if (
            snapshot_path.is_symlink()
            or decision_path.is_symlink()
            or not resolved_snapshot.is_relative_to(directory)
            or not resolved_decision.is_relative_to(directory)
            or not resolved_snapshot.is_relative_to(root)
            or not resolved_decision.is_relative_to(root)
        ):
            return prior
        snapshot = ReportSnapshot.model_validate_json(snapshot_path.read_bytes(), strict=True)
        decision = WatchDecision.model_validate_json(decision_path.read_bytes(), strict=True)
        if evidence_path.is_symlink():
            return prior
        if evidence_path.exists():
            resolved_evidence = evidence_path.resolve()
            if (
                not resolved_evidence.is_relative_to(directory)
                or not resolved_evidence.is_relative_to(root)
                or evaluate_watch(
                    WatchSnapshot.model_validate_json(evidence_path.read_bytes(), strict=True)
                )
                != decision
            ):
                return prior
    except (OSError, RuntimeError, ValidationError):
        return prior
    if (
        snapshot != prior.snapshot
        or normalize_symbol(decision.symbol) != normalize_symbol(prior.ticker)
        or decision.action != prior.snapshot.watch_action
        or WatchDetails.from_decision(decision) != prior.snapshot.watch_details
    ):
        return prior
    return prior.model_copy(
        update={"snapshot": prior.snapshot.model_copy(update={"watch_reasons": decision.reasons})}
    )


def latest_prior_run(
    reports_dir: Path, destination: Path, current: ReportRunMetadata
) -> ReportRunMetadata | None:
    """Read only matching sibling sidecars; timestamps, never mtimes, order runs."""
    prefix = safe_ticker_component(current.ticker) + "_"
    candidates: list[tuple[AwareDatetime, str, ReportRunMetadata]] = []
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
            prior = ReportRunMetadata.model_validate_json(sidecar.read_bytes(), strict=True)
        except (OSError, RuntimeError, ValidationError):
            continue
        if (
            normalize_symbol(prior.ticker) == normalize_symbol(current.ticker)
            and prior.trade_date == current.trade_date
            and prior.created_at < current.created_at
        ):
            candidates.append(
                (prior.created_at, directory.name, _recover_watch_reasons(candidate, root, prior))
            )
    return max(candidates, key=lambda item: (item[0], item[1]))[2] if candidates else None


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
