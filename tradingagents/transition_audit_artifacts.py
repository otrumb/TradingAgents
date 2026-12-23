"""Authenticate saved Futures sidecars without opening report prose or live clients."""

from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from typing import Literal

from tradingagents.agents import schemas
from tradingagents.dataflows.crypto_models import ContextContractError
from tradingagents.dataflows.crypto_watch_models import WatchDecision, WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import (
    FuturesReferenceOutlook,
    OutlookInput,
    validate_outlook,
)
from tradingagents.dataflows.symbols import crypto_base
from tradingagents.report_runs import ReportRunMetadata, _artifacts_match, _watch_artifacts

# Initialize agents before report_runs reaches relative_run through report_delta.
del schemas

TimingStatus = Literal["recorded_completion", "missing_completion"]


@dataclass(frozen=True, slots=True)
class SavedWatch:
    snapshot: WatchSnapshot
    decision: WatchDecision
    cutoff: datetime
    observable_at: datetime


@dataclass(frozen=True, slots=True)
class SavedReport:
    created_at: datetime
    watch: SavedWatch | None
    outlook: FuturesReferenceOutlook | None = None
    completed_at: datetime | None = None

    @property
    def timing_status(self) -> TimingStatus:
        return "missing_completion" if self.completed_at is None else "recorded_completion"

    @property
    def ordered_at(self) -> datetime:
        return self.completed_at if self.completed_at is not None else self.created_at


def _read_sidecar(directory: Path, name: str) -> bytes:
    path = directory / "evidence" / name
    if path.is_symlink() or not path.resolve().is_relative_to(directory):
        raise ContextContractError(field="audit sidecar path")
    return path.read_bytes()


def _read_watch(directory: Path, root: Path, metadata: ReportRunMetadata) -> SavedWatch | str:
    artifacts = _watch_artifacts(directory, root, require_evidence=True)
    if artifacts is None or artifacts.evidence is None or not _artifacts_match(artifacts, metadata):
        return "missing_or_invalid_watch"
    snapshot, decision = artifacts.evidence, artifacts.decision
    reasons = metadata.snapshot.watch_reasons
    if snapshot.asset != crypto_base(metadata.ticker) or (
        reasons is not None and reasons != decision.reasons
    ):
        return "watch_metadata_mismatch"
    cutoff, observable_at = snapshot.cutoff, snapshot.observable_at
    if cutoff is None or observable_at is None:
        return "watch_clock_unavailable"
    if snapshot.as_of is not None:
        utc_cutoff = cutoff.astimezone(UTC)
        if utc_cutoff.time() != time.min or utc_cutoff.date() - metadata.trade_date != timedelta(
            days=1
        ):
            return "historical_cutoff_mismatch"
    return SavedWatch(snapshot, decision, cutoff, observable_at)


def _read_outlook(
    directory: Path, metadata: ReportRunMetadata, watch: SavedWatch
) -> FuturesReferenceOutlook | str:
    try:
        outlook = FuturesReferenceOutlook.model_validate_json(
            _read_sidecar(directory, "crypto_futures_outlook.json"), strict=True
        )
        if outlook.leaning != metadata.snapshot.outlook_leaning:
            return "outlook_metadata_mismatch"
        decision = watch.decision
        if (
            outlook.asset,
            outlook.symbol,
            outlook.as_of,
            outlook.watch_action,
            outlook.missing_evidence,
        ) != (
            decision.asset,
            decision.symbol,
            watch.cutoff,
            decision.action,
            decision.reasons,
        ):
            return "outlook_watch_mismatch"
        if outlook.status == "unavailable":
            return "outlook_unavailable"
        validate_outlook(
            outlook,
            OutlookInput(
                asset=decision.asset,
                symbol=decision.symbol,
                as_of=watch.cutoff,
                watch_action=decision.action,
                conditions=decision.conditions,
                missing_evidence=decision.reasons,
            ),
        )
    except FileNotFoundError:
        return "missing_outlook"
    except (OSError, RuntimeError, ValueError):
        return "invalid_outlook"
    return outlook


def load_reports(root: Path, asset: str) -> tuple[list[SavedReport], Counter[str]]:
    """Exclude unknown creation times; retain timed failures as adjacency breaks."""
    reports: list[SavedReport] = []
    excluded: Counter[str] = Counter()
    for directory in sorted(root.iterdir()):
        ticker, _, _ = directory.name.partition("_")
        if crypto_base(ticker) != asset or not directory.is_dir():
            continue
        try:
            if directory.is_symlink() or directory.resolve() != directory:
                excluded["unsafe_report_path"] += 1
                continue
            metadata = ReportRunMetadata.model_validate_json(
                _read_sidecar(directory, "report_run.json"), strict=True
            )
        except FileNotFoundError:
            excluded["missing_metadata"] += 1
            continue
        except (OSError, RuntimeError, ValueError):
            excluded["invalid_metadata"] += 1
            continue
        if metadata.ticker != ticker or metadata.snapshot.ticker != ticker:
            excluded["metadata_identity_mismatch"] += 1
            continue
        watch = _read_watch(directory, root, metadata)
        if isinstance(watch, str):
            excluded[watch] += 1
            reports.append(
                SavedReport(metadata.created_at, None, completed_at=metadata.completed_at)
            )
            continue
        outlook = _read_outlook(directory, metadata, watch)
        if isinstance(outlook, str):
            excluded[outlook] += 1
            reports.append(
                SavedReport(metadata.created_at, watch, completed_at=metadata.completed_at)
            )
        else:
            reports.append(SavedReport(metadata.created_at, watch, outlook, metadata.completed_at))
    return sorted(reports, key=lambda report: report.ordered_at), excluded
