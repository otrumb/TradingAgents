"""Completed report runs, independent of journal and forecast samples."""

from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, Self

from pydantic import AwareDatetime, Field, ValidationError, model_validator

from tradingagents.dataflows.crypto_models import ContextContractError, FrozenModel
from tradingagents.dataflows.symbols import normalize_symbol, safe_ticker_component
from tradingagents.report_delta import ReportSnapshot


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
            candidates.append((prior.created_at, directory.name, prior))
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
