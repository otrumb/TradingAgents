import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from cli.main import app
from tests.test_journal_audit import frame
from tests.test_relative_journal import relative_frame
from tradingagents.journal_audit import AuditQuery, audit_journal
from tradingagents.memory import journal_records as codec
from tradingagents.relative_comparison import compare_relative


def test_zero_denominator() -> None:
    comparison = compare_relative([])
    assert comparison.total == comparison.count == 0
    for side in (comparison.ai, comparison.baseline):
        assert side.total == side.scored + side.unscored == 0
        assert (side.scored, side.unscored, side.coverage) == (0, 0, None)
        assert (side.min_sample, side.status) == (5, "insufficient")
        assert side.hit_rate is side.mean_alpha is side.mean_alpha_hex is None


@pytest.mark.parametrize("threshold", [2, 3])
def test_independent_threshold_and_exact_metrics(tmp_path: Path, threshold: int) -> None:
    path = tmp_path / "journal"
    alpha = 1.2345678901234567e-19
    path.write_bytes(
        relative_frame(0, alpha=alpha)
        + relative_frame(8, alpha=alpha)
        + relative_frame(16, "REVIEW", alpha=alpha)
        + frame(24, benchmark=("binance_spot", "BTCUSDT"))
    )
    comparison = audit_journal(path, AuditQuery(min_sample=threshold)).relative_comparison
    assert comparison.total == comparison.count == comparison.candidates == 4
    for side in (comparison.ai, comparison.baseline):
        assert side.total == side.scored + side.unscored == comparison.total
    assert (comparison.ai.scored, comparison.ai.unscored, comparison.ai.coverage) == (2, 2, 0.5)
    assert (
        comparison.baseline.scored,
        comparison.baseline.unscored,
        comparison.baseline.coverage,
    ) == (3, 1, 0.75)
    assert comparison.ai.min_sample == comparison.baseline.min_sample == threshold
    assert comparison.baseline.status == "sufficient"
    assert comparison.baseline.hit_rate == 0
    assert comparison.baseline.mean_alpha_hex == (-alpha).hex()
    if threshold == 2:
        assert comparison.ai.status == "sufficient"
        assert comparison.ai.hit_rate == 1
        assert comparison.ai.mean_alpha_hex == alpha.hex()
    else:
        assert comparison.ai.status == "insufficient"
        assert (
            comparison.ai.hit_rate
            is comparison.ai.mean_alpha
            is comparison.ai.mean_alpha_hex
            is None
        )


@pytest.mark.parametrize("bad", [None, {}, {"relative_bias_7d": "Buy"}])
def test_invalid_signal_reserves_window_without_changing_opaque_inventory(
    tmp_path: Path, bad: codec.JSONValue
) -> None:
    path = tmp_path / "journal"
    document = codec.decode(relative_frame(0))[0].document
    document["relative_signal"] = bad
    data = codec.encode(document) + relative_frame(0) + relative_frame(8)
    path.write_bytes(data)
    audit = audit_journal(path, AuditQuery(min_sample=1))
    comparison = audit.relative_comparison
    assert audit.inventory.opaque == 1
    assert (comparison.candidates, comparison.total, comparison.excluded_overlap) == (3, 2, 1)
    assert comparison.ai.scored == comparison.baseline.scored == 1
    assert comparison.ai.unscored == comparison.baseline.unscored == 1
    assert comparison.ai.coverage == comparison.baseline.coverage == 0.5
    assert path.read_bytes() == data


def test_eth_primary_relative_btc_absolute_and_private_deterministic_json(tmp_path: Path) -> None:
    path = tmp_path / "private-journal"
    data = relative_frame(0) + frame(0, asset="BTCUSDT") + b"opaque SECRET\xff"
    path.write_bytes(data)
    audit = audit_journal(path, AuditQuery(min_sample=1))
    rendered = audit.render_json()
    assert audit_journal(path, AuditQuery(min_sample=1)).render_json() == rendered
    btc, eth = json.loads(rendered)["primary"]
    assert btc["rating"] == "Underweight" and btc["status"] == "sufficient"
    assert btc["hit_rate"] == 1
    assert eth["semantics"] == "relative" and "rating" not in eth
    assert eth["ai"]["hit_rate"] == 1 and eth["baseline"]["hit_rate"] == 0
    assert eth["total"] == 1
    for name in ("ai", "baseline"):
        side = eth[name]
        assert side["total"] == side["scored"] + side["unscored"] == 1
        assert (side["scored"], side["unscored"], side["coverage"]) == (1, 0, 1)
        assert (side["min_sample"], side["status"]) == (1, "sufficient")
    legacy = [r for r in json.loads(rendered)["cohorts"] if r["key"]["asset"] == "ETHUSDT"]
    assert legacy[0]["semantics"] == "legacy_absolute"
    for output in (rendered, audit.render()):
        for private in ("SECRET", str(path), "physical_index", "entry_date", "2026-01-01"):
            assert private not in output
    assert path.read_bytes() == data


def test_cli_relative_insufficient_success_and_default_threshold(tmp_path: Path) -> None:
    path = tmp_path / "journal"
    path.write_bytes(relative_frame(0))
    result = CliRunner().invoke(app, ["journal-audit", "--path", str(path), "--json"])
    assert result.exit_code == 0, result.output
    eth = next(row for row in json.loads(result.output)["primary"] if row.get("asset") == "ETHUSDT")
    assert eth["ai"]["min_sample"] == 5
    assert eth["ai"]["status"] == "insufficient"
    assert eth["ai"]["mean_alpha"] is None


def test_legacy_and_opaque_without_exact_outcomes_do_not_supply_denominator(tmp_path: Path) -> None:
    path = tmp_path / "journal"
    path.write_bytes(
        b"[2026-01-01 | ETHUSDT | Underweight | +1% | -2% | 7d]"
        + codec.SEPARATOR.encode()
        + b"opaque\xff"
    )
    audit = audit_journal(path)
    assert audit.inventory.recognized == audit.inventory.opaque == 1
    assert audit.relative_comparison.total == 0


@pytest.mark.parametrize("count", [4, 5])
def test_default_threshold_boundary(tmp_path: Path, count: int) -> None:
    path = tmp_path / "journal"
    path.write_bytes(b"".join(relative_frame(n * 8) for n in range(count)))
    comparison = audit_journal(path).relative_comparison
    for side in (comparison.ai, comparison.baseline):
        assert side.scored == count and side.coverage == 1
        assert side.status == ("sufficient" if count == 5 else "insufficient")
        assert (side.mean_alpha is None) == (count < 5)


@pytest.mark.parametrize("rating", ["Buy", "Sell", "Underweight", "REVIEW"])
def test_eth_primary_ignores_absolute_rating(tmp_path: Path, rating: str) -> None:
    path = tmp_path / "journal"
    document = codec.decode(relative_frame(0))[0].document
    document["rating"] = document["relative_signal"]["absolute_bias"] = rating
    path.write_bytes(codec.encode(document))
    audit = audit_journal(path, AuditQuery(assets=("ETHUSDT",), rating="Sell", min_sample=1))
    primary = json.loads(audit.render_json())["primary"][0]
    assert "rating" not in primary
    assert primary["ai"]["scored"] == 1 and primary["ai"]["hit_rate"] == 1
    assert primary["baseline"]["hit_rate"] == 0


def test_nonseven_day_query_does_not_relabel_relative_measurement(tmp_path: Path) -> None:
    path = tmp_path / "journal"
    path.write_bytes(relative_frame(0))
    audit = audit_journal(path, AuditQuery(window="utc_days:14", min_sample=1))
    primary = json.loads(audit.render_json())["primary"][1]
    assert primary["total"] == 0 and primary["ai"]["status"] == "insufficient"
    assert audit.relative_comparison.total == 1
