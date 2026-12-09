import json
from pathlib import Path

import pytest

from tests.test_journal_audit import frame
from tradingagents.journal_audit import AuditQuery, audit_journal


@pytest.mark.parametrize(
    "asset,benchmark",
    [("ETHUSDT", ("binance_spot", "BTCUSDT")), ("BTCUSDT", ("cash", "USDT"))],
)
@pytest.mark.parametrize("include_exact", [False, True])
def test_primary_requires_exact_provider_and_benchmark(
    tmp_path: Path, asset: str, benchmark: tuple[str, str], include_exact: bool
) -> None:
    path = tmp_path / "journal"
    wrong_benchmark = ("cash", "USDT") if asset == "ETHUSDT" else ("binance_spot", "BTCUSDT")
    data = (
        frame(0, asset=asset, benchmark=wrong_benchmark)
        + frame(0, asset=asset, provider="yahoo", benchmark=benchmark)
        + frame(0, asset=asset, benchmark=("yahoo", benchmark[1]))
        + frame(0, asset=asset, benchmark=("binance_spot", "ETHUSDT"))
    )
    if include_exact:
        data += frame(0, asset=asset, benchmark=benchmark)
    path.write_bytes(data)
    audit = audit_journal(path, AuditQuery(assets=(asset,), min_sample=1))
    document = json.loads(audit.render_json())
    assert len(document["cohorts"]) == 4 + include_exact
    assert all(row["count"] == 1 for row in document["cohorts"])
    assert len(document["primary"]) == 1
    primary = document["primary"][0]
    answer = audit.render().split("Frozen entry-worth cohorts:", 1)[0].splitlines()[2:-1]
    assert len(answer) == 1
    if asset == "ETHUSDT":
        assert primary["semantics"] == "relative"
        assert primary["total"] == int(include_exact)
        assert primary["ai"]["status"] == primary["baseline"]["status"] == "insufficient"
        assert primary["ai"]["unscored"] == primary["baseline"]["unscored"] == int(include_exact)
        assert "rating" not in primary
    elif include_exact:
        assert primary["key"] == {
            "asset": asset,
            "asset_provider": "binance_spot",
            "benchmark": ":".join(benchmark),
            "window": "utc_days:7",
        }
        assert primary["count"] == 1 and primary["status"] == "sufficient"
        assert answer[0].split(" | ")[:3] == [asset, "binance_spot", ":".join(benchmark)]
    else:
        assert (primary["count"], primary["status"], primary["favorable"]) == (
            0,
            "insufficient",
            None,
        )
        assert answer == [f"{asset} | utc_days:7 | Underweight: insufficient (n=0)"]


def test_empty_journal_reports_missing_primary_as_insufficient(tmp_path: Path) -> None:
    path = tmp_path / "empty"
    path.write_bytes(b"")
    audit = audit_journal(path)
    assert audit.inventory.physical == 0
    btc, eth = json.loads(audit.render_json())["primary"]
    assert (btc["asset"], btc["status"], btc["favorable"]) == ("BTCUSDT", "insufficient", None)
    assert btc["negative_alpha_count"] == 0
    assert btc["negative_alpha_fraction"] is btc["mean_alpha_hex"] is None
    assert eth["asset"] == "ETHUSDT" and eth["total"] == 0
    for side in (eth["ai"], eth["baseline"]):
        assert side["status"] == "insufficient"
        assert side["mean_alpha_hex"] is side["coverage"] is None
