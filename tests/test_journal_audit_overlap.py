import json
import re
from datetime import date, timedelta
from pathlib import Path

import pytest

from tests.test_journal_audit import frame
from tests.test_relative_journal import relative_frame
from tradingagents.journal_audit import AuditQuery, audit_journal
from tradingagents.memory import journal_records as codec


@pytest.mark.parametrize("reverse", [False, True])
def test_eight_daily_closed_seven_day_forecasts_select_one(tmp_path: Path, reverse: bool) -> None:
    path = tmp_path / "journal"
    starts = list(range(8))
    if reverse:
        starts.reverse()
    path.write_bytes(b"".join(frame(day, asset="BTCUSDT") for day in starts))

    audit = audit_journal(path)
    document = json.loads(audit.render_json())
    cohort = document["cohorts"][0]

    assert (cohort["candidates"], cohort["count"], cohort["excluded_overlap"]) == (8, 1, 7)
    assert cohort["status"] == "insufficient"
    assert cohort["hit_rate"] is cohort["mean_alpha"] is cohort["favorable"] is None
    assert [sample.entry_date for sample in audit.cohorts[0].selected] == ["2026-01-01"]
    assert document["primary"][0] == cohort
    assert document["inventory"]["complete_provenance"] == 8
    assert document["inventory"]["scoreable"] == 8
    row = audit.render().splitlines()[2]
    counters = {
        key: int(value)
        for key, value in re.findall(r"\b(candidates|selected|excluded_overlap)=(\d+)", row)
    }
    assert counters == {"candidates": 8, "selected": 1, "excluded_overlap": 7}


def test_selection_precedes_rating_groups_and_excludes_shared_endpoint(tmp_path: Path) -> None:
    path = tmp_path / "journal"
    path.write_bytes(
        frame(8) + b"".join(frame(day) for day in reversed(range(1, 8))) + frame(0, rating="Buy")
    )

    audit = audit_journal(path, AuditQuery(min_sample=1))
    rows = {row["rating"]: row for row in json.loads(audit.render_json())["cohorts"]}

    assert (rows["Buy"]["candidates"], rows["Buy"]["count"], rows["Buy"]["excluded_overlap"]) == (
        1,
        1,
        0,
    )
    underweight = rows["Underweight"]
    assert (underweight["candidates"], underweight["count"], underweight["excluded_overlap"]) == (
        8,
        1,
        7,
    )
    assert [sample.entry_date for sample in audit.cohorts[1].selected] == ["2026-01-09"]
    assert sum(row["candidates"] for row in rows.values()) == 9
    assert sum(row["count"] for row in rows.values()) == 2
    assert sum(row["excluded_overlap"] for row in rows.values()) == 7


@pytest.mark.parametrize(
    "dimension,value",
    [
        ("asset", "BTCUSDT"),
        ("asset_provider", "yahoo"),
        ("benchmark", "yahoo:USDT"),
        ("benchmark", "binance_spot:BTCUSDT"),
        ("window", "trading_sessions:7"),
        ("window", "utc_days:8"),
    ],
)
def test_overlap_budget_is_separate_for_each_exact_cohort(
    tmp_path: Path, dimension: str, value: str
) -> None:
    path = tmp_path / "journal"
    frames = []
    for day in range(8):
        frames.append(frame(day))
        document = codec.decode(frame(day))[0].document
        assert document is not None
        outcome = document["outcome"]
        if dimension == "asset":
            document["ticker"] = outcome["asset"]["symbol"] = value
        elif dimension == "asset_provider":
            outcome["asset"]["provider"] = value
        elif dimension == "benchmark":
            outcome["benchmark"]["provider"], outcome["benchmark"]["symbol"] = value.split(":")
        else:
            kind, count = value.split(":")
            outcome["window"] = {"kind": kind, "count": int(count)}
            outcome["holding_days"] = int(count)
            if kind == "utc_days":
                end = (date(2026, 1, 1) + timedelta(days=day + int(count))).isoformat()
                outcome["asset"]["exit_date"] = outcome["benchmark"]["exit_date"] = end
                outcome["resolution_date"] = end
        frames.append(codec.encode(document))
    path.write_bytes(b"".join(frames))

    rows = json.loads(audit_journal(path).render_json())["cohorts"]

    assert len(rows) == 2
    assert {row["key"][dimension] for row in rows} == {
        {
            "asset": "ETHUSDT",
            "asset_provider": "binance_spot",
            "benchmark": "cash:USDT",
            "window": "utc_days:7",
        }[dimension],
        value,
    }
    assert [(row["candidates"], row["count"], row["excluded_overlap"]) for row in rows] == [
        (8, 1, 7),
        (8, 1, 7),
    ]


@pytest.mark.parametrize("include_next", [False, True])
def test_relative_daily_windows_keep_paired_selection_and_accounting(
    tmp_path: Path, include_next: bool
) -> None:
    path = tmp_path / "journal"
    first = codec.decode(relative_frame(0, alpha=0.125))[0].document
    assert first is not None
    first["rating"] = first["relative_signal"]["absolute_bias"] = "Buy"
    path.write_bytes(
        (relative_frame(8, alpha=0.125) if include_next else b"")
        + b"".join(relative_frame(day, alpha=-0.5) for day in reversed(range(1, 8)))
        + codec.encode(first)
    )

    audit = audit_journal(path)
    document = json.loads(audit.render_json())
    comparison = document["relative_comparison"]
    count = 2 if include_next else 1

    assert (comparison["candidates"], comparison["count"], comparison["excluded_overlap"]) == (
        8 + int(include_next),
        count,
        7,
    )
    assert comparison["total"] == count
    for name in ("ai", "baseline"):
        side = comparison[name]
        assert (side["total"], side["scored"], side["unscored"], side["coverage"]) == (
            count,
            count,
            0,
            1.0,
        )
        assert side["status"] == "insufficient"
        assert side["mean_alpha"] is side["hit_rate"] is None
    scored = audit_journal(path, AuditQuery(min_sample=1)).relative_comparison
    assert scored.ai.mean_alpha == 0.125
    assert scored.baseline.mean_alpha == -0.125
    primary = next(row for row in document["primary"] if row.get("asset") == "ETHUSDT")
    assert {key: primary[key] for key in comparison} == comparison
    row = next(line for line in audit.render().splitlines()[2:] if line.startswith("ETHUSDT |"))
    counters = {
        key: int(value)
        for key, value in re.findall(r"\b(candidates|selected|excluded_overlap)=(\d+)", row)
    }
    assert counters == {
        "candidates": 8 + int(include_next),
        "selected": count,
        "excluded_overlap": 7,
    }
