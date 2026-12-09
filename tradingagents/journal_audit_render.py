"""Public audit presentation; ETH primary reports relative predictions only."""

from dataclasses import asdict
from typing import TYPE_CHECKING

from tradingagents.forecast_cohort_reporting import comparison_lines
from tradingagents.memory.journal_records import JSONObject
from tradingagents.relative_comparison import compare_relative

if TYPE_CHECKING:
    from tradingagents.journal_audit import JournalAudit


def primary_rows(audit: "JournalAudit") -> list[JSONObject]:
    rows = []
    for asset in sorted(set(audit.query.assets)):
        if asset == "ETHUSDT":
            comparison = (
                audit.relative_comparison
                if audit.query.window == "utc_days:7"
                else compare_relative([], audit.query.min_sample)
            )
            rows.append(
                {
                    "asset": asset,
                    "key": {
                        "asset": asset,
                        "asset_provider": "binance_spot",
                        "benchmark": "binance_spot:BTCUSDT",
                        "window": audit.query.window,
                    },
                    "semantics": "relative",
                    **comparison.aggregate(),
                }
            )
            continue
        matches = [c.aggregate() for c in audit._primary(asset)]
        rows.extend(
            matches
            or [
                {
                    "asset": asset,
                    "window": audit.query.window,
                    "rating": audit.query.rating,
                    "semantics": "absolute",
                    "count": 0,
                    "candidates": 0,
                    "excluded_overlap": 0,
                    "status": "insufficient",
                    "favorable": None,
                    "mean_alpha": None,
                    "mean_alpha_hex": None,
                    "hit_rate": None,
                    "negative_alpha_count": 0,
                    "negative_alpha_fraction": None,
                }
            ]
        )
    return rows


def render_audit(audit: "JournalAudit") -> str:
    lines = [
        "Journal inventory: " + ", ".join(f"{k}={v}" for k, v in asdict(audit.inventory).items()),
        f"Advisory min_sample={audit.query.min_sample}; closed intervals; earliest finish selection "
        "across ratings within each exact cohort; shared endpoints overlap. "
        "Non-overlap does not establish statistical independence.",
    ]
    for row in primary_rows(audit):
        if row["semantics"] == "relative":
            lines.append(
                f"ETHUSDT | binance_spot | binance_spot:BTCUSDT | {audit.query.window} | "
                f"relative: candidates={row['candidates']}, selected={row['count']}, "
                f"excluded_overlap={row['excluded_overlap']}, total={row['total']}, "
                f"AI={row['ai']}, baseline={row['baseline']}"
            )
            continue
        key = row.get("key")
        if isinstance(key, dict):
            lines.append(
                f"{key['asset']} | {key['asset_provider']} | {key['benchmark']} | "
                f"{key['window']} | {row['rating']}: {row['status']} (n={row['count']}), "
                f"candidates={row['candidates']}, selected={row['count']}, "
                f"excluded_overlap={row['excluded_overlap']}, "
                f"negative_alpha_count={row['negative_alpha_count']}, "
                f"negative_alpha_fraction={row['negative_alpha_fraction']}, "
                f"mean_alpha={row['mean_alpha']}, hit_rate={row['hit_rate']}, "
                f"favorable={row['favorable']}"
            )
        else:
            lines.append(f"{row['asset']} | {row['window']} | {row['rating']}: insufficient (n=0)")
    lines.extend(comparison_lines(audit.forecast_worth_comparisons))
    return "\n".join(lines)
