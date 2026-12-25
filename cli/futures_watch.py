"""Run one rule-only Binance USD-M Futures Watch."""

from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from enum import StrEnum
from time import monotonic
from typing import Annotated, Final

import typer

from tradingagents.dataflows.crypto_models import Asset
from tradingagents.dataflows.crypto_watch import collect_watch
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import (
    INTERVALS,
    WaitReason,
    WatchDecision,
    WatchRequest,
    WatchSnapshot,
)
from tradingagents.dataflows.crypto_watch_report import render_watch_details
from tradingagents.report_futures_mark import price_side
from tradingagents.report_futures_observation import nearest_neckline, rolling_levels
from tradingagents.report_futures_reactions import render_recent_reactions
from tradingagents.report_language import ReportLanguage, label

app: Final = typer.Typer(add_completion=False)
_ICT: Final = timezone(timedelta(hours=7))
_WAIT: Final[dict[WaitReason, tuple[str, str]]] = {
    "unavailable": ("data unavailable", "không có dữ liệu"),
    "insufficient_history": ("insufficient history", "thiếu lịch sử nến"),
    "stale": ("stale data", "dữ liệu quá cũ"),
    "neutral_bias": ("no 1d bias", "chưa có xu hướng 1d"),
    "missing_setup": ("no 4h setup", "chưa có thiết lập 4h"),
    "missing_trigger": ("no 1h trigger", "chưa có kích hoạt 1h"),
    "timeframe_conflict": ("timeframes disagree", "các khung thời gian trái chiều"),
}


class WatchAsset(StrEnum):
    _value_: Asset
    BTC = "BTC"
    ETH = "ETH"
    SOL = "SOL"


class WatchLanguage(StrEnum):
    _value_: ReportLanguage
    EN = "en"
    VI = "vi"


def _close_boundary(value: datetime | None, language: ReportLanguage) -> str:
    if value is None:
        return label(language, "unavailable", "không có dữ liệu")
    zone = UTC if language == "en" else _ICT
    return (value + timedelta(milliseconds=1)).astimezone(zone).strftime("%Y-%m-%d %H:%M")


def _distance_percent(close: Decimal, level: Decimal) -> str:
    percent = abs(close - level) / level * 100
    return "<0.01%" if 0 < percent < Decimal("0.01") else f"{percent:.2f}%"


def _same_run_prices(
    snapshot: WatchSnapshot, watch: WatchDecision, language: ReportLanguage
) -> list[str]:
    rolling = label(language, "Rolling 1h Watch thresholds", "Ngưỡng Watch 1h cuốn chiếu")
    neckline = label(
        language,
        "Nearest confirmed reference",
        "Mốc xác nhận gần nhất",
    )
    finalized = label(language, "Finalized 1h close", "Giá đóng nến 1h đã chốt")
    cutoff = watch.cutoff
    if watch.statuses[2] != "ok" or cutoff is None:
        unavailable = label(language, "unavailable", "không có dữ liệu")
        return [f"- {finalized}: {unavailable}."]

    candles = snapshot.series[2].candles
    close = candles[-1].close
    lower, upper = rolling_levels(candles)
    lines = [
        f"- {finalized}: {close:f} USDT.",
        f"- {rolling}: Long > {upper:f} ({_distance_percent(close, upper)}); "
        f"Short < {lower:f} ({_distance_percent(close, lower)}).",
    ]
    reference = nearest_neckline(snapshot, language)
    if reference is None:
        absent = label(language, "none in eligible history", "không có trong lịch sử hợp lệ")
        return [*lines, f"- {neckline}: {absent}."]

    level = reference.level
    side = price_side(close, level, language)
    close_label = label(language, "close", "giá đóng")
    lines.append(
        f"- {neckline}: {reference.title} {level:f} USDT "
        f"({close_label} {side}, {_distance_percent(close, level)})."
    )
    lines.append(render_recent_reactions(reference, candles, language, cutoff=cutoff, compact=True))
    return lines


def _summary(snapshot: WatchSnapshot, watch: WatchDecision, language: ReportLanguage) -> list[str]:
    title = label(language, "Futures Watch (rule-only)", "Theo dõi Futures (chỉ theo quy tắc)")
    authority = label(
        language,
        "Authority: watch-only; no executable instructions.",
        "Thẩm quyền: chỉ theo dõi; không có chỉ dẫn giao dịch.",
    )
    contract = label(language, "Contract", "Hợp đồng")
    symbol = label(language, "Symbol", "Mã")
    source = label(language, "Source", "Nguồn")
    decision = label(language, "Decision", "Quyết định")
    wait = label(language, "Wait reason", "Lý do chờ")
    quality = label(language, "Data quality", "Chất lượng dữ liệu")
    reasons = ", ".join(label(language, *_WAIT[reason]) for reason in watch.reasons)
    action = {
        "wait": "WAIT",
        "consider_long": label(language, "Consider Long", "Cân nhắc Long"),
        "consider_short": label(language, "Consider Short", "Cân nhắc Short"),
    }[watch.action]
    zone = label(language, "UTC", "ICT (UTC+7)")
    closes = label(language, "close boundaries", "mốc đóng nến")
    stages = " | ".join(
        f"{interval} {label(language, 'ok', 'ổn') if status == 'ok' else label(language, *_WAIT[status])}"
        f" ({_close_boundary(stamp, language)})"
        for interval, status, stamp in zip(
            INTERVALS, watch.statuses, watch.latest_close_times, strict=True
        )
    )
    lines = [
        f"Binance {snapshot.market} {title}",
        f"- {authority}",
        f"- {contract}: {snapshot.market}; {symbol}: {snapshot.symbol}; {source}: {snapshot.source}{snapshot.endpoint}",
        f"- {decision}: {action}" + (f"; {wait}: {reasons}" if reasons else ""),
        f"- {quality}: {closes} ({zone}) | {stages}",
    ]
    failure = label(language, "Source failure", "Lỗi nguồn")
    if snapshot.clock_failure is not None:
        clock = label(language, "exchange clock", "đồng hồ sàn")
        lines.append(f"- {failure} ({clock}): {snapshot.clock_failure.kind}")
    else:
        lines.extend(
            f"- {failure} ({series.interval}): {series.failure.kind}"
            for series in snapshot.series
            if series.failure is not None
        )
    progress = []
    for side in ("Long", "Short"):
        checks = [
            c
            for c in watch.conditions
            if c.interval == "4h" and c.name.startswith(side.lower() + ":")
        ]
        count = (
            f"{sum(c.met for c in checks)}/{len(checks)}"
            if checks
            else label(language, "unavailable", "không có dữ liệu")
        )
        progress.append(f"4h {side}: {count}")
    lines.append("- " + " | ".join(progress))
    lines.extend(_same_run_prices(snapshot, watch, language))
    return lines


@app.command()
def main(
    asset: WatchAsset,
    lang: Annotated[
        WatchLanguage, typer.Option("--lang", help="Summary language.")
    ] = WatchLanguage.EN,
    details: Annotated[
        bool, typer.Option("--details", help="Include full rule diagnostics.")
    ] = False,
) -> None:
    """Evaluate closed candles for one USD-M perpetual, without running full analysis."""
    started = monotonic()
    # Match full analysis: collect before the evaluator applies its decision window.
    snapshot = collect_watch(WatchRequest(asset=asset.value, history_limit=337))
    decision = evaluate_watch(snapshot)
    language = lang.value
    lines = _summary(snapshot, decision, language)
    if details:
        heading = label(
            language,
            "Detailed Watch diagnostics",
            "Chẩn đoán Watch chi tiết (trường kỹ thuật bằng tiếng Anh)",
        )
        lines.extend(("", heading, render_watch_details(decision)))
    typer.echo("\n".join(lines))
    elapsed = label(language, "Elapsed", "Thời gian chạy")
    typer.echo(f"- {elapsed}: {monotonic() - started:.3f} s")

    if any(status != "ok" for status in decision.statuses):
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app(prog_name="python -m cli.futures_watch")
