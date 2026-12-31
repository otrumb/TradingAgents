"""Read-only collector adapter and crypto analyst, with current-date isolation."""

import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Final, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from tradingagents.agents.context import get_language_instruction
from tradingagents.agents.state import AgentState
from tradingagents.crypto_report import render_public_evidence, without_json_dumps
from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.crypto_live_models import LiveCryptoAnalystContext, LiveCryptoContext
from tradingagents.dataflows.crypto_models import SnapshotRequest
from tradingagents.dataflows.crypto_spot_models import SpotPriceContext
from tradingagents.dataflows.futures_advisor_evidence import binance_advisor_context
from tradingagents.dataflows.symbols import crypto_base
from tradingagents.report_language import label, resolve_report_language

_EVIDENCE_CLOCK: Final = (
    "Freshness is relative to each source's recorded fetched_at or retrieved_at, "
    "never your own current date/time or the analysis date at midnight. "
    "Do not invent a now timestamp. Use supplied typed quality and freshness; "
    "do not relabel evidence as future based on another clock. "
    "Preserve typed future as future, not fresh; absent provider observation timestamps "
    "remain unknown even when collection time is known."
)
_EVIDENCE_CLOCK_VI: Final = (
    "Độ mới được đánh giá theo fetched_at hoặc retrieved_at đã ghi nhận của từng nguồn, "
    "không theo ngày giờ hiện tại của mô hình hay thời điểm nửa đêm của ngày phân tích. "
    "Không tự đặt thời điểm hiện tại. Dùng quality và freshness đã định kiểu; "
    "không gán lại dữ liệu là future theo đồng hồ khác. "
    "Giữ nguyên future, không coi là fresh; thời điểm quan sát do nhà cung cấp không có "
    "vẫn là unknown dù đã biết thời điểm thu thập."
)


class CryptoReport(TypedDict):
    messages: list[AIMessage]
    crypto_report: str
    crypto_context_data: str
    crypto_futures_advisor_context: str
    crypto_derivatives_data: str


def collect_crypto_report(ticker: str, trade_date: str, spot_prices: str = "") -> str:
    """Serve today's public context only; never fetch live data for other dates.

    Collector contract: crypto_context.collect_crypto_context(SnapshotRequest) returns
    LiveCryptoContext, whose render() returns canonical JSON.
    """
    if date.fromisoformat(trade_date) != datetime.now(UTC).date():
        unavailable = (
            f"Crypto context unavailable for {trade_date}: collector supplies current "
            "snapshots only; historical positioning, options and current intraday metrics "
            "are skipped. No current endpoints were fetched."
        )
        if spot_prices:
            unavailable += "\n\n" + render_public_evidence(
                SpotPriceContext.model_validate_json(spot_prices)
            )
        return unavailable
    asset = crypto_base(ticker) or ticker.strip().upper()
    if asset not in {"BTC", "ETH", "SOL"}:
        return f"Crypto context unavailable for {ticker}: collector supports BTC, ETH and SOL only."
    from tradingagents.dataflows.crypto_context import collect_crypto_context

    request = SnapshotRequest.model_validate({"asset": asset})
    context = collect_crypto_context(request)
    return LiveCryptoAnalystContext(
        asset=request.asset,
        snapshots=context.snapshots,
        derivatives=context.derivatives,
        unknowns=context.unknowns,
        spot_prices=(
            SpotPriceContext.model_validate_json(spot_prices)
            if spot_prices
            else SpotPriceContext(asset=request.asset)
        ),
    ).render()


def create_crypto_analyst(llm: BaseChatModel) -> Callable[[AgentState], CryptoReport]:
    """Pre-fetch public context; model receives no exchange or external tools."""

    def crypto_node(state: AgentState) -> CryptoReport:
        if state.get("asset_type", "stock") != "crypto":
            raise CryptoAssetRequiredError()
        ticker = state["company_of_interest"]
        trade_date = state["trade_date"]
        context = collect_crypto_report(ticker, trade_date, state.get("crypto_market_data", ""))
        context_data = ""
        advisor_context = ""
        derivatives_data = ""
        if date.fromisoformat(trade_date) != datetime.now(UTC).date() or not context.startswith(
            "{"
        ):
            report = context
        else:
            evidence = LiveCryptoAnalystContext.model_validate_json(context)
            advisor_context = binance_advisor_context(evidence).model_dump_json()
            if evidence.derivatives:
                derivatives_data = evidence.derivatives.model_dump_json()
            context_data = LiveCryptoContext(
                asset=evidence.asset, snapshots=evidence.snapshots, unknowns=evidence.unknowns
            ).render()
            context = json.dumps(
                {
                    **evidence.summary().model_dump(mode="json"),
                    "spot_prices": evidence.spot_prices.summary().model_dump(mode="json"),
                },
                sort_keys=True,
                indent=2,
            )
            response = llm.invoke(
                [
                    SystemMessage(
                        "You are a read-only crypto analyst. Analyze only supplied public "
                        "snapshots: positioning, derivatives, network activity, venue coverage, "
                        "timestamps, freshness and unknowns. "
                        + _EVIDENCE_CLOCK
                        + " Missing data is not zero. "
                        "Preserve typed quality: missing means null or empty successful evidence; "
                        "unavailable means explicit failure; unknown means freshness unproven, "
                        "including measured values without timestamps. "
                        "Spot not_eligible describes candle finality, not provider publication. "
                        "Historical intraday not_fetched is intentional, not missing. "
                        "Snapshots describe current context. Derivatives features summarize observed "
                        "Binance USD-M history ending at retrieval, not historical report-date reconstruction. "
                        "Funding mean uses arithmetic event rates; trend subtracts previous 7 UTC days "
                        "from last 7 UTC days. OI deltas use hourly contract observations and nearest "
                        "baseline within 30 minutes. OI delta measures change in total outstanding "
                        "contracts; it cannot attribute long/short opening or closing. Long/short "
                        "account ratios count accounts, not directional notional. Neither metric, "
                        "alone or together, proves new longs, directional notional, or liquidation "
                        "direction; explicitly state direction is unknown without separate supporting "
                        "evidence. Preserve horizons, counts, coverage and failures. Do not "
                        "mix spot_prices.latest_finalized (eligible completed UTC day) with "
                        "spot_prices.intraday (current price, never a daily close). State latest "
                        "eligible candle date, close, Binance Spot source, USDT quote, UTC interval, "
                        "server/retrieval times, strict cutoff and 5000ms finality lag. Label "
                        "intraday price separately with retrieval time and absent source timestamp. "
                        "Preserve failures and insufficient history; Yahoo adjusted/local-date rows "
                        "are not exchange-final UTC candles. Do not "
                        "invent observations, call tools, or place orders."
                        + get_language_instruction()
                    ),
                    HumanMessage(f"Asset: {ticker}\nAnalysis date: {trade_date}\n{context}"),
                ]
            )
            report = (
                label(
                    resolve_report_language("crypto", get_config().get("output_language")),
                    _EVIDENCE_CLOCK,
                    _EVIDENCE_CLOCK_VI,
                )
                + "\n\n"
                + without_json_dumps(response.text)
                + "\n\n"
                + render_public_evidence(evidence.spot_prices, evidence)
            )
        return {
            "messages": [AIMessage(content=report)],
            "crypto_report": report,
            "crypto_context_data": context_data,
            "crypto_futures_advisor_context": advisor_context,
            "crypto_derivatives_data": derivatives_data,
        }

    return crypto_node


class CryptoAssetRequiredError(ValueError):
    """Crypto analyst was selected for an incompatible asset."""

    def __init__(self) -> None:
        super().__init__("crypto analyst is only available for asset_type crypto")
