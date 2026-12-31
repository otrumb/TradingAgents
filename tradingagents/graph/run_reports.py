import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import tradingagents
from tradingagents.agents.rating import run_rating
from tradingagents.dataflows.crypto_watch_models import WatchSnapshot
from tradingagents.dataflows.symbols import safe_ticker_component
from tradingagents.forecast_journal import run_facts
from tradingagents.llm_clients import tier_provider
from tradingagents.report_measurements import report_context
from tradingagents.report_runs import (
    ReportRunMetadata,
    latest_prior_run,
    latest_saved_prior_date,
    latest_saved_run,
    write_run_metadata,
)
from tradingagents.reporting import write_report_tree


class RunReports:
    def run_settings(self) -> dict:
        cfg = self.config
        return {
            "version": tradingagents.__version__,
            "llm_provider": cfg.get("llm_provider"),
            "deep_think_provider": tier_provider(cfg, "deep") if cfg.get("llm_provider") else None,
            "deep_think_llm": cfg.get("deep_think_llm"),
            "quick_think_provider": tier_provider(cfg, "quick")
            if cfg.get("llm_provider")
            else None,
            "quick_think_llm": cfg.get("quick_think_llm"),
            "analysts": list(self.selected_analysts),
            "max_debate_rounds": cfg.get("max_debate_rounds"),
            "max_risk_discuss_rounds": cfg.get("max_risk_discuss_rounds"),
            "output_language": cfg.get("output_language"),
            "data_vendors": dict(cfg.get("data_vendors") or {}),
            "tool_vendors": dict(cfg.get("tool_vendors") or {}),
        }

    def save_reports(self, final_state, ticker, save_path=None, html=True) -> Path:
        created_at = datetime.now(UTC)
        if save_path is None:
            save_path = self.default_report_path(ticker)
        save_path = Path(save_path)
        config = getattr(self, "config", {})
        metadata = None
        prior = None
        measurement_prior = None
        saved_prior_date = None
        if final_state.get("asset_type") == "crypto":
            snapshot, _ = run_facts(final_state)
            metadata = ReportRunMetadata(
                schema_version=1,
                ticker=ticker,
                trade_date=snapshot.trade_date,
                created_at=created_at,
                snapshot=snapshot,
            )
            if config.get("results_dir") is not None:
                reports_dir = Path(config["results_dir"]) / "reports"
                current_watch = (
                    WatchSnapshot.model_validate_json(final_state["crypto_futures_watch_evidence"])
                    if final_state.get("crypto_futures_watch_evidence")
                    else None
                )
                prior = latest_saved_run(
                    reports_dir,
                    save_path,
                    metadata,
                    current_watch,
                )
                measurement_prior = (
                    prior.metadata
                    if prior is not None and prior.metadata.trade_date == metadata.trade_date
                    else latest_prior_run(reports_dir, save_path, metadata)
                )
                if prior is not None and prior.metadata.trade_date == metadata.trade_date:
                    saved_prior_date = latest_saved_prior_date(
                        reports_dir, save_path, metadata, current_watch
                    )
        # An incomplete rewrite must not leave an old completion marker discoverable.
        (save_path / "evidence" / "report_run.json").unlink(missing_ok=True)
        result = write_report_tree(
            final_state,
            ticker,
            save_path,
            settings=self.run_settings(),
            html=html,
            report_context=report_context(
                self.memory_log,
                final_state,
                config.get("forecast_cohort_min_sample", 5),
                prior_run=measurement_prior,
                saved_run=prior.metadata if prior is not None else None,
                saved_outlook=prior.outlook if prior is not None else None,
                prior_watch=prior.watch if prior is not None else None,
                saved_watch_comparable=prior is None or prior.watch is not None,
                saved_prior_date=saved_prior_date,
            )
            if final_state.get("asset_type") == "crypto"
            else None,
        )
        if metadata is not None:
            write_run_metadata(
                save_path,
                ReportRunMetadata(
                    schema_version=metadata.schema_version,
                    ticker=metadata.ticker,
                    trade_date=metadata.trade_date,
                    created_at=metadata.created_at,
                    snapshot=metadata.snapshot,
                    completed_at=datetime.now(UTC),
                ),
            )
        return result

    def default_report_path(self, ticker) -> Path:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        root = Path(self.config["results_dir"]) / "reports"
        return root / f"{safe_ticker_component(ticker)}_{stamp}_{uuid4().hex}"

    def _log_state(self, trade_date, final_state):
        entry = {
            "company_of_interest": final_state["company_of_interest"],
            "trade_date": final_state["trade_date"],
            "market_report": final_state["market_report"],
            "sentiment_report": final_state["sentiment_report"],
            "news_report": final_state["news_report"],
            "fundamentals_report": final_state["fundamentals_report"],
            "crypto_report": final_state.get("crypto_report", ""),
            "investment_debate_state": {
                "bull_history": final_state["investment_debate_state"]["bull_history"],
                "bear_history": final_state["investment_debate_state"]["bear_history"],
                "history": final_state["investment_debate_state"]["history"],
                "current_response": final_state["investment_debate_state"]["current_response"],
            },
            "trader_investment_plan": final_state["trader_investment_plan"],
            "risk_debate_state": {
                "aggressive_history": final_state["risk_debate_state"]["aggressive_history"],
                "conservative_history": final_state["risk_debate_state"]["conservative_history"],
                "neutral_history": final_state["risk_debate_state"]["neutral_history"],
                "history": final_state["risk_debate_state"]["history"],
            },
            "investment_plan": final_state["investment_plan"],
            "final_trade_decision": final_state["final_trade_decision"],
            "final_rating": run_rating(final_state),
            "crypto_relative_evidence": final_state.get("crypto_relative_evidence", ""),
            "relative_bias_7d": final_state.get("relative_bias_7d", ""),
            "run_settings": self.run_settings(),
        }
        safe_ticker = safe_ticker_component(final_state["company_of_interest"])
        directory = Path(self.config["results_dir"]) / safe_ticker / "TradingAgentsStrategy_logs"
        directory.mkdir(parents=True, exist_ok=True)
        log_path = directory / f"full_states_log_{trade_date}.json"
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(entry, f, indent=4, ensure_ascii=False)
