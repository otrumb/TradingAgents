import hashlib
import json
import logging
from contextlib import contextmanager

from .checkpointer import checkpoint_step, get_checkpointer, thread_id

logger = logging.getLogger(__name__)
_NOT_IN_SIGNATURE = frozenset(
    {"results_dir", "data_cache_dir", "memory_log_path", "checkpoint_enabled", "llm_max_retries"}
)


class RunCheckpoint:
    def _run_signature(self, asset_type: str, portfolio=None) -> str:
        settings = {k: v for k, v in self.config.items() if k not in _NOT_IN_SIGNATURE}
        digest = hashlib.sha256(
            json.dumps(settings, sort_keys=True, default=str).encode()
        ).hexdigest()[:12]
        return "|".join(
            [
                "analysts=" + ",".join(self.selected_analysts),
                f"debate={self.config['max_debate_rounds']}",
                f"risk={self.config['max_risk_discuss_rounds']}",
                f"asset={asset_type}",
                f"portfolio={portfolio.fingerprint() if portfolio is not None else 'none'}",
                "analysts=parallel",
                "memory=parallel",
                "spot=run-start-dated",
                "relative=ethbtc-run-start-v1",
                "futures-outlook=post-pm-v1",
                "patterns=classic-v4",
                f"settings={digest}",
            ]
        )

    def begin_checkpoint(
        self, company_name, trade_date, asset_type: str = "stock", portfolio=None
    ) -> str | None:
        self._resuming = False
        if not self.config.get("checkpoint_enabled"):
            return None
        signature = self._run_signature(asset_type, portfolio)
        self._checkpointer_ctx = get_checkpointer(self.config["data_cache_dir"], company_name)
        saver = self._checkpointer_ctx.__enter__()
        self.graph = self.workflow.compile(checkpointer=saver)
        step = checkpoint_step(
            self.config["data_cache_dir"], company_name, str(trade_date), signature
        )
        self._resuming = step is not None
        if step is not None:
            logger.info("Resuming from step %d for %s on %s", step, company_name, trade_date)
        else:
            logger.info("Starting fresh for %s on %s", company_name, trade_date)
        return thread_id(company_name, str(trade_date), signature)

    def checkpoint_input(self, init_state):
        return None if self._resuming else init_state

    def end_checkpoint(self):
        if self._checkpointer_ctx is not None:
            self._checkpointer_ctx.__exit__(None, None, None)
            self._checkpointer_ctx = None
            self.graph = self.workflow.compile()
        self._resuming = False

    @contextmanager
    def checkpoint_scope(self, company_name, trade_date, asset_type: str = "stock", portfolio=None):
        try:
            yield self.begin_checkpoint(company_name, trade_date, asset_type, portfolio)
        finally:
            self.end_checkpoint()
