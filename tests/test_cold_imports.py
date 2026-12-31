import subprocess
import sys
from pathlib import Path


def test_report_runs_imports_in_a_fresh_process() -> None:
    result = subprocess.run(
        [sys.executable, "-c", "import tradingagents.report_runs"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_spot_modules_import_in_fresh_processes() -> None:
    for module in ("tradingagents.report_spot_risk", "tradingagents.spot_decision"):
        result = subprocess.run(
            [sys.executable, "-c", f"import {module}"],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        assert result.returncode == 0, result.stderr


def test_agents_public_portfolio_manager_factory_is_original_binding() -> None:
    from tradingagents.agents import create_portfolio_manager
    from tradingagents.agents.managers import portfolio_manager

    assert create_portfolio_manager is portfolio_manager.create_portfolio_manager
