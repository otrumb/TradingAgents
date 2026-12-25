import json
import re
import runpy
import socket
import sys
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Final, Literal
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from tests.crypto_watch_fixtures import CUTOFF, MS, wire_rows
from tradingagents.dataflows.crypto_models import Asset
from tradingagents.dataflows.crypto_watch_models import EPOCH

PRIVATE_PAYLOAD: Final = "private upstream response"
Scenario = Literal[
    "healthy",
    "aligned",
    "series",
    "clock",
    "history",
    "no_neckline",
    "stale",
    "quiet",
    "gap",
    "pending",
]


@pytest.fixture(autouse=True)
def isolated_watch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.chdir(tmp_path)
    for name in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(name, str(tmp_path))
    for module in (
        "cli.main",
        "tradingagents.graph",
        "tradingagents.llm_clients",
        "tradingagents.forecast_journal",
        "tradingagents.portfolio",
        "tradingagents.portfolio_runtime",
        "tradingagents.reporting",
        "tradingagents.report_runs",
        "tradingagents.dataflows.crypto_spot",
        "tradingagents.dataflows.crypto_pattern_runtime",
        "langgraph",
        "langchain_openai",
    ):
        monkeypatch.setitem(sys.modules, module, None)

    def reject_connection(_socket: socket.socket, _address: tuple[str, int]) -> None:
        pytest.fail("Futures Watch attempted live network access")

    monkeypatch.setattr(socket.socket, "connect", reject_connection)
    yield
    assert not list(tmp_path.iterdir())


def _add_neckline(rows: list[list[str | int]], level: int) -> None:
    rows[4][3] = "194"
    rows[8][2] = str(level)
    rows[12][3] = "195"
    rows[16][2] = str(level + 2)
    rows[16][4] = str(level + 1)
    rows[20][2] = str(level + 1)
    rows[21][2] = str(level + 2)
    rows[21][4] = str(level + 1)
    rows[22][2] = str(level)
    rows[23][2] = "450"


@pytest.mark.parametrize(
    "case",
    [
        ("BTC", "healthy", 0, ()),
        ("BTC", "healthy", 0, ("--lang", "vi")),
        ("ETH", "aligned", 0, ("--lang", "en", "--details")),
        ("ETH", "aligned", 0, ("--lang", "vi", "--details")),
        ("SOL", "series", 1, ()),
        ("BTC", "clock", 1, ()),
        ("BTC", "history", 1, ()),
        ("BTC", "no_neckline", 0, ()),
        ("BTC", "no_neckline", 0, ("--lang", "vi")),
        ("BTC", "stale", 1, ()),
        ("BTC", "quiet", 0, ()),
        ("BTC", "gap", 0, ()),
        ("BTC", "pending", 0, ()),
    ],
)
def test_module_distinguishes_healthy_watch_from_degraded_data(
    case: tuple[Asset, Scenario, int, tuple[str, ...]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    asset, scenario, exit_code, options = case
    initial = CUTOFF + timedelta(seconds=5)
    observed = initial + timedelta(seconds=2)
    calls: list[str] = []

    def send(
        session: requests.Session, request: requests.PreparedRequest, **kwargs: bool | float
    ) -> requests.Response:
        assert not session.trust_env and not kwargs["allow_redirects"]
        assert request.method == "GET" and request.url is not None
        url = urlsplit(request.url)
        assert (url.scheme, url.netloc) == ("https", "fapi.binance.com")
        payload: dict[str, int] | list[list[str | int]] | str
        if url.path == "/fapi/v1/time":
            assert not url.query
            stamp = observed if calls else initial
            payload = (
                PRIVATE_PAYLOAD
                if calls and scenario == "clock"
                else {"serverTime": (stamp - EPOCH) // MS}
            )
            calls.append("clock")
        else:
            assert url.path == "/fapi/v1/klines"
            query = parse_qs(url.query)
            (interval,) = query["interval"]
            assert query == {
                "symbol": [f"{asset}USDT"],
                "interval": [interval],
                "limit": ["337"],
                "endTime": [str((CUTOFF - EPOCH) // MS - 1)],
            }
            calls.append(interval)
            rows = wire_rows(interval, direction=1 if scenario == "aligned" else 0)
            if scenario == "healthy" and interval in ("4h", "1h"):
                _add_neckline(rows, 210 if interval == "1h" else 220)
            if scenario in ("quiet", "gap", "pending") and interval == "1h":
                _add_neckline(rows, 210)
                if scenario == "quiet":
                    for row in rows[-4:]:
                        row[1:5] = ["230", "231", "229", "230"]
                if scenario == "gap":
                    rows.pop()
                if scenario == "pending":
                    for row in rows[16:-1]:
                        row[1:5] = ["200", "201", "199", "200"]
                    rows[-1][1:5] = ["200", "212", "199", "211"]
            if scenario in ("no_neckline", "stale") and interval in ("4h", "1h"):
                for row in rows:
                    row[1:5] = ["99", "100.48", "98", "99"]
                if interval == "1h":
                    rows[-3][4] = "100.46"
                    rows[-1][4] = "100.47"
                    rows[-1][2] = "101"
                    if scenario == "stale":
                        rows = rows[:-2]
            if interval == "4h" and scenario == "series":
                payload = PRIVATE_PAYLOAD
            else:
                payload = rows[-1:] if interval == "1d" and scenario == "history" else rows
        response = requests.Response()
        response.status_code = 200
        response.request = request
        response._content = json.dumps(payload).encode()
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    monkeypatch.setattr(sys, "argv", ["cli.futures_watch", asset, *options])
    with pytest.raises(SystemExit) as result:
        runpy.run_module("cli.futures_watch", run_name="__main__", alter_sys=True)

    assert result.value.code == exit_code
    assert calls == ["clock", "1d", "4h", "1h", "clock"]
    out, err = capsys.readouterr()
    assert not err
    vi = "vi" in options
    assert "Binance USD-M perpetual" in out
    assert f"{'Mã' if vi else 'Symbol'}: {asset}USDT" in out
    assert "https://fapi.binance.com/fapi/v1/klines" in out
    assert ("Thẩm quyền:" if vi else "Authority:") in out
    assert ("Chất lượng dữ liệu:" if vi else "Data quality:") in out
    assert re.search(rf"{'Thời gian chạy' if vi else 'Elapsed'}: \d+\.\d{{3}} s", out)
    assert PRIVATE_PAYLOAD not in out
    details = "--details" in options
    action = ("Cân nhắc Long" if vi else "Consider Long") if scenario == "aligned" else "WAIT"
    assert f"{'Quyết định' if vi else 'Decision'}: {action}" in out
    assert ("1h long:close_above_prior_20_high:" in out) == details
    assert ("pending_entry" in out) == details
    assert f"cutoff={CUTOFF.isoformat()}" in out if details else "cutoff=" not in out
    assert (
        f"observable_at={observed.isoformat()}" in out if details else "observable_at=" not in out
    )
    assert ((CUTOFF - MS).isoformat() in out) == details
    if scenario not in ("stale", "gap", "clock"):
        assert ("2024-05-01 07:00" if vi else "2024-05-01 00:00") in out
    assert ("ICT (UTC+7)" if vi else "UTC") in out
    close = "Giá đóng nến 1h đã chốt" if vi else "Finalized 1h close"
    reaction = "Phản ứng gần đây" if vi else "Recent reactions"
    if scenario == "healthy":
        assert re.search(r"4h Long: [0-3]/3 \| 4h Short: [0-3]/3", out)
        assert "Long > 212 (5.66%); Short < 194 (3.09%)" in out
        assert "210 USDT" in out and "220 USDT" not in out
        assert "4.76%" in out
        expected = (
            ("2 lần bị từ chối", "1 lần cắt lên", "1 lần chạm đúng mốc")
            if vi
            else ("2 rejections", "1 cross up", "1 exact touch")
        )
        line = next(line for line in out.splitlines() if line.startswith(f"- {reaction}"))
        assert line.rsplit("): ", 1)[1].removesuffix(".").split("; ") == list(expected)
        assert (
            "2024-05-01 04:00–2024-05-01 07:00 ICT (UTC+7)"
            if vi
            else "2024-04-30 21:00–2024-05-01 00:00 UTC"
        ) in line
    if scenario in ("healthy", "no_neckline"):
        assert ("Lý do chờ: chưa có xu hướng 1d" if vi else "Wait reason: no 1d bias") in out
    if scenario in ("aligned", "no_neckline"):
        assert "210 USDT" not in out
        assert reaction not in out
    if scenario == "no_neckline":
        assert f"{close}: 100.47 USDT" in out
        assert "Long > 100.48 (<0.01%)" in out
        assert ("không có trong lịch sử hợp lệ" if vi else "none in eligible history") in out
    if scenario == "stale":
        assert f"{close}: unavailable" in out
        assert "1h stale data" in out and "100.46" not in out and "99 USDT" not in out
    coverage = {
        "quiet": "0 events observed",
        "gap": "data unavailable (gap or missing bars)",
        "pending": "waiting for the first finalized 1h bar after confirmation",
    }
    if scenario in coverage:
        line = next(line for line in out.splitlines() if line.startswith(f"- {reaction}"))
        assert line.rsplit(": ", 1)[1] == coverage[scenario] + "."
    if scenario == "clock":
        assert "Source failure (exchange clock): parse" in out
        assert out.count("Source failure") == 1
    elif scenario == "series":
        assert "Source failure (4h): parse" in out
    elif not vi:
        assert "Source failure" not in out
    if scenario == "history":
        assert "Wait reason: insufficient history" in out


@pytest.mark.parametrize("arguments", [(), ("DOGE",), ("BTC", "ETH"), ("BTC", "--lang", "fr")])
def test_module_rejects_bad_invocation(
    arguments: tuple[str, ...], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["cli.futures_watch", *arguments])
    with pytest.raises(SystemExit) as result:
        runpy.run_module("cli.futures_watch", run_name="__main__", alter_sys=True)

    assert result.value.code == 2
    out, err = capsys.readouterr()
    assert not out
    assert "python -m cli.futures_watch" in err
    if "--lang" in arguments:
        assert '"en"' in err or "'en'" in err
        assert '"vi"' in err or "'vi'" in err


def test_module_help_lists_summary_options(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["cli.futures_watch", "--help"])
    with pytest.raises(SystemExit) as result:
        runpy.run_module("cli.futures_watch", run_name="__main__", alter_sys=True)

    assert result.value.code == 0
    out, err = capsys.readouterr()
    assert not err
    assert "--lang" in out and "--details" in out and "en|vi" in out
