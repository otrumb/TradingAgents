from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import pytest
import requests

from tradingagents.dataflows import crypto_http


def response(status: int, retry_after: str | None = None) -> requests.Response:
    class RawResponse:
        closed = False

        def close(self):
            self.closed = True

    result = requests.Response()
    result.status_code = status
    result.url = "https://example.com/public"
    result.request = requests.Request("GET", result.url).prepare()
    result.raw = RawResponse()
    if retry_after is not None:
        result.headers["Retry-After"] = retry_after
    return result


@pytest.mark.parametrize(
    "retry_after,expected_wait",
    [
        ("0", 0.0),
        ("2", 2.0),
        (format_datetime(datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=3)), 3.0),
    ],
)
def test_get_retries_429_once_after_releasing_response(monkeypatch, retry_after, expected_wait):
    first = response(429, retry_after)
    second = response(200)
    calls = []
    sleeps = []

    class Session:
        def get(self, url, **kwargs):
            calls.append((url, kwargs, first.raw.closed))
            return first if len(calls) == 1 else second

    monkeypatch.setattr(crypto_http, "utc_now", lambda: datetime(2026, 1, 1, tzinfo=UTC))
    monkeypatch.setattr(crypto_http, "sleep", sleeps.append)

    result = crypto_http.get_with_rate_limit_retry(
        Session(), "https://example.com/public", timeout=4, params={"symbol": "BTCUSDT"}
    )

    assert result is second
    assert calls == [
        (
            "https://example.com/public",
            {
                "timeout": 4,
                "allow_redirects": False,
                "params": {"symbol": "BTCUSDT"},
            },
            False,
        ),
        (
            "https://example.com/public",
            {
                "timeout": 4,
                "allow_redirects": False,
                "params": {"symbol": "BTCUSDT"},
            },
            True,
        ),
    ]
    assert sleeps == ([expected_wait] if expected_wait else [])


@pytest.mark.parametrize(
    "status,retry_after",
    [
        (418, "1"),
        (302, "1"),
        (500, "1"),
        (429, None),
        (429, "later"),
        (429, "²"),
        (429, "5.1"),
        (429, "6"),
        (429, "5"),
    ],
)
def test_get_does_not_retry_other_status_or_unbounded_retry_after(monkeypatch, status, retry_after):
    first = response(status, retry_after)
    calls = []

    class Session:
        def get(self, url, **kwargs):
            calls.append((url, kwargs))
            return first

    monkeypatch.setattr(crypto_http, "sleep", lambda seconds: pytest.fail("unexpected sleep"))

    result = crypto_http.get_with_rate_limit_retry(
        Session(), "https://example.com/public", timeout=4
    )

    assert result is first
    assert len(calls) == 1
