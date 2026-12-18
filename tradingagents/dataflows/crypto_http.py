from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import sleep
from typing import Final

import requests

MAX_RETRY_WAIT_SECONDS: Final = 5.0


def utc_now() -> datetime:
    return datetime.now(UTC)


def _retry_wait(header: str | None, timeout: float) -> float | None:
    if header is None:
        return None
    value = header.strip()
    if value.isascii() and value.isdigit():
        wait = float(value)
    else:
        try:
            retry_at = parsedate_to_datetime(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if retry_at.tzinfo is None:
            return None
        wait = (retry_at - utc_now()).total_seconds()
    if 0 <= wait <= MAX_RETRY_WAIT_SECONDS and wait < timeout:
        return wait
    return None


def get_with_rate_limit_retry(
    session: requests.Session,
    url: str,
    *,
    timeout: float,
    params: Mapping[str, str | int] | None = None,
) -> requests.Response:
    kwargs = {"timeout": timeout, "allow_redirects": False}
    if params is not None:
        kwargs["params"] = params
    response = session.get(url, **kwargs)
    if response.status_code != 429:
        return response
    wait = _retry_wait(response.headers.get("Retry-After"), timeout)
    if wait is None:
        return response
    response.close()
    if wait:
        sleep(wait)
    return session.get(url, **kwargs)
