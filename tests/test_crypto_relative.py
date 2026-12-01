import json
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, localcontext
from urllib.parse import parse_qs, urlsplit

import pytest
import requests
from pydantic import ValidationError

from tradingagents.dataflows.crypto_relative import (
    calculate_relative_baseline,
    collect_relative_prices,
)
from tradingagents.dataflows.crypto_relative_models import (
    RelativeDailyCandle,
    RelativePriceContext,
    RelativePriceRequest,
)

OPEN = 1704067200000
DAY = 86400000
END = OPEN + 60 * DAY - 1
WireValue = str | int | list["WireValue"] | dict[str, "WireValue"]


def row(index: int, price: str = "1") -> list[WireValue]:
    start = OPEN + index * DAY
    return [start, price, price, price, price, "20", start + DAY - 1, "20", 10, "1", "1", "0"]


@pytest.fixture
def relative_wire(monkeypatch: pytest.MonkeyPatch) -> dict[str, WireValue]:
    payloads: dict[str, WireValue] = {
        "/api/v3/time": {"serverTime": END + 5001},
        "/api/v3/klines": [row(i, str(i + 1)) for i in range(61)],
        "/api/v3/ticker/price": {"symbol": "ETHBTC", "price": "0.05123456789"},
    }

    def send(
        session: requests.Session, request: requests.PreparedRequest, **kwargs
    ) -> requests.Response:
        assert session.trust_env is False and session.auth is None
        assert request.method == "GET"
        assert not {"authorization", "x-mbx-apikey"} & {h.lower() for h in request.headers}
        assert kwargs["allow_redirects"] is False
        assert 0 < kwargs["timeout"] <= 60
        url = urlsplit(request.url)
        assert url.scheme == "https" and url.netloc == "data-api.binance.vision"
        query = parse_qs(url.query)
        if url.path != "/api/v3/time":
            assert query.pop("symbol") == ["ETHBTC"]
        if url.path == "/api/v3/klines":
            end = query.pop("endTime", None)
            if end is not None:
                assert end == [str(END)]
            assert query == {"interval": ["1d"], "timeZone": ["0"], "limit": ["365"]}
        payload = payloads[url.path]
        if payload == "timeout":
            raise requests.Timeout("offline")
        response = requests.Response()
        response.status_code = 429 if payload == "rate_limit" else 200
        if payload == "redirect":
            response.status_code = 302
            response.headers["Location"] = "https://example.com/private"
        response.request = request
        response.url = request.url
        response._content = json.dumps(payload).encode()
        response._content_consumed = True
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    return payloads


def test_current_finality_provenance_and_frozen_boundary(relative_wire) -> None:
    result = collect_relative_prices(RelativePriceRequest())

    assert len(result.daily_candles) == 60
    candle = result.daily_candles[-1]
    assert candle.close == Decimal(60)
    assert candle.cutoff == datetime(2024, 3, 1, tzinfo=UTC)
    assert candle.server_time == candle.cutoff + timedelta(seconds=5)
    assert candle.finality_lag_ms == 5000
    assert (candle.symbol, candle.asset, candle.quote_currency) == ("ETHBTC", "ETH", "BTC")
    assert (candle.provider, candle.market, candle.venue) == ("binance", "spot", "Binance Spot")
    assert candle.base_url == candle.source == "https://data-api.binance.vision"
    assert (candle.endpoint, candle.data_source) == ("/api/v3/klines", "Database")
    assert (candle.interval, candle.timezone, candle.finality) == ("1d", "0", "closed")
    assert result.intraday.price == Decimal("0.05123456789")
    assert result.intraday.observed_at is None
    assert result.intraday.finality == "intraday_not_daily_close"
    assert result.intraday.endpoint == "/api/v3/ticker/price"
    assert result.intraday.data_source == "Memory"
    assert candle.retrieved_at.utcoffset() == timedelta(0)
    with pytest.raises(ValidationError):
        candle.close = Decimal(999)


@pytest.mark.parametrize("lag,count", [(0, 59), (4999, 59), (5000, 59), (5001, 60)])
def test_current_strict_lag(relative_wire, lag: int, count: int) -> None:
    relative_wire["/api/v3/time"] = {"serverTime": END + lag}

    result = collect_relative_prices(RelativePriceRequest())

    assert len(result.daily_candles) == count


def test_historical_suffix_mutation_cannot_change_baseline(relative_wire) -> None:
    del relative_wire["/api/v3/time"]
    del relative_wire["/api/v3/ticker/price"]
    request = RelativePriceRequest(analysis_date=date(2024, 2, 29))
    before = calculate_relative_baseline(collect_relative_prices(request))
    relative_wire["/api/v3/klines"] = [
        *[row(i, str(i + 1)) for i in range(60)],
        row(60, "999999"),
        row(61, "0.00001"),
    ]

    after = calculate_relative_baseline(collect_relative_prices(request))

    assert after.signal == before.signal == "ETH_OUTPERFORM"
    assert (after.ema20, after.ema50, after.momentum_7d) == (
        before.ema20,
        before.ema50,
        before.momentum_7d,
    )
    assert len(after.evidence.daily_candles) == 60
    assert after.evidence.intraday is None and after.evidence.intraday_failure is None
    assert after.evidence.semantics == "historical_finalized"
    assert all(
        c.server_time is None and c.finality_lag_ms == 0 for c in after.evidence.daily_candles
    )


@pytest.mark.parametrize(
    "path,payload,kind",
    [
        ("/api/v3/time", {"serverTime": True}, "parse"),
        ("/api/v3/klines", [row(0), row(0)], "parse"),
        ("/api/v3/klines", "redirect", "parse"),
        ("/api/v3/klines", "rate_limit", "http"),
        ("/api/v3/klines", "timeout", "transport"),
        ("/api/v3/ticker/price", {"symbol": "ETHUSDT", "price": "1"}, "parse"),
        ("/api/v3/ticker/price", {"symbol": "ETHBTC", "price": "NaN"}, "parse"),
    ],
)
def test_partial_failures_preserve_other_endpoint(relative_wire, path, payload, kind) -> None:
    relative_wire[path] = payload

    result = collect_relative_prices(RelativePriceRequest())

    if path == "/api/v3/ticker/price":
        assert result.intraday is None and result.intraday_failure.kind == kind
        assert len(result.daily_candles) == 60 and result.daily_failure is None
    else:
        assert result.daily_candles == () and result.daily_failure.kind == kind
        assert result.intraday.price == Decimal("0.05123456789")
        assert calculate_relative_baseline(result).signal == "UNAVAILABLE"


def test_historical_failure_never_calls_current_endpoints(relative_wire) -> None:
    del relative_wire["/api/v3/time"]
    del relative_wire["/api/v3/ticker/price"]
    relative_wire["/api/v3/klines"] = "rate_limit"

    result = collect_relative_prices(RelativePriceRequest(analysis_date=date(2024, 2, 29)))

    assert result.daily_failure.kind == "http" and result.daily_candles == ()
    assert result.intraday is None and result.intraday_failure is None


def evidence(prices: Iterator[Decimal]) -> RelativePriceContext:
    cutoff = datetime(2024, 3, 1, tzinfo=UTC)
    candles = tuple(
        RelativeDailyCandle(
            retrieved_at=cutoff,
            server_time=None,
            analysis_date=date(2024, 2, 29),
            finality_lag_ms=0,
            cutoff=cutoff,
            open_time=datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i),
            close_time=datetime(2024, 1, 2, tzinfo=UTC) + timedelta(days=i, milliseconds=-1),
            open=p,
            high=p,
            low=p,
            close=p,
            volume=Decimal(1),
        )
        for i, p in enumerate(prices)
    )
    return RelativePriceContext(
        analysis_date=date(2024, 2, 29), semantics="historical_finalized", daily_candles=candles
    )


def test_relative_report_sidecar_lifecycle_and_independent_labels(tmp_path):
    from tradingagents.reporting import write_report_tree

    source = evidence(Decimal(i) for i in range(1, 51))
    state = {
        "company_of_interest": "ETHUSD",
        "asset_type": "crypto",
        "trade_date": "2024-02-29",
        "final_rating": "Sell",
        "final_trade_decision": "Sell",
        "relative_bias_7d": "BTC_OUTPERFORM",
        "crypto_relative_evidence": source.model_dump_json(),
    }

    report = write_report_tree(state, "ETHUSD", tmp_path, html=False)

    text = report.read_text(encoding="utf-8")
    assert "Absolute Bias: Sell" in text and "Spot Action: unavailable" in text
    assert "Relative 7-Day Bias: BTC_OUTPERFORM" in text
    assert "Deterministic Baseline: ETH_OUTPERFORM" in text
    path = tmp_path / "evidence" / "crypto_ethbtc_relative.json"
    assert RelativePriceContext.model_validate_json(path.read_text()) == source
    write_report_tree(
        {"company_of_interest": "AAPL", "asset_type": "stock"}, "AAPL", tmp_path, html=False
    )
    assert not path.exists()


@pytest.mark.parametrize(
    "field,value", [("trade_date", "2024-02-28"), ("company_of_interest", "BTCUSD")]
)
def test_relative_report_rejects_wrong_run_date_or_asset(tmp_path, field, value):
    from tradingagents.reporting import write_report_tree

    state = {
        "company_of_interest": "ETHUSD",
        "asset_type": "crypto",
        "trade_date": "2024-02-29",
        "crypto_relative_evidence": evidence(Decimal(i) for i in range(1, 51)).model_dump_json(),
        field: value,
    }
    with pytest.raises(ValueError, match="relative evidence identity/date"):
        write_report_tree(state, state["company_of_interest"], tmp_path, html=False)


@pytest.mark.parametrize(
    "prices,signal",
    [
        (range(1, 51), "ETH_OUTPERFORM"),
        (range(50, 0, -1), "BTC_OUTPERFORM"),
        ([1] * 50, "NEUTRAL"),
        ([1] * 43 + [2] * 6 + [1], "NEUTRAL"),
        (list(range(1, 50)) + [41], "NEUTRAL"),
        (list(range(50, 1, -1)) + [10], "NEUTRAL"),
    ],
)
def test_rule_equality_disagreement_and_sma_seed(prices, signal: str) -> None:
    result = calculate_relative_baseline(evidence(Decimal(p) for p in prices))

    assert result.signal == signal
    assert result.unavailable_reason is None
    if prices == range(1, 51):
        assert result.ema20 == Decimal("40.5")
        assert result.ema50 == Decimal("25.5")
        assert result.momentum_7d == Decimal(50) / Decimal(43) - 1


@pytest.mark.parametrize("missing", [False, True])
def test_49_rows_and_missing_calendar_day_unavailable(missing: bool) -> None:
    source = evidence(Decimal(i) for i in range(1, 52))
    rows = (
        source.daily_candles[:49]
        if not missing
        else source.daily_candles[:20] + source.daily_candles[21:]
    )
    context = RelativePriceContext.model_validate({**source.model_dump(), "daily_candles": rows})

    result = calculate_relative_baseline(context)

    assert result.signal == "UNAVAILABLE"
    assert result.unavailable_reason == (
        "noncontiguous_history" if missing else "insufficient_history"
    )
    assert result.ema20 is None and result.ema50 is None and result.momentum_7d is None


@pytest.mark.parametrize(
    "field,value", [("symbol", "ETHBTCUSDT"), ("close_time", datetime(2024, 3, 1, tzinfo=UTC))]
)
def test_boundary_rejects_wrong_symbol_and_future_candle(field, value) -> None:
    source = evidence(iter([Decimal(1)]))

    with pytest.raises(ValidationError):
        RelativeDailyCandle.model_validate({**source.daily_candles[0].model_dump(), field: value})


def test_decimal_context_does_not_change_baseline() -> None:
    source = evidence(Decimal(i) for i in range(1, 52))
    expected = calculate_relative_baseline(source)
    with localcontext() as context:
        context.prec = 6
        actual = calculate_relative_baseline(source)
    assert actual == expected
