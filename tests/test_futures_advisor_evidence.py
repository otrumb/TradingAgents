import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from tests.test_futures_outlook import RetryModel, payload, snapshot
from tests.test_futures_outlook_lifecycle import initial_state
from tradingagents.agents.futures_outlook import create_futures_outlook
from tradingagents.dataflows.crypto_derivatives_models import (
    DerivativesHistory,
    InterestObservation,
)
from tradingagents.dataflows.crypto_live_models import LiveCryptoContext, LiveSourceSnapshot
from tradingagents.dataflows.crypto_models import Metric, SourceFailure
from tradingagents.dataflows.crypto_relative_models import RelativeDailyCandle, RelativePriceContext
from tradingagents.dataflows.crypto_watch_evaluator import evaluate_watch
from tradingagents.dataflows.crypto_watch_models import WATCH_SAFETY_LAG, WatchSeries, WatchSnapshot
from tradingagents.dataflows.futures_outlook_models import (
    FuturesReferenceOutlook,
    prepare_outlook_input,
)

STAMP = datetime(2024, 5, 1, 0, 1, tzinfo=UTC)


def _live_watch() -> WatchSnapshot:
    return WatchSnapshot(
        asset="BTC",
        symbol="BTCUSDT",
        cutoff=STAMP - WATCH_SAFETY_LAG,
        as_of=None,
        observable_at=STAMP,
        server_time=STAMP,
        series=snapshot().series,
    )


def _positioning(collected: datetime, *, observed: datetime, symbol: str = "BTCUSDT") -> str:
    rows = []
    for path, spec in (
        (
            "/fapi/v1/premiumIndex",
            (
                ("last_funding_rate", "0.0003", "fraction per funding interval"),
                ("mark_price", "102", "USDT"),
                ("index_price", "100", "USDT"),
            ),
        ),
        ("/fapi/v1/openInterest", (("open_interest", "55", "base asset"),)),
        (
            "/futures/data/globalLongShortAccountRatio",
            (("long_short_account_ratio", "1.2", "ratio"),),
        ),
    ):
        rows.append(
            LiveSourceSnapshot(
                source="binance",
                venue="Binance USD-M Futures",
                endpoint=f"https://fapi.binance.com{path}"
                + ("?symbol=BTCUSDT" if path == "/fapi/v1/premiumIndex" else ""),
                fetched_at=collected,
                observed_at=observed,
                resolution="instant",
                coverage="BTCUSDT",
                metrics=tuple(
                    Metric(
                        name=name,
                        value=Decimal(value),
                        unit=unit,
                        observed_at=observed,
                        resolution="instant",
                        coverage=symbol,
                    )
                    for name, value, unit in spec
                ),
                unknowns=("UNTRUSTED_DATA",),
            )
        )
    return LiveCryptoContext(asset="BTC", snapshots=tuple(rows)).model_dump_json()


def test_post_watch_model_receives_timestamped_context_and_exact_watch_citations() -> None:
    source = _live_watch()
    watch = evaluate_watch(source)
    state = initial_state("BTCUSDT")
    state["trade_date"] = STAMP.date().isoformat()
    state["crypto_futures_watch_evidence"] = source.model_dump_json()
    state["crypto_futures_watch_data"] = watch.model_dump_json()
    collected = STAMP + timedelta(minutes=2)
    observed = collected + timedelta(milliseconds=461)
    verified = collected + timedelta(milliseconds=1071)
    positioning = LiveCryptoContext.model_validate_json(_positioning(collected, observed=collected))
    premium, *other_rows = positioning.snapshots
    premium = premium.model_copy(
        update={
            "observed_at": observed,
            "premium_index_server_time": verified,
            "metrics": tuple(
                metric.model_copy(update={"observed_at": observed}) for metric in premium.metrics
            ),
        }
    )
    state["crypto_context_data"] = LiveCryptoContext(
        asset="BTC", snapshots=(premium, *other_rows)
    ).model_dump_json()
    state["crypto_derivatives_data"] = DerivativesHistory(
        symbol="BTCUSDT",
        retrieved_at=collected,
        features=(),
        interest=tuple(
            InterestObservation(
                symbol="BTCUSDT",
                observed_at=STAMP - timedelta(hours=age),
                contracts=Decimal(contracts),
                notional_usdt=Decimal(200),
            )
            for age, contracts in ((1, 10), (0, 11))
        ),
    ).model_dump_json()
    state["crypto_relative_evidence"] = RelativePriceContext(
        daily_candles=(
            RelativeDailyCandle(
                open_time=datetime(2024, 4, 30, tzinfo=UTC),
                close_time=datetime(2024, 5, 1, tzinfo=UTC) - timedelta(milliseconds=1),
                server_time=STAMP,
                retrieved_at=STAMP,
                cutoff=STAMP - WATCH_SAFETY_LAG,
                open=Decimal("0.05"),
                close=Decimal("0.051"),
                high=Decimal("0.052"),
                low=Decimal("0.048"),
                volume=Decimal(10),
            ),
        ),
        intraday_failure=SourceFailure(kind="unavailable", detail="no ticker"),
    ).model_dump_json()
    state["news_report"] = "UNTRUSTED_DATA"
    reply = payload(source, "balanced")
    reply["horizons"] = {
        "near_1_4h": "Range until a closed breakout.",
        "session_4_24h": None,
        "swing_1_7d": None,
    }
    model = RetryModel([reply])

    result = create_futures_outlook(model)(state).outlook

    assert result is not None and result.horizons is not None
    assert (result.status, result.watch_action, result.review_point, model.calls) == (
        "available",
        "wait",
        "next_1h_close",
        1,
    )
    evidence = json.loads(model.prompt.rsplit("\n", 1)[1])
    assert evidence["conditions"] == [
        condition.model_dump(mode="json") for condition in watch.conditions
    ]
    context = evidence["context"]
    reference = context["price_reference"]
    assert (reference["source"], Decimal(reference["value_usdt"])) == ("binance_usdm_mark", 102)
    assert datetime.fromisoformat(reference["observed_at"]) == observed
    assert datetime.fromisoformat(reference["premium_index_server_time"]) == verified
    rows = {row["name"]: row for row in context["binance_usdm_context"]}
    assert {name: Decimal(row["value"]) for name, row in rows.items()} == {
        "last_funding_rate": Decimal("0.0003"),
        "mark_price": Decimal(102),
        "index_price": Decimal(100),
        "mark_index_basis_pct": Decimal(2),
        "open_interest": Decimal(55),
        "long_short_account_ratio": Decimal("1.2"),
        "oi_delta_1h_percent": Decimal(10),
    }
    for name in ("mark_price", "index_price", "last_funding_rate", "mark_index_basis_pct"):
        assert datetime.fromisoformat(rows[name]["observed_at"]) == observed
        assert datetime.fromisoformat(rows[name]["collected_at"]) == collected
        assert datetime.fromisoformat(rows[name]["premium_index_server_time"]) == verified
    assert "premium_index_server_time" not in rows["open_interest"]
    assert Decimal(context["ethbtc_spot_context"][0]["value"]) == 2
    hourly = next(row for row in context["closed_perpetual_bars"] if row["interval"] == "1h")
    assert (
        Decimal(hourly["close"]),
        Decimal(hourly["range_over_close_pct"]),
        Decimal(hourly["volume"]),
    ) == (200, 1, 20)
    assert "UNTRUSTED_DATA" not in model.prompt


@pytest.mark.parametrize(
    "case", ["cross_symbol", "stale", "future", "old_run", "historical", "unavailable"]
)
def test_incompatible_positioning_leaves_closed_evidence_intact(case: str) -> None:
    source = snapshot() if case == "historical" else _live_watch()
    collected = STAMP - timedelta(hours=1) if case == "old_run" else STAMP
    offset = {"stale": -20, "future": 1}.get(case, 0)
    raw = (
        "{"
        if case == "unavailable"
        else _positioning(
            collected,
            observed=collected + timedelta(minutes=offset),
            symbol="ETHUSDT" if case == "cross_symbol" else "BTCUSDT",
        )
    )

    evidence = prepare_outlook_input(source, evaluate_watch(source), {"crypto_context_data": raw})

    assert evidence.context.binance_usdm_context == ()
    assert [bar.interval for bar in evidence.context.closed_perpetual_bars] == ["1d", "4h", "1h"]
    reference = evidence.context.price_reference
    assert reference is not None
    assert (reference.source, reference.value_usdt, reference.observed_at) == (
        "binance_usdm_closed_bar",
        Decimal(200),
        source.series[-1].candles[-1].close_time,
    )


def test_price_reference_is_explicitly_null_without_mark_or_closed_bars() -> None:
    original = snapshot()
    source = WatchSnapshot.model_validate(
        {
            **original.model_dump(),
            "series": tuple(WatchSeries(interval=s.interval) for s in original.series),
        }
    )

    evidence = prepare_outlook_input(source, evaluate_watch(source))

    assert evidence.context.model_dump()["price_reference"] is None


@pytest.mark.parametrize("text", [" ", "x" * 241])
def test_horizon_text_is_bounded(text: str) -> None:
    reply = payload(snapshot())
    reply["horizons"] = {"near_1_4h": text, "session_4_24h": None, "swing_1_7d": None}

    with pytest.raises(ValueError, match="horizons.near_1_4h"):
        FuturesReferenceOutlook.model_validate(reply)


def test_persisted_outlook_without_optional_blocks_still_loads() -> None:
    reply = payload(snapshot())
    del reply["horizons"]
    del reply["opportunity"]

    outlook = FuturesReferenceOutlook.model_validate_json(json.dumps(reply))

    assert (outlook.horizons, outlook.opportunity, outlook.status) == (None, None, "available")


@pytest.mark.parametrize(
    ("quality", "priority", "rationale"),
    [
        ("certain", "long", "Strength has room, but the range is tight."),
        ("uncertain", "short", "Location is unclear and momentum conflicts."),
        ("conditional", "long", "Room to rise to 210 with fifty percent confidence."),
        ("conditional", "long", "Mở lệnh ngay khi giá hồi."),
        ("conditional", "neither", " "),
    ],
)
def test_invalid_opportunity_does_not_invalidate_outlook(
    quality: str, priority: str, rationale: str
) -> None:
    reply = payload(snapshot())
    reply["opportunity"] = {"quality": quality, "priority": priority, "rationale": rationale}

    outlook = FuturesReferenceOutlook.model_validate(reply)

    assert (outlook.status, outlook.opportunity) == ("available", None)
