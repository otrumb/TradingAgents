from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from tradingagents.agents.schemas import PortfolioRating
from tradingagents.dataflows.crypto_watch_models import WatchCondition, WatchDecision
from tradingagents.relative_run import RelativeBias
from tradingagents.report_delta import (
    FieldDelta,
    ReportSnapshot,
    WatchDetails,
    compare_prior_report,
)
from tradingagents.spot_decision import SpotAction


def test_latest_earlier_trade_date_wins_over_input_order() -> None:
    current = ReportSnapshot(ticker="ETH-USD", trade_date=date(2026, 1, 1), rating="REVIEW")
    history = (
        ReportSnapshot(ticker="ETH-USD", trade_date=date(2025, 12, 31), rating=PortfolioRating.BUY),
        ReportSnapshot(ticker="ETH-USD", trade_date=date(2025, 1, 2), rating=PortfolioRating.SELL),
        ReportSnapshot(ticker="ETH-USD", trade_date=date(2026, 1, 1), rating=PortfolioRating.HOLD),
        ReportSnapshot(ticker="ETH-USD", trade_date=date(2027, 1, 1), rating=PortfolioRating.HOLD),
        ReportSnapshot(
            ticker="BTC-USD", trade_date=date(2025, 12, 31), rating=PortfolioRating.SELL
        ),
    )

    result = compare_prior_report(current, iter(history))

    assert result is not None
    assert (result.ticker, result.previous_date, result.current_date) == (
        "ETH-USD",
        date(2025, 12, 31),
        date(2026, 1, 1),
    )
    assert result.rating == FieldDelta(PortfolioRating.BUY, "REVIEW")


@pytest.mark.parametrize("prior_date", [date(2026, 1, 1), date(2026, 1, 2)])
def test_same_and_future_trade_dates_have_no_prior(prior_date: date) -> None:
    current = ReportSnapshot(ticker="ETH-USD", trade_date=date(2026, 1, 1), rating="REVIEW")
    candidate = ReportSnapshot(ticker="ETH-USD", trade_date=prior_date, rating=PortfolioRating.BUY)

    assert compare_prior_report(current, (candidate,)) is None


@pytest.mark.parametrize("ticker", ["BTC-USD", "ETHUSDT", "eth-usd"])
def test_other_tickers_have_no_prior(ticker: str) -> None:
    current = ReportSnapshot(ticker="ETH-USD", trade_date=date(2026, 1, 1), rating="REVIEW")
    candidate = ReportSnapshot(ticker=ticker, trade_date=date(2025, 12, 31), rating="REVIEW")

    assert compare_prior_report(current, (candidate,)) is None


def test_empty_history_has_no_comparison() -> None:
    current = ReportSnapshot(ticker="ETH-USD", trade_date=date(2026, 1, 1), rating="REVIEW")

    assert compare_prior_report(current, ()) is None


def test_last_supplied_snapshot_breaks_equal_date_ties() -> None:
    current = ReportSnapshot(ticker="ETH-USD", trade_date=date(2026, 1, 1), rating="REVIEW")
    first = ReportSnapshot(
        ticker="ETH-USD", trade_date=date(2025, 12, 31), rating=PortfolioRating.BUY
    )
    last = ReportSnapshot(
        ticker="ETH-USD", trade_date=date(2025, 12, 31), rating=PortfolioRating.SELL
    )

    result = compare_prior_report(current, (first, last))

    assert result is not None
    assert result.rating.previous == PortfolioRating.SELL


def test_all_fields_return_exact_changes_without_changing_spot_action() -> None:
    prior = ReportSnapshot(
        ticker="ETH-USD",
        trade_date=date(2025, 12, 31),
        rating=PortfolioRating.SELL,
        spot_action=SpotAction.NO_TRADE,
        relative_bias=RelativeBias.BTC_OUTPERFORM,
        watch_action="consider_short",
        outlook_leaning="short_leaning",
    )
    current = ReportSnapshot(
        ticker="ETH-USD",
        trade_date=date(2026, 1, 1),
        rating=PortfolioRating.BUY,
        spot_action=SpotAction.NO_TRADE,
        relative_bias=RelativeBias.ETH_OUTPERFORM,
        watch_action="consider_long",
        outlook_leaning="long_leaning",
    )
    before = current.model_dump_json()

    result = compare_prior_report(current, (prior,))

    assert result is not None
    assert result.rating == FieldDelta(PortfolioRating.SELL, PortfolioRating.BUY)
    assert result.spot_action == FieldDelta(SpotAction.NO_TRADE, SpotAction.NO_TRADE)
    assert result.relative_bias == FieldDelta(
        RelativeBias.BTC_OUTPERFORM, RelativeBias.ETH_OUTPERFORM
    )
    assert result.watch_action == FieldDelta("consider_short", "consider_long")
    assert result.outlook_leaning == FieldDelta("short_leaning", "long_leaning")
    assert result.rating.changed
    assert not result.spot_action.changed
    assert current.model_dump_json() == before


@pytest.mark.parametrize("reverse", [False, True])
def test_missing_fields_are_distinct_from_explicit_neutral_states(reverse: bool) -> None:
    missing = ReportSnapshot(ticker="ETH-USD", trade_date=date(2025, 12, 31), rating="REVIEW")
    present = ReportSnapshot(
        ticker="ETH-USD",
        trade_date=date(2026, 1, 1),
        rating="REVIEW",
        spot_action=SpotAction.NO_TRADE,
        relative_bias=RelativeBias.NEUTRAL,
        watch_action="wait",
        outlook_leaning="unavailable",
    )
    prior, current = (present, missing) if reverse else (missing, present)
    prior = prior.model_copy(update={"trade_date": date(2025, 12, 31)})
    current = current.model_copy(update={"trade_date": date(2026, 1, 1)})

    result = compare_prior_report(current, (prior,))

    assert result is not None
    assert not result.rating.changed
    assert result.spot_action == FieldDelta(
        SpotAction.NO_TRADE if reverse else None, None if reverse else SpotAction.NO_TRADE
    )
    assert result.relative_bias.changed
    assert result.watch_action.changed
    assert result.outlook_leaning.changed


def test_unchanged_missing_fields_remain_unchanged() -> None:
    prior = ReportSnapshot(ticker="ETH-USD", trade_date=date(2025, 12, 31), rating="REVIEW")
    current = ReportSnapshot(ticker="ETH-USD", trade_date=date(2026, 1, 1), rating="REVIEW")

    result = compare_prior_report(current, (prior,))

    assert result is not None
    assert result.relative_bias == FieldDelta(None, None)
    assert not result.relative_bias.changed
    assert not result.watch_action.changed
    assert not result.outlook_leaning.changed


def test_json_snapshot_round_trip_preserves_typed_values() -> None:
    result = ReportSnapshot.model_validate_json(
        '{"ticker":"ETH-USD","trade_date":"2025-12-31","rating":"Buy",'
        '"spot_action":"NO TRADE","relative_bias":"REVIEW"}'
    )

    assert result.trade_date == date(2025, 12, 31)
    assert result.rating is PortfolioRating.BUY
    assert result.spot_action is SpotAction.NO_TRADE
    assert result.relative_bias is RelativeBias.REVIEW


@pytest.mark.parametrize(
    "document",
    [
        '{"ticker":"ETH-USD","trade_date":"2025-02-30","rating":"Buy"}',
        '{"ticker":"ETH-USD","trade_date":1767139200,"rating":"Buy"}',
        '{"ticker":"ETH-USD","trade_date":"2025-12-31T00:00:00","rating":"Buy"}',
        '{"ticker":"ETH-USD","trade_date":"2025-12-31","rating":"bullish"}',
        '{"ticker":"ETH-USD","trade_date":"2025-12-31","rating":"Buy","decision":"Buy"}',
    ],
)
def test_invalid_snapshot_documents_fail_at_boundary(document: str) -> None:
    with pytest.raises(ValidationError):
        ReportSnapshot.model_validate_json(document)


def watch_details() -> WatchDetails:
    stamp = datetime(2026, 1, 1, tzinfo=UTC)
    return WatchDetails.from_decision(
        WatchDecision(
            asset="ETH",
            symbol="ETHUSDT",
            as_of=stamp,
            cutoff=stamp,
            observable_at=stamp,
            bias="long",
            setup="neutral",
            trigger="short",
            reasons=("missing_setup",),
            latest_closes=(Decimal("3100"), Decimal("3101"), Decimal("3102")),
            latest_close_times=(stamp, stamp, stamp),
            statuses=("ok", "ok", "ok"),
            conditions=tuple(
                WatchCondition(
                    interval=interval,
                    name=name,
                    observed=Decimal("3102.0000000000000001"),
                    comparison=">",
                    threshold=Decimal("3103"),
                    met=False,
                    as_of=stamp,
                )
                for interval, name in (("1h", "breakout"), ("4h", "trend"), ("1d", "trend"))
            ),
        )
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("signal", "long"),
        ("latest_close", Decimal("3102.0000000000000001")),
        ("latest_close_time", datetime(2026, 1, 1, tzinfo=UTC) + timedelta(microseconds=1)),
        ("status", "stale"),
    ],
)
def test_wait_still_compares_timeframe_facts_exactly(
    field: str, value: str | Decimal | datetime
) -> None:
    details = watch_details()
    changed = details.timeframes[2].model_dump() | {field: value}
    current_details = WatchDetails(
        timeframes=(
            changed,
            details.timeframes[1].model_dump() | {"signal": "long"},
            details.timeframes[0],
        ),
        conditions=details.conditions,
    )
    prior = ReportSnapshot(
        ticker="ETH-USD",
        trade_date=date(2026, 1, 1),
        rating="Hold",
        watch_action="wait",
        watch_details=details,
    )
    current = prior.model_copy(
        update={"trade_date": date(2026, 1, 2), "watch_details": current_details}
    )

    result = compare_prior_report(current, (prior,))

    assert result is not None and result.watch_details is not None
    assert not result.watch_action.changed
    assert [item.interval for item in result.watch_details.timeframes] == ["1d", "4h", "1h"]
    assert [item.changed for item in result.watch_details.timeframes] == [False, True, True]
    assert result.watch_details.timeframes[2].previous == details.timeframes[2]
    assert result.watch_details.timeframes[2].current == current_details.timeframes[2]


@pytest.mark.parametrize(
    "field,value",
    [
        ("observed", Decimal("3102.0000000000000002")),
        ("threshold", Decimal("3103.0000000000000001")),
        ("comparison", ">="),
        ("met", True),
        ("as_of", datetime(2026, 1, 1, tzinfo=UTC) + timedelta(microseconds=1)),
    ],
)
def test_wait_compares_conditions_by_interval_and_name_with_additions_and_removals(
    field: str, value: str | Decimal | datetime | bool
) -> None:
    details = watch_details()
    changed = details.conditions[1].model_dump() | {field: value}
    added = details.conditions[2].model_dump() | {"name": "support"}
    current_details = WatchDetails(
        timeframes=details.timeframes, conditions=(added, changed, details.conditions[0])
    )
    prior = ReportSnapshot(
        ticker="ETH-USD",
        trade_date=date(2026, 1, 1),
        rating="Hold",
        watch_action="wait",
        watch_details=details,
    )
    current = prior.model_copy(
        update={"trade_date": date(2026, 1, 2), "watch_details": current_details}
    )

    result = compare_prior_report(current, (prior,))

    assert result is not None and result.watch_details is not None
    assert not result.watch_action.changed
    facts = result.watch_details.conditions
    assert [(item.interval, item.name) for item in facts] == [
        ("1d", "trend"),
        ("4h", "trend"),
        ("1h", "breakout"),
        ("1h", "support"),
    ]
    assert [item.changed for item in facts] == [False, True, True, True]
    assert facts[1].previous == details.conditions[1]
    assert facts[1].current == current_details.conditions[1]
    assert facts[2].previous == details.conditions[2] and facts[2].current is None
    assert facts[3].previous is None and facts[3].current == current_details.conditions[2]


@pytest.mark.parametrize("reverse", [False, True])
def test_legacy_watch_details_remain_unavailable_in_both_directions(reverse: bool) -> None:
    legacy = ReportSnapshot.model_validate_json(
        '{"ticker":"ETH-USD","trade_date":"2026-01-01","rating":"Hold","watch_action":"wait"}'
    )
    detailed = legacy.model_copy(update={"watch_details": watch_details()})
    prior, current = (detailed, legacy) if reverse else (legacy, detailed)
    current = current.model_copy(update={"trade_date": date(2026, 1, 2)})

    result = compare_prior_report(current, (prior,))

    assert legacy.watch_details is None
    assert result is not None and result.watch_details is None
    assert not result.watch_action.changed
    assert ReportSnapshot.model_validate_json(detailed.model_dump_json()) == detailed
