from unittest.mock import MagicMock

import pytest

from tradingagents.agents.analysts import sentiment_analyst as sentiment
from tradingagents.agents.schemas import SentimentBand, SentimentReport

NEWS = "## NVDA News, from 2026-01-08 to 2026-01-15:\n\nNvidia raises guidance"
ST = "Bullish: 1 (100%) · Bearish: 0 (0%) · Unlabeled: 0 · Total: 1 most-recent messages\n\n[2026-01-15 · @user · Bullish] Buying NVDA"
RD = "r/stocks — 1 recent posts mentioning NVDA:\n  [2026-01-15] Margins improving\n    body excerpt: Demand supports margins"
STATE = {
    "company_of_interest": "NVDA",
    "trade_date": "2026-01-15",
    "messages": [],
    "asset_type": "stock",
}


def run_analyst(
    monkeypatch: pytest.MonkeyPatch, sources: tuple[str, str, str], *, structured: bool = True
):
    news, stocktwits, reddit = sources
    monkeypatch.setattr(sentiment.get_news, "func", lambda *a, **k: news)
    monkeypatch.setattr(sentiment, "fetch_stocktwits_messages", lambda *a, **k: stocktwits)
    monkeypatch.setattr(sentiment, "fetch_reddit_posts", lambda *a, **k: reddit)
    monkeypatch.setattr(sentiment, "jev_screen", lambda ticker: None)
    llm = MagicMock()
    if structured:
        llm.with_structured_output.return_value.invoke.return_value = SentimentReport(
            overall_band=SentimentBand.BULLISH,
            overall_score=8.0,
            confidence="high",
            narrative="Demand supports bullish sentiment.",
        )
    else:
        llm.with_structured_output.side_effect = NotImplementedError
        llm.invoke.return_value.content = "**Overall Sentiment:** **Bullish** (Score: 8.0/10)\n**Confidence:** High\n\nDemand supports bullish sentiment."
    return sentiment.create_sentiment_analyst(llm)(STATE), llm


def test_repeated_news_and_single_author_do_not_inflate_full_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    article = "### Guidance (source: Wire)\nRaised outlook\nLink: https://example.org/a\n\n"
    news = article * 4 + article.replace("Raised", "Cut")
    result, llm = run_analyst(
        monkeypatch, (news, ST + "\n[2026-01-15 · @User · Bullish] Again", RD)
    )
    invoke = llm.with_structured_output.return_value.invoke
    invoke.assert_called_once()
    llm.invoke.assert_not_called()
    prompt = invoke.call_args.args[0][0].content
    assert prompt.count("Raised outlook") == 1 and "Cut outlook" in prompt
    assert "2/2" in prompt and "Reddit posts: 1" in prompt
    assert "**Confidence:** Low" in result["sentiment_report"]


def test_header_only_is_not_news(monkeypatch: pytest.MonkeyPatch) -> None:
    result, llm = run_analyst(
        monkeypatch, ("## NVDA News, from 2026-01-08 to 2026-01-15:\n\n", "", "")
    )
    assert "**Scope:** unavailable" in result["sentiment_report"]
    llm.with_structured_output.return_value.invoke.assert_not_called()


@pytest.mark.parametrize("structured", [True, False])
def test_news_only_has_low_confidence_and_no_retail_vote(monkeypatch, structured):
    sources = (
        NEWS,
        "<stocktwits unavailable: HTTPError>",
        "<Reddit unavailable: fetch failed (r/stocks); this is not an absence of discussion>",
    )
    result, _ = run_analyst(monkeypatch, sources, structured=structured)
    report = result["sentiment_report"]
    assert "**Scope:** news-only" in report
    assert "**Confidence:** Low" in report
    assert "**Confidence:** High" not in report
    assert "**Retail vote:** unavailable" in report
    assert all(source in report for source in sources)
    assert result["messages"][0].content == report


@pytest.mark.parametrize(
    "sources,available",
    [
        ((NEWS, ST, "<Reddit unavailable: fetch failed>"), "news, StockTwits"),
        (
            (
                "No news found for NVDA between 2026-01-08 and 2026-01-15",
                "<stocktwits unavailable: HTTPError>",
                RD,
            ),
            "Reddit",
        ),
        (
            (
                NEWS,
                "<none of the 3 StockTwits messages is about $NVDA>",
                "r/wallstreetbets: <no posts found mentioning NVDA>\n\n" + RD,
            ),
            "news, Reddit",
        ),
        (
            (
                NEWS,
                "<Jev screening unavailable (timeout); posts are unscreened>\n\n" + ST,
                "<Reddit unavailable: fetch failed>",
            ),
            "news, StockTwits",
        ),
    ],
)
def test_partial_coverage_preserves_available_sources(monkeypatch, sources, available):
    result, _ = run_analyst(monkeypatch, sources)
    report = result["sentiment_report"]
    assert "**Scope:** partial-social" in report
    assert f"**Available sources:** {available}" in report
    assert "**Confidence:** Low" in report
    assert "Score: 8.0/10" in report
    assert all(source in report for source in sources)


@pytest.mark.parametrize(
    "sources",
    [
        ("", "", ""),
        (
            "DATA_UNAVAILABLE: no configured vendor could serve get_news",
            "<stocktwits unavailable: HTTPError>",
            "<Reddit unavailable: fetch failed>",
        ),
        (
            "No news found for NVDA between 2026-01-08 and 2026-01-15",
            "<no StockTwits messages found for $NVDA>",
            "<no Reddit posts found mentioning NVDA across r/stocks in the past 7 days>",
        ),
        (
            "<Yahoo Finance news unavailable for 2026-01-08..2026-01-15: it only serves recent items>",
            "Screened by Jev: 0 of the 3 posts fetched are about NVDA\n\n<none of the 3 StockTwits messages is about $NVDA>",
            "Screened by Jev: 0 of the 3 posts fetched are about NVDA\n\nr/stocks: <no posts about NVDA after screening>",
        ),
    ],
)
def test_all_missing_has_no_score_or_model_call(monkeypatch, sources):
    result, llm = run_analyst(monkeypatch, sources)
    report = result["sentiment_report"]
    assert "**Scope:** unavailable" in report
    assert "**Overall Sentiment:** unavailable" in report
    assert "Score:" not in report
    assert "**Retail vote:** unavailable" in report
    llm.invoke.assert_not_called()
    llm.with_structured_output.return_value.invoke.assert_not_called()


def test_news_failure_keeps_social_evidence(monkeypatch):
    def fail_news(*args, **kwargs):
        raise OSError("news connection failed")

    monkeypatch.setattr(sentiment.get_news, "func", fail_news)
    monkeypatch.setattr(sentiment, "fetch_stocktwits_messages", lambda *a, **k: ST)
    monkeypatch.setattr(sentiment, "fetch_reddit_posts", lambda *a, **k: RD)
    monkeypatch.setattr(sentiment, "jev_screen", lambda ticker: None)
    llm = MagicMock()
    llm.with_structured_output.return_value.invoke.return_value = SentimentReport(
        overall_band=SentimentBand.BULLISH,
        overall_score=8.0,
        confidence="high",
        narrative="Social evidence remains available.",
    )
    result = sentiment.create_sentiment_analyst(llm)(STATE)
    assert "**Available sources:** StockTwits, Reddit" in result["sentiment_report"]
    assert "news connection failed" in result["sentiment_report"]
    assert ST in result["sentiment_report"] and RD in result["sentiment_report"]


def test_full_source_plain_fallback_preserves_exact_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stocktwits = "\n".join(f"[2026-01-15 · @user{i} · Bullish] Buying NVDA" for i in range(5))
    reddit = "\n".join(f"  [2026-01-15] Margin discussion {i}" for i in range(5))

    result, llm = run_analyst(monkeypatch, (NEWS, stocktwits, reddit), structured=False)

    assert (
        result["messages"][0].content
        == result["sentiment_report"]
        == llm.invoke.return_value.content
    )


def test_unparsed_social_blocks_do_not_claim_measured_full_coverage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, llm = run_analyst(monkeypatch, (NEWS, "Buying NVDA", "Discussion of NVDA margins"))

    prompt = llm.with_structured_output.return_value.invoke.call_args.args[0][0].content
    report = result["sentiment_report"]
    assert "coverage scope: full" not in prompt
    assert "StockTwits messages: unknown" in prompt and "Reddit posts: unknown" in prompt
    assert "**Scope:** full" not in report
    assert "**Confidence:** Low" in report and "**Confidence:** High" not in report


def test_social_metadata_without_rows_does_not_count_as_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result, _ = run_analyst(monkeypatch, (NEWS, ST.split("\n", 1)[0], RD.split("\n", 1)[0]))

    assert "**Scope:** news-only" in result["sentiment_report"]
    assert "**Retail vote:** unavailable" in result["sentiment_report"]
