import json
import re
from copy import deepcopy
from html import unescape
from html.parser import HTMLParser
from pathlib import Path

import pytest

from tests.test_report_futures_outlook import state_for_outlook
from tradingagents.dataflows.crypto_watch_models import WatchDecision
from tradingagents.dataflows.futures_outlook_models import (
    FuturesReferenceOutlook,
    unavailable_outlook,
)
from tradingagents.report_decision import decision_summary
from tradingagents.reporting import write_report_tree


class Page(HTMLParser):
    def __init__(self, html: str) -> None:
        super().__init__()
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.text: list[str] = []
        self.feed(html)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data: str) -> None:
        self.text.append(data)


@pytest.mark.parametrize(
    ("asset", "language", "expected"),
    [
        ("crypto", "Vietnamese", "vi"),
        ("crypto", " vietnamese ", "vi"),
        ("crypto", "English", "en"),
        ("crypto", None, "en"),
        ("crypto", "vi", "en"),
        ("stock", "Vietnamese", "en"),
        (None, "Vietnamese", "en"),
    ],
)
def test_writer_routes_locale_only_from_asset_and_settings(
    tmp_path: Path, asset: str | None, language: str | None, expected: str
) -> None:
    state = {
        "asset_type": asset,
        "company_of_interest": "BTC-USD",
        "output_language": "Vietnamese",
        "market_report": "Source text",
    }
    before = deepcopy(state)
    write_report_tree(state, "BTC-USD", tmp_path, settings={"output_language": language})
    page = Page((tmp_path / "complete_report.html").read_text(encoding="utf-8"))
    assert ("html", {"lang": expected}) in page.tags
    assert state == before


def test_direct_summary_without_watch_has_no_observation_or_scenario_schedule() -> None:
    state = {"asset_type": "crypto", "company_of_interest": "BTC-USD"}
    before = deepcopy(state)

    summary = decision_summary(state, "vi")

    fields = dict(
        line[2:].split(": ", 1)
        for line in summary.splitlines()
        if line.startswith("- ") and ": " in line
    )
    for name in ("Nhịp quan sát", "Lần xem xét kịch bản"):
        assert re.findall(r"\((\w+)\)", fields[name]) == ["unavailable"]
    assert decision_summary(state) == ""
    assert state == before


def test_vietnamese_typed_fields_match_html_and_preserve_sidecar(tmp_path: Path) -> None:
    state = state_for_outlook()
    state.update(final_rating="Sell", final_trade_decision="unsafe free rationale")
    before = deepcopy(state)
    write_report_tree(state, "BTC-USD", tmp_path, settings={"output_language": "Vietnamese"})
    markdown = (tmp_path / "complete_report.md").read_text(encoding="utf-8")
    html = (tmp_path / "complete_report.html").read_text(encoding="utf-8")
    page = Page(html)
    visible = "".join(page.text)
    for folder, filename in (("0_summary", "decision.md"), ("8_futures_outlook", "outlook.md")):
        for line in (tmp_path / folder / filename).read_text(encoding="utf-8").splitlines():
            text = line.lstrip(" #-")
            for emphasis in re.findall(r"\*\*(.+?)\*\*", text):
                assert f"<strong>{emphasis}</strong>" in html
            assert unescape(re.sub(r"\*\*(.+?)\*\*", r"\1", text)) in visible
    assert "Sell" in markdown and "wait" in markdown and "short_leaning" in markdown
    assert "unsafe free rationale" not in markdown + visible
    assert state == before
    import json

    assert json.loads(
        (tmp_path / "evidence/crypto_futures_outlook.json").read_text()
    ) == json.loads(state["crypto_futures_outlook_data"])


def test_research_contains_current_appendices_exactly_in_order_and_inert_html(
    tmp_path: Path,
) -> None:
    hostile = '<script>alert(1)</script>\n<img src="https://evil.test/x" onerror="alert(2)">\n![x](https://evil.test/y)\n[x](javascript:alert(3))'
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "market_report": "MARKET\n" + hostile,
        "news_report": "NEWS ORIGINAL",
        "investment_debate_state": {"bull_history": "BULL ORIGINAL"},
    }
    write_report_tree(state, "BTC-USD", tmp_path, settings={"output_language": "Vietnamese"})
    research = (tmp_path / "full_research.md").read_bytes()
    offset = 0
    for source in ("1_analysts/market.md", "1_analysts/news.md", "2_research/bull.md"):
        text = (tmp_path / source).read_bytes()
        index = research.index(text, offset)
        offset = index + len(text)
    page = Page((tmp_path / "full_research.html").read_text(encoding="utf-8"))
    assert ("html", {"lang": "vi"}) in page.tags
    assert not {"script", "img", "iframe", "object", "embed"} & {tag for tag, _ in page.tags}
    assert not any(
        str(value).lower().startswith("javascript:")
        for _, attrs in page.tags
        for value in attrs.values()
    )
    assert any(
        tag == "meta" and attrs.get("http-equiv") == "Content-Security-Policy"
        for tag, attrs in page.tags
    )
    headings = [tag for tag, _attrs in page.tags if tag in {"h1", "h2", "h3", "h4"}]
    assert headings.count("h1") == 1
    assert "h2" in headings and "h3" in headings


@pytest.mark.parametrize(
    "replacement",
    [{"asset_type": "crypto"}, {"asset_type": "stock", "market_report": "Stock original"}],
)
def test_research_stale_artifacts_removed_for_empty_crypto_and_stock(
    tmp_path: Path, replacement: dict[str, str]
) -> None:
    write_report_tree(
        {"asset_type": "crypto", "company_of_interest": "BTC-USD", "market_report": "Old research"},
        "BTC-USD",
        tmp_path,
    )
    write_report_tree(
        {**replacement, "company_of_interest": "BTC-USD"},
        "BTC-USD",
        tmp_path,
        settings={"output_language": "Vietnamese"},
    )
    assert not (tmp_path / "full_research.md").exists()
    assert not (tmp_path / "full_research.html").exists()
    if replacement["asset_type"] == "stock":
        assert (tmp_path / "1_analysts/market.md").read_text() == "Stock original"


def test_disabling_html_preserves_research_markdown_only(tmp_path: Path) -> None:
    state = {
        "asset_type": "crypto",
        "company_of_interest": "BTC-USD",
        "market_report": "Original research",
    }
    write_report_tree(state, "BTC-USD", tmp_path)
    write_report_tree(state, "BTC-USD", tmp_path, html=False)
    assert (tmp_path / "full_research.md").exists()
    assert not (tmp_path / "full_research.html").exists()


@pytest.mark.parametrize(
    "review_point",
    ["next_1h_close", "next_4h_close", "next_1d_close", "evidence_refresh", "unavailable", None],
)
def test_summary_separates_watch_cadence_from_scenario_review(
    tmp_path: Path, review_point: str | None
) -> None:
    state = state_for_outlook()
    if review_point is None:
        del state["crypto_futures_outlook_data"]
    elif review_point == "unavailable":
        watch = WatchDecision.model_validate_json(state["crypto_futures_watch_data"])
        state["crypto_futures_outlook_data"] = unavailable_outlook(
            watch, "generation_failed"
        ).model_dump_json()
    else:
        raw = json.loads(state["crypto_futures_outlook_data"])
        raw["review_point"] = review_point
        state["crypto_futures_outlook_data"] = json.dumps(raw)
    before = deepcopy(state)

    write_report_tree(state, "BTC-USD", tmp_path, settings={"output_language": "Vietnamese"})

    summary = (tmp_path / "0_summary/decision.md").read_text(encoding="utf-8")
    futures = summary.split("#### Theo dõi Futures", 1)[1]
    fields = dict(
        line[2:].split(": ", 1)
        for line in futures.splitlines()
        if line.startswith("- ") and ": " in line
    )
    assert re.findall(r"\((next_\w+|evidence_refresh|unavailable)\)", fields["Nhịp quan sát"]) == [
        "next_1h_close"
    ]
    assert re.findall(
        r"\((next_\w+|evidence_refresh|unavailable)\)", fields["Lần xem xét kịch bản"]
    ) == [review_point or "unavailable"]
    assert state == before
    if review_point is not None:
        assert json.loads((tmp_path / "evidence/crypto_futures_outlook.json").read_text()) == (
            json.loads(state["crypto_futures_outlook_data"])
        )


@pytest.mark.parametrize("has_outlook", [True, False])
def test_summary_counterevidence_uses_only_deduplicated_typed_scenario_citations(
    tmp_path: Path, has_outlook: bool
) -> None:
    state = state_for_outlook()
    outlook = FuturesReferenceOutlook.model_validate_json(state["crypto_futures_outlook_data"])
    assert outlook.counter_scenario is not None
    counter = outlook.counter_scenario.conditions
    weakening = outlook.weakening_invalidation
    raw = json.loads(state["crypto_futures_outlook_data"])
    raw["weakening_invalidation"] = [
        c.model_dump(mode="json") for c in counter + weakening + counter
    ]
    state["crypto_futures_outlook_data"] = json.dumps(raw)
    if not has_outlook:
        del state["crypto_futures_outlook_data"]
    before = deepcopy(state)

    write_report_tree(state, "BTC-USD", tmp_path, settings={"output_language": "Vietnamese"})

    summary = (tmp_path / "0_summary/decision.md").read_text(encoding="utf-8")
    futures = summary.split("#### Theo dõi Futures", 1)[1]
    counter_text = futures.split("- Bằng chứng ngược chiều:", 1)[1].split("\n- ", 1)[0]
    citations = re.findall(
        r"Điều kiện bằng chứng: (\S+) (.*?); observed (.*?); comparison (.*?); "
        r"threshold (.*?); met (.*?); closed (.*?)\.$",
        unescape(counter_text),
        re.MULTILINE,
    )
    expected = (
        [
            (
                c.interval,
                c.name,
                str(c.observed),
                c.comparison,
                str(c.threshold),
                str(c.met).lower(),
                c.as_of.isoformat(),
            )
            for c in counter + weakening
        ]
        if has_outlook
        else []
    )
    assert citations == expected
    assert state == before
