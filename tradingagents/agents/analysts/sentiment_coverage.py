import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

_STOCKTWITS_ROW = re.compile(r"(?m)^\[[^\]\n]*? · @([^\n]+?) · (?:Bullish|Bearish|no-label)\] ")
_REDDIT_ROW = re.compile(r"(?m)^  \[(?:\d{4}-\d\d-\d\d|\?)\] ")


@dataclass(frozen=True, slots=True)
class SentimentSources:
    news: str
    stocktwits: str
    reddit: str

    @property
    def available(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, block in (
                ("news", self.news),
                ("StockTwits", self.stocktwits),
                ("Reddit", self.reddit),
            )
            if _has_evidence(block)
        )

    @property
    def scope(self) -> Literal["unavailable", "news-only", "partial-social", "unverified", "full"]:
        available = self.available
        if not available:
            return "unavailable"
        if available == ("news",):
            return "news-only"
        if len(available) < 3:
            return "partial-social"
        if not (_STOCKTWITS_ROW.search(self.stocktwits) and _REDDIT_ROW.search(self.reddit)):
            return "unverified"
        return "full"

    @property
    def social_sample(self) -> tuple[str, bool]:
        users = _STOCKTWITS_ROW.findall(self.stocktwits or "")
        authors = Counter(user.casefold() for user in users if user != "?")
        posts = len(_REDDIT_ROW.findall(self.reddit or ""))
        top = max(authors.values(), default=0)
        concentration = f"{top}/{len(users)}" if top else "unknown"
        limited = len(users) < 5 or posts < 5 or not authors or top * 2 > len(users)
        return (
            f"StockTwits messages: {len(users) or 'unknown'}, "
            f"known authors: {len(authors) if users else 'unknown'}, "
            f"top known author: {concentration}; Reddit posts: {posts or 'unknown'}, authors unknown."
            + (
                " Unverified or limited sample, or concentrated authorship; use low confidence."
                if limited
                else ""
            ),
            limited,
        )

    def render(self, report: str) -> str:
        sample, limited = self.social_sample
        available = self.available
        scope = self.scope
        if not available:
            report = "**Overall Sentiment:** unavailable\n**Confidence:** Low"
        elif scope != "full" or limited:
            report = re.sub(r"(?im)^\s*\*\*Confidence:\*\*[^\n]*", "", report).strip()
            report = "**Confidence:** Low\n" + report
        social = tuple(name for name in available if name != "news")
        return "\n\n".join(
            [
                f"**Scope:** {scope}\n"
                f"**Available sources:** {', '.join(available) or 'none'}\n"
                f"{sample}\n"
                f"**Retail vote:** {'limited to ' + ', '.join(social) if social else 'unavailable'}\n"
                "News headlines are news evidence only; shared headlines are not an independent social vote.",
                report,
                (
                    "## Source provenance\n\n"
                    f"### News (get_news)\n{self.news}\n\n"
                    f"### StockTwits\n{self.stocktwits}\n\n"
                    f"### Reddit\n{self.reddit}"
                )
                if scope != "full"
                else "",
            ]
        ).rstrip()


def _has_evidence(block: str) -> bool:
    content = re.sub(r"(?m)^## .*$", "", block or "")
    content = re.sub(r"<[^>]*>", "", content)
    content = re.sub(r"(?im)^Screened by Jev:.*$", "", content)
    content = re.sub(r"(?im)^r/[^\s:]+(?::| — \d+ recent posts mentioning [^\n]+:) *$", "", content)
    content = re.sub(r"(?m)^Bullish: [^\n]+ · Total: \d+ most-recent messages *$", "", content)
    content = content.strip()
    return bool(content) and not content.lower().startswith(
        ("no news found", "data_unavailable:", "no_data_available:", "error:")
    )


def compact_news(block: str) -> str:
    """Keep distinct summaries, publishers and links even for identical titles."""
    parts = re.split(r"(?m)(?=^### .+ \(source: .+\)$)", block)
    seen: set[str] = set()
    kept = [parts[0]]
    for article in parts[1:]:
        key = article.rstrip()
        if key not in seen:
            seen.add(key)
            kept.append(article)
    return "".join(kept)
