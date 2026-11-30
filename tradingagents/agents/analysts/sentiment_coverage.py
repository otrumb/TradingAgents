import re
from dataclasses import dataclass
from typing import Literal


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
    def scope(self) -> Literal["unavailable", "news-only", "partial-social", "full"]:
        available = self.available
        if not available:
            return "unavailable"
        if available == ("news",):
            return "news-only"
        if len(available) < 3:
            return "partial-social"
        return "full"

    def render(self, report: str) -> str:
        if not self.available:
            report = "**Overall Sentiment:** unavailable\n**Confidence:** Low"
        elif len(self.available) < 3:
            report = re.sub(r"(?im)^\s*\*\*Confidence:\*\*[^\n]*", "", report).strip()
            report = "**Confidence:** Low\n" + report
        social = tuple(name for name in self.available if name != "news")
        return "\n\n".join(
            [
                f"**Scope:** {self.scope}\n"
                f"**Available sources:** {', '.join(self.available) or 'none'}\n"
                f"**Retail vote:** {'limited to ' + ', '.join(social) if social else 'unavailable'}\n"
                "News headlines are news evidence only; shared headlines are not an independent social vote.",
                report,
                "## Source provenance\n\n"
                f"### News (get_news)\n{self.news}\n\n"
                f"### StockTwits\n{self.stocktwits}\n\n"
                f"### Reddit\n{self.reddit}",
            ]
        )


def _has_evidence(block: str) -> bool:
    content = re.sub(r"<[^>]*>", "", block)
    content = re.sub(r"(?im)^Screened by Jev:.*$", "", content)
    content = re.sub(r"(?im)^r/[^\s:]+:\s*$", "", content)
    content = content.strip()
    return bool(content) and not content.lower().startswith(
        ("no news found", "data_unavailable:", "no_data_available:", "error:")
    )
