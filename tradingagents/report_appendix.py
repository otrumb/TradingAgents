"""Reference-file presentation for crypto agent commentary."""

from typing import Final

APPENDIX_FOLDERS: Final = frozenset(
    {"1_analysts", "2_research", "3_trading", "4_risk", "5_portfolio"}
)


def reference_appendix(text: str) -> str:
    """Label projected commentary independently of prose sanitization."""
    return "# Reference Appendix\n\n" + text
