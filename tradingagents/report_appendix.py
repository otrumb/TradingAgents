"""Reference-file presentation for crypto agent commentary."""

from typing import Final

APPENDIX_FOLDERS: Final = frozenset(
    {"1_analysts", "2_research", "3_trading", "4_risk", "5_portfolio"}
)
ADVISOR_DETAIL_FOLDERS: Final = frozenset(
    {"0_details", "6_patterns", "7_spot", "8_futures_outlook", "9_measurements"}
)


def reference_appendix(text: str) -> str:
    """Label projected commentary independently of prose sanitization."""
    return "# Reference Appendix\n\n" + text
