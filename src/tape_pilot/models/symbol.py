"""KRX stock symbol normalization utilities."""

from __future__ import annotations


def normalize_symbol(raw_symbol: str) -> str:
    """Normalize Kiwoom/KRX symbol codes by stripping whitespace and leading 'A' prefix.

    Examples:
        "A005930" -> "005930"
        " a005930 " -> "005930"
        "005930" -> "005930"
        "" -> ""
    """
    cleaned = raw_symbol.strip().upper()
    if len(cleaned) == 7 and cleaned.startswith("A") and cleaned[1:].isalnum():
        return cleaned[1:]
    return cleaned
