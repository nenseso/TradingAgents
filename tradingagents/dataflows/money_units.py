"""Parse absolute money amounts from report text, honouring their unit scale.

Chinese units (万 = 1e4, 亿 = 1e8, 万亿 = 1e12) and English units differ by
orders of magnitude, so treating 亿 as billion inflates a figure tenfold. The
single-letter units are matched case-sensitively and only when no letter
follows, so ``$96.2B`` is an amount while ``2026 because`` is not. A bare
number, a percentage or a basis point is not an amount.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

USD = "USD"
CNY = "CNY"
UNKNOWN = "UNKNOWN"

_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"

_MONEY_RE = re.compile(
    r"(?:(?P<prefix>(?i:US\$|USD|CNY|RMB|\$)|人民币|美元)\s*)?"
    r"(?<![A-Za-z0-9])"
    rf"(?P<number>{_NUMBER})\s*"
    r"(?P<unit>万亿|亿|万|(?i:thousand|million|billion|trillion)|mn|bn|[KMBT])(?![A-Za-z])"
    r"(?:\s*(?P<suffix>美元|人民币|元|(?i:(?:U\.?S\.?\s+)?dollars?(?![A-Za-z])|USD|CNY|RMB)))?"
)

_UNIT_FACTORS = {
    "万亿": 1e12,
    "亿": 1e8,
    "万": 1e4,
    "thousand": 1e3,
    "k": 1e3,
    "million": 1e6,
    "m": 1e6,
    "mn": 1e6,
    "billion": 1e9,
    "b": 1e9,
    "bn": 1e9,
    "trillion": 1e12,
    "t": 1e12,
}

_PREFIX_CURRENCIES = {
    "US$": USD,
    "$": USD,
    "USD": USD,
    "美元": USD,
    "CNY": CNY,
    "RMB": CNY,
    "人民币": CNY,
    "元": CNY,
}

_SUFFIX_CURRENCIES = {
    "美元": USD,
    "USD": USD,
    "元": CNY,
    "人民币": CNY,
    "CNY": CNY,
    "RMB": CNY,
}


@dataclass(frozen=True)
class MoneyMention:
    """One amount in absolute units, with the source span it came from."""

    value: float
    currency: str
    raw: str
    start: int
    end: int
    unit: str


def _factor(unit: str) -> float:
    return _UNIT_FACTORS[unit if unit in _UNIT_FACTORS else unit.lower()]


def _currency(marker: str | None, table: dict[str, str]) -> str | None:
    if not marker:
        return None
    if "dollar" in marker.lower():
        return USD
    return table.get(marker) or table.get(marker.upper())


def _mention_currency(prefix: str | None, suffix: str | None) -> str:
    found = {
        value
        for value in (
            _currency(prefix, _PREFIX_CURRENCIES),
            _currency(suffix, _SUFFIX_CURRENCIES),
        )
        if value
    }
    return found.pop() if len(found) == 1 else UNKNOWN


def parse_money_mentions(text: str) -> list[MoneyMention]:
    """Return every amount in ``text`` that carries a magnitude unit."""
    mentions: list[MoneyMention] = []
    for match in _MONEY_RE.finditer(text or ""):
        number = float(match.group("number").replace(",", ""))
        unit = match.group("unit")
        mentions.append(
            MoneyMention(
                value=number * _factor(unit),
                currency=_mention_currency(match.group("prefix"), match.group("suffix")),
                raw=match.group(0),
                start=match.start(),
                end=match.end(),
                unit=unit,
            )
        )
    return mentions


def format_money(value: float, currency: str) -> str:
    """Render an absolute amount for a report, keeping its scale explicit."""
    if currency in {USD, CNY}:
        return f"{value:,.0f} {currency}"
    return f"{value:,.0f}"
