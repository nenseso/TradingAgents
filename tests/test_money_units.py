"""Amount parsing must respect the written unit scale and currency.

These strings are parser inputs, not market data: each case states what the
written unit means, so a tenfold scale error, a word mistaken for a unit, or a
percentage treated as money fails.
"""

import pytest

from tradingagents.dataflows.money_units import (
    CNY,
    UNKNOWN,
    USD,
    parse_money_mentions,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "value", "currency"),
    [
        ("400亿美元", 4.0e10, USD),
        ("1080亿美元", 1.08e11, USD),
        ("1.2万亿美元", 1.2e12, USD),
        ("8,000万美元", 8.0e7, USD),
        ("$96.221B", 9.6221e10, USD),
        ("$5.094T", 5.094e12, USD),
        ("US$1.5 billion", 1.5e9, USD),
        ("营收 1094.17 亿元", 1.09417e11, CNY),
        ("人民币 5 亿元", 5.0e8, CNY),
        ("$3bn", 3.0e9, USD),
        ("$1.2mn", 1.2e6, USD),
        ("$5K", 5.0e3, USD),
        ("1,234.5 万美元", 1.2345e7, USD),
        ("96.2 billion dollars", 9.62e10, USD),
        ("96.2 billion US dollars", 9.62e10, USD),
        ("96.2 billion U.S. dollars", 9.62e10, USD),
        ("USD 96.2 billion", 9.62e10, USD),
    ],
)
def test_written_units_are_converted_to_absolute_amounts(text, value, currency):
    mentions = parse_money_mentions(text)

    assert len(mentions) == 1
    assert mentions[0].value == pytest.approx(value)
    assert mentions[0].currency == currency


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    [
        "revenue in 2026 because demand",
        "2026 Because demand",
        "margin rose 25 bp",
        "up 106%",
        "$2.46",
        "1,080",
        "$96.2b",
        "A100B",
    ],
)
def test_bare_numbers_words_and_percentages_are_not_amounts(text):
    assert parse_money_mentions(text) == []


@pytest.mark.unit
def test_a_currency_the_parser_does_not_know_is_not_guessed():
    mentions = parse_money_mentions("5 亿港元")

    assert [mention.currency for mention in mentions] == [UNKNOWN]


@pytest.mark.unit
def test_every_mention_keeps_its_source_span_and_raw_text():
    text = "收入 400亿美元，高于 250亿美元"

    mentions = parse_money_mentions(text)

    assert [mention.value for mention in mentions] == [4.0e10, 2.5e10]
    for mention in mentions:
        assert text[mention.start:mention.end] == mention.raw
        assert mention.raw in text
