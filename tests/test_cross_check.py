"""The news/fundamentals cross-check compares like with like and says so.

A pair is compared only when metric, basis, period and currency all match;
everything else is reported as not comparable. No comparison must never be
rendered as agreement.
"""

from pathlib import Path

import pytest

from tradingagents.agents.cross_check import (
    cross_check_reports,
    extract_metric_claims,
    render_cross_check,
)

TRADINGAGENTS = Path(__file__).resolve().parents[1] / "tradingagents"
FIXTURES = Path(__file__).parent / "fixtures"

ZH_OPERATING_INCOME = (
    "Q2 FY27 GAAP营业利润：637.34亿美元，即营收扣除营业成本和营业费用后的利润。"
    "Q2 FY27 营收 962.21亿美元。"
)
ZH_SEGMENTS = (
    "Q2 FY27 营收 962.21亿美元。"
    "Q2 FY27，Compute & Networking 营收882.99亿美元，Graphics营收79.22亿美元。"
)
ZH_EPS = "Q2 FY27 GAAP摊薄EPS 2.46美元；非GAAP摊薄EPS 2.22美元。"


@pytest.mark.unit
def test_per_gigawatt_revenue_is_not_compared_with_a_revenue_guidance():
    news = "Q3 FY27 Vera Rubin 每吉瓦对应收入为 400亿美元，高于 Grace Blackwell 的 250亿美元。"
    fundamentals = "Q3 FY27 指引为营收1080亿美元（±2%）。"

    result = cross_check_reports(news, fundamentals)
    text = render_cross_check(result, "zh-CN")

    assert result.conflicts == []
    assert result.compared_pairs == 0
    assert [claim.value for claim in result.not_comparable] == [4.0e10, 2.5e10]
    assert "矛盾" not in text
    assert "未做核验" in text


@pytest.mark.unit
def test_same_basis_but_different_values_are_a_conflict_with_both_sentences():
    news = "Q2 FY27 revenue was $90.0 billion"
    fundamentals = "Q2 FY27 营收 962.21亿美元"

    result = cross_check_reports(news, fundamentals)
    text = render_cross_check(result, "zh-CN")

    assert len(result.conflicts) == 1
    assert "[与基本面报告矛盾]" in text
    assert "Q2 FY27 revenue was $90.0 billion" in text
    assert "Q2 FY27 营收 962.21亿美元" in text
    assert "90,000,000,000 USD" in text
    assert "96,221,000,000 USD" in text


@pytest.mark.unit
def test_the_same_figure_on_the_same_basis_is_consistent():
    news = "Q2 FY27 revenue of $96.2 billion"
    fundamentals = "Q2 FY27 营收 962.21亿美元"

    result = cross_check_reports(news, fundamentals)
    text = render_cross_check(result, "zh-CN")

    assert len(result.consistent) == 1
    assert result.conflicts == []
    assert "[与基本面报告一致]" in text
    assert "Q2 FY27 revenue of $96.2 billion" in text
    assert "96,200,000,000 USD" in text
    assert "96,221,000,000 USD" in text


@pytest.mark.unit
def test_different_periods_are_not_compared():
    news = "Q1 FY27 revenue $81.6 billion"
    fundamentals = "Q2 FY27 营收 962.21亿美元"

    result = cross_check_reports(news, fundamentals)

    assert result.consistent == []
    assert result.conflicts == []
    assert [claim.period for claim in result.not_comparable] == ["Q1 FY27"]


@pytest.mark.unit
def test_a_missing_period_is_not_compared():
    news = "revenue of $96.2 billion"
    fundamentals = "Q2 FY27 营收 962.21亿美元"

    result = cross_check_reports(news, fundamentals)

    assert result.compared_pairs == 0
    assert [claim.period for claim in result.not_comparable] == [None]


@pytest.mark.unit
def test_a_different_currency_is_not_compared():
    news = "Q2 FY27 revenue of $96.2 billion"
    fundamentals = "Q2 FY27 营收 962.21亿元"

    result = cross_check_reports(news, fundamentals)

    assert result.compared_pairs == 0
    assert [claim.unit for claim in result.not_comparable] == ["USD"]


@pytest.mark.unit
def test_guidance_is_not_compared_with_an_actual_margin():
    news = "Q3 gross margin guidance of 74%"
    fundamentals = "Q2 FY27 毛利率 75.0%"

    result = cross_check_reports(news, fundamentals)

    assert result.conflicts == []
    assert result.compared_pairs == 0
    assert extract_metric_claims(news)[0].basis == "guidance"
    assert result.not_comparable[0].basis == "guidance"


@pytest.mark.unit
def test_no_numbers_means_no_verification_not_agreement():
    result = cross_check_reports("No figures were disclosed.", "Nothing reported.")

    text = render_cross_check(result, "zh-CN")

    assert result.compared_pairs == 0
    assert "未做核验" in text
    assert "一致" not in text
    assert "矛盾" not in text


@pytest.mark.unit
@pytest.mark.parametrize(
    ("news", "fundamentals", "expected"),
    [
        ("Q2 FY27 revenue of $96.0 billion", "Q2 FY27 营收 962.21亿美元", "consistent"),
        ("Q2 FY27 revenue of $90.0 billion", "Q2 FY27 营收 962.21亿美元", "conflict"),
        ("Q2 FY27 EPS $1.18", "Q2 FY27 每股收益 1.19 美元", "consistent"),
        ("Q2 FY27 EPS $1.18", "Q2 FY27 每股收益 1.20 美元", "conflict"),
        ("Q2 FY27 gross margin of 75.0%", "Q2 FY27 毛利率 75.05%", "consistent"),
        ("Q2 FY27 gross margin of 75.0%", "Q2 FY27 毛利率 75.2%", "conflict"),
    ],
)
def test_tolerances_follow_the_metric(news, fundamentals, expected):
    result = cross_check_reports(news, fundamentals)

    if expected == "consistent":
        assert len(result.consistent) == 1
        assert result.conflicts == []
    else:
        assert len(result.conflicts) == 1
        assert result.consistent == []


@pytest.mark.unit
def test_several_different_values_for_one_key_are_not_compared():
    news = "Q2 FY27 revenue of $96.2 billion"
    fundamentals = "Q2 FY27 revenue of $50.0 billion. Q2 FY27 营收 962亿美元."

    result = cross_check_reports(news, fundamentals)
    text = render_cross_check(result, "zh-CN")

    assert result.consistent == []
    assert result.conflicts == []
    assert len(result.ambiguous) == 1
    assert "基本面报告中同一口径有多个不同数值" in text


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "metric", "basis"),
    [
        ("每吉瓦对应收入为 400亿美元", "revenue", "per_unit"),
        ("per gigawatt revenue of $40 billion", "revenue", "per_unit"),
        ("Q3 指引营收 100亿美元", "revenue", "guidance"),
        ("一致预期营收 100亿美元", "revenue", "consensus"),
        ("市场预期营收 100亿美元", "revenue", "consensus"),
        ("营收超出市场预期，达到 100亿美元", "revenue", "actual"),
        ("TAM 为 5000亿美元", "other", "market_size"),
        ("资本开支为 100亿美元", "other", "market_size"),
    ],
)
def test_basis_keywords_map_to_the_written_basis(text, metric, basis):
    claims = extract_metric_claims(text)

    assert claims
    assert claims[0].metric == metric
    assert claims[0].basis == basis


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "period"),
    [
        ("Q3 FY27 revenue of $10 billion", "Q3 FY27"),
        ("FY27 revenue of $10 billion", "FY27"),
        ("2027财年第三季度营收100亿美元", "Q3 FY27"),
        ("营收 TTM 为 100亿美元", "TTM"),
        ("Q3 revenue of $10 billion", None),
    ],
)
def test_periods_are_normalised_and_bare_quarters_stay_unknown(text, period):
    assert [claim.period for claim in extract_metric_claims(text)] == [period]


@pytest.mark.unit
def test_the_report_states_what_was_compared_and_uses_the_new_labels():
    result = cross_check_reports(
        "Q2 FY27 revenue of $96.2 billion", "Q2 FY27 营收 962.21亿美元"
    )

    text = render_cross_check(result, "zh-CN")

    assert "新闻 vs 基本面报告（基本面报告基于 SEC 披露）" in text
    assert "比对 1 组可比数据：1 组一致，0 组矛盾" in text
    assert "已被一手来源证实" not in text


@pytest.mark.unit
def test_english_output_uses_english_labels():
    result = cross_check_reports(
        "Q2 FY27 revenue of $96.2 billion", "Q2 FY27 营收 962.21亿美元"
    )

    text = render_cross_check(result, "en")

    assert "News vs Fundamentals Report (fundamentals report based on SEC disclosure)" in text
    assert "[consistent with the fundamentals report]" in text


@pytest.mark.unit
@pytest.mark.parametrize("label", ["已被一手来源证实", "存在矛盾"])
def test_the_old_cross_check_labels_are_gone_from_production_code(label):
    offenders = [
        str(path)
        for path in TRADINGAGENTS.rglob("*.py")
        if label in path.read_text(encoding="utf-8")
    ]

    assert offenders == []


@pytest.mark.unit
def test_per_gigawatt_revenue_is_not_compared_with_an_actual_revenue():
    """Same period, both actual: only the 每吉瓦 rule keeps this from being a conflict."""
    news = "Q3 FY27 Vera Rubin 每吉瓦对应收入为 400亿美元"
    fundamentals = "Q3 FY27 营收 1080亿美元"

    result = cross_check_reports(news, fundamentals)

    assert result.conflicts == []
    assert result.compared_pairs == 0
    assert result.not_comparable[0].basis == "per_unit"


@pytest.mark.unit
def test_a_wrong_revenue_is_not_checked_against_the_operating_income():
    result = cross_check_reports("Q2 FY27 revenue was $63.7 billion.", ZH_OPERATING_INCOME)

    assert result.consistent == []
    assert len(result.conflicts) == 1
    assert result.conflicts[0][1].value == pytest.approx(9.6221e10)


@pytest.mark.unit
def test_a_segment_revenue_is_not_reported_as_consistent():
    result = cross_check_reports("Q2 FY27 revenue was $88.3 billion.", ZH_SEGMENTS)

    assert result.consistent == []
    assert result.conflicts == []
    assert len(result.ambiguous) == 1


@pytest.mark.unit
@pytest.mark.parametrize(
    ("sentence", "metric"),
    [
        ("GAAP营业利润：637.34亿美元，即营收扣除营业成本", "other"),
        ("GAAP毛利：721.42亿美元，毛利占营收比例", "other"),
        ("operating income $63.7 billion, on revenue", "other"),
        ("Q2 FY27 营收 962.21亿美元", "revenue"),
    ],
)
def test_the_nearest_label_in_the_clause_decides_the_metric(sentence, metric):
    assert [claim.metric for claim in extract_metric_claims(sentence)] == [metric]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("sentence", "metrics"),
    [
        ("营收 962.21亿美元，营业利润 637.34亿美元", ["revenue", "other"]),
        ("营收 962.21亿美元，毛利 721.42亿美元", ["revenue", "other"]),
        ("revenue $96.2 billion; free cash flow $50 billion", ["revenue", "other"]),
        ("revenue $96.2 billion; net income $50 billion", ["revenue", "other"]),
    ],
)
def test_a_profit_label_in_its_own_clause_stops_the_revenue_before_it(sentence, metrics):
    assert [claim.metric for claim in extract_metric_claims(sentence)] == metrics


@pytest.mark.unit
@pytest.mark.parametrize(
    ("news", "outcome"),
    [
        ("Q2 FY27 GAAP diluted EPS was $2.46.", "consistent"),
        ("Q2 FY27 GAAP diluted EPS was $2.10.", "conflict"),
        ("Q2 FY27 non-GAAP EPS was $2.22.", "consistent"),
        ("Q2 FY27 EPS was $2.22.", "none"),
    ],
)
def test_eps_is_compared_only_on_the_same_accounting_basis(news, outcome):
    result = cross_check_reports(news, ZH_EPS)

    assert (len(result.consistent), len(result.conflicts)) == {
        "consistent": (1, 0),
        "conflict": (0, 1),
        "none": (0, 0),
    }[outcome]


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    [
        "EPS 2.46美元",
        "摊薄EPS 2.46美元",
        "每股收益 2.46 美元",
        "每股收益为2.46美元",
    ],
)
def test_chinese_eps_phrasings_are_extracted(text):
    claims = extract_metric_claims(f"Q2 FY27 {text}")

    assert [(claim.metric, claim.value, claim.unit) for claim in claims] == [
        ("eps", 2.46, "usd_per_share")
    ]


@pytest.mark.unit
def test_non_gaap_wins_over_the_gaap_it_contains():
    claims = extract_metric_claims(ZH_EPS)

    assert [(claim.accounting, claim.value) for claim in claims] == [
        ("GAAP", 2.46),
        ("NON_GAAP", 2.22),
    ]


@pytest.mark.unit
def test_a_dollar_word_after_the_amount_is_a_us_dollar_amount():
    result = cross_check_reports(
        "Q2 FY27 revenue of 96.2 billion dollars", "Q2 FY27 营收 962.21亿美元"
    )

    assert len(result.consistent) == 1
    assert result.conflicts == []


@pytest.mark.unit
def test_replay_of_the_real_nvda_reports_finds_no_conflict():
    """2026-10-26 NVDA 运行的原始输出（新闻报告 vs 基本面报告）。"""
    news = (FIXTURES / "nvda_20261026_news_report.md").read_text(encoding="utf-8")
    fundamentals = (FIXTURES / "nvda_20261026_fundamentals_report.md").read_text(encoding="utf-8")

    result = cross_check_reports(news, fundamentals)

    assert result.conflicts == []


@pytest.mark.unit
def test_operating_income_and_gross_profit_rows_of_the_real_report_are_not_revenue():
    """2026-10-26 NVDA 运行的原始基本面报告：利润行里的"营收"字样不能把数字变成营收。"""
    fundamentals = (FIXTURES / "nvda_20261026_fundamentals_report.md").read_text(encoding="utf-8")
    rows = [
        line
        for line in fundamentals.splitlines()
        if "GAAP营业利润：637.34亿美元" in line or "GAAP毛利：721.42亿美元" in line
    ]
    assert len(rows) == 2

    for row in rows:
        claims = [c for c in extract_metric_claims(row) if c.unit == "USD"]
        assert claims
        assert all(claim.metric == "other" for claim in claims), row
