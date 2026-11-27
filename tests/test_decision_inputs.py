"""T14 input delivery: fictional ACME data only, with model calls mocked offline."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tradingagents.agents import context
from tradingagents.agents.managers import portfolio_manager as pm, research_manager as rm
from tradingagents.agents.structured import StructuredParseError
from tradingagents.benchmark import render_benchmark
from tradingagents.dataflows.config import run_config
from tradingagents.dataflows.news_cache import price_facts

pytestmark = pytest.mark.unit

# Fictional cached market and filing facts, with deliberately distinct media content.
MOVES = """## Large price moves 60 days
Synthetic move threshold and estimation-window description.
The headlines are coverage, not a confirmed cause.
Estimation: synthetic sessions only.
### 2000-01-06 | ACME -7.3% | beta-adjusted -3.7 sd | raw -3.1 sd | INDEX +0.4% | volume 2.6x median
- 2000-01-06 | Fictional publisher | company-related | ACME falls on a rumour
  Source: fictional media source
  Content: fictional media summary
  Related headline: fictional related media
### 2000-01-04 | ACME +6.4% | beta-adjusted +3.4 sd | raw +3.2 sd | INDEX +0.6% | volume 2.1x median
- 2000-01-04 | Fictional publisher | company-related | ACME jumps after a product rumour
  Content: another media summary
"""
FILINGS = """## SEC 8-K filings 60 days
Synthetic acceptance-time and reaction-day rule.
- 2000-01-05 | SEC EDGAR Form 8-K | 8.01 Other Events | accepted 2000-01-05 17:00:00 EST | reaction 2000-01-06 ACME -7.3%
"""
CONTENT = (
    "# News coverage\n## Recent 7 days\n- Recent media headline\n\n"
    + MOVES + "\n" + FILINGS
    + "\n## Major-event scan 60 days\n- Old media headline\nCoverage metrics: fictional\n"
)
EXPECTED_FACTS = (
    "\n".join(line for line in MOVES.splitlines() if not line.startswith(("- ", "  ")))
    + "\n" + FILINGS.rstrip("\n")
)


def _benchmark(lang, rate):
    return {
        "output_language": lang, "target_ticker": "ACME", "ticker": "INDEX",
        "primary_benchmark_type": "equity_index", "horizon_days": 60,
        "expected_return": .031, "median_return": .024, "source": "fictional index history",
        "risk_free_rate": rate,
    }


@pytest.mark.parametrize("lang", ["en", "zh-CN"])
@pytest.mark.parametrize("annual", [.0123, 0.0])
def test_index_benchmark_renders_supplied_cash_values_after_primary_line(lang, annual):
    rate = {"annual_yield": annual, "horizon_yield": annual * 60 / 252,
            "as_of": "2000-01-03", "series": "fictional DTB3 observations"}
    lines = render_benchmark(_benchmark(lang, rate)).splitlines()
    if lang == "en":
        expected = (f"Cash benchmark (DTB3): horizon=60 trading sessions; "
                    f"expected cash return={rate['horizon_yield']:.2%} "
                    f"(annualized {annual:.2%}, as of {rate['as_of']}); source={rate['series']}.")
    else:
        expected = (f"现金基准 (DTB3): 期限=60 交易日; 预期现金收益率={rate['horizon_yield']:.2%}"
                    f"（年化 {annual:.2%}，数据日期 {rate['as_of']}）; 来源={rate['series']}。")
    assert lines[1] == expected
    assert lines[0].startswith(("Primary Benchmark (INDEX)", "核心主基准 (INDEX)"))


@pytest.mark.parametrize("lang", ["en", "zh-CN"])
@pytest.mark.parametrize("rate", [None, {}, {"horizon_yield": None}])
def test_index_benchmark_reports_missing_cash_without_a_percentage(lang, rate):
    line = render_benchmark(_benchmark(lang, rate)).splitlines()[1]
    assert line == (
        "Cash benchmark (DTB3) unavailable. Do not compute excess return versus cash."
        if lang == "en" else "现金基准 (DTB3) 不可用。不得计算相对现金的超额收益。"
    )
    assert "%" not in line


def test_index_benchmark_reports_absent_cash_key_as_unavailable():
    result = _benchmark("en", None)
    del result["risk_free_rate"]
    assert "Cash benchmark (DTB3) unavailable." in render_benchmark(result)


CASH_BASELINE = json.loads(
    (Path(__file__).parent / "fixtures" / "t14_cash_primary_baseline.json").read_text()
)["cases"]


@pytest.mark.parametrize("case", CASH_BASELINE)
def test_cash_primary_output_matches_text_generated_on_baseline(case):
    assert render_benchmark(case["input"]) == case["expected"]


def test_price_facts_copies_move_headings_and_all_filings_without_media():
    result = price_facts(CONTENT)
    assert result == EXPECTED_FACTS
    assert all(line in CONTENT.splitlines() for line in result.splitlines())
    assert all(line in result for line in MOVES.splitlines() if line.startswith("### "))
    assert FILINGS.rstrip("\n") in result
    for media in ("Fictional publisher", "Source:", "Content:", "Related headline:", "media headline"):
        assert media not in result
    # Filing rows beginning with '- ' must survive; media rows beginning with '- ' must not.
    assert "- 2000-01-05 | SEC EDGAR" in result
    assert "- 2000-01-06 | Fictional publisher" not in result


@pytest.mark.parametrize("content,expected", [
    ("", ""),
    ("## Recent 7 days\n- No anchor sections\n", ""),
    (MOVES, EXPECTED_FACTS.split("\n## SEC 8-K filings", 1)[0]),
    (FILINGS, FILINGS.rstrip("\n")),
    ("## Large price moves 17 days\nPrice data unavailable: synthetic missing history\n",
     "## Large price moves 17 days\nPrice data unavailable: synthetic missing history"),
    ("## Large price moves 17 days\nNo trading day met the threshold.",
     "## Large price moves 17 days\nNo trading day met the threshold."),
    ("## SEC 8-K filings 17 days\nSEC EDGAR unavailable: synthetic source failure\nCoverage metrics: exclude",
     "## SEC 8-K filings 17 days\nSEC EDGAR unavailable: synthetic source failure"),
    ("## Large price moves 17 days", "## Large price moves 17 days"),
])
def test_price_facts_section_boundaries_and_missing_data(content, expected):
    assert price_facts(content) == expected


def test_price_facts_preserves_whitespace_and_does_not_truncate():
    content = FILINGS.replace("Synthetic acceptance-time and reaction-day rule.", "  Exact spacing  ") + "x" * 45000
    assert price_facts(content) == content


HEADERS = {
    "en": "### Price facts (computed by the system from market data and SEC filings, taken from the news cache; not media reports)",
    "zh-CN": "### 价格事实（系统由行情数据和 SEC 申报计算，取自新闻缓存；不是媒体报道）",
}


def _capture_manager(monkeypatch, module, lang, shared_news):
    prompts = {}

    def parse(bound, prompt, role, *args, **kwargs):
        prompts[role] = prompt
        raise StructuredParseError("mocked prompt capture")

    monkeypatch.setattr(context, "is_etf_instrument", lambda *a, **k: False)
    monkeypatch.setattr(module, "parse_required", parse)
    state = {
        "company_of_interest": "ACME", "asset_type": "stock", "instrument_context": "Fictional ACME context",
        "output_language": lang, "investment_debate_state": {"history": "Fictional debate"},
        "risk_debate_state": {"history": "Fictional risk debate"},
        "investment_plan": "Fictional research plan", "trader_investment_plan": "Fictional trader plan",
        "event_calendar": "Fictional event calendar", "shared_news": shared_news,
    }
    with run_config({"output_language": lang}):
        node = module.create_research_manager(MagicMock()) if module is rm else module.create_portfolio_manager(MagicMock())
        node(state)
    return prompts


@pytest.mark.parametrize("lang", ["en", "zh-CN"])
@pytest.mark.parametrize("module,role,field", [
    (rm, "Research Manager", "Rationale"),
    (pm, "Portfolio Manager", "Investment Thesis"),
])
def test_managers_receive_exact_price_facts_in_the_requested_language(monkeypatch, lang, module, role, field):
    baseline = _capture_manager(monkeypatch, module, lang, None)
    prompts = _capture_manager(monkeypatch, module, lang, CONTENT)
    rule = (
        "Rule: these are verified market and filing facts. Cite them as evidence; do not call them "
        "unverified or rumours. They show what the price and filings did, not why. State in one "
        f"sentence in {field} whether they changed your scenario probabilities and why; no adjustment is required."
        if lang == "en" else
        '使用规则：以上是已核实的行情和申报事实，可以直接作为证据引用，不得称为"未核实"或"传闻"。'
        f"它们只说明价格和申报发生了什么，不说明原因。请在 {field} 中用一句话写明："
        "这些事实是否改变了你的情景概率，以及理由；不要求必须调整。"
    )
    wrapper = f"\n\n{HEADERS[lang]}\n{EXPECTED_FACTS}"
    system, data = (message.content for message in prompts[role])
    assert wrapper in data and wrapper not in system
    assert rule in system and rule not in data
    assert data.replace(wrapper, "", 1) == baseline[role][1].content
    assert system.replace("\n" + rule, "", 1) == baseline[role][0].content
    assert "Fictional publisher" not in system + data
    if module is rm:
        assert prompts["Research Manager Prior"] == baseline["Research Manager Prior"]
        assert all(HEADERS[lang] not in m.content for m in prompts["Research Manager Prior"])
        assert data.index(HEADERS[lang]) > data.index("News vs Fundamentals Report Cross-Check")
    else:
        assert data.index(HEADERS[lang]) > data.index("Fictional event calendar")
    assert "**Rating Scale**" in system


@pytest.mark.parametrize("lang", ["en", "zh-CN"])
@pytest.mark.parametrize("module", [rm, pm])
def test_managers_prompts_are_identical_without_fact_sections(monkeypatch, lang, module):
    empty = _capture_manager(monkeypatch, module, lang, None)
    for shared_news in ("", "## Recent 7 days\n- Fictional media only\nCoverage metrics: sample"):
        actual = _capture_manager(monkeypatch, module, lang, shared_news)
        assert actual == empty
        assert all(HEADERS[lang] not in message.content for prompt in actual.values() for message in prompt)
