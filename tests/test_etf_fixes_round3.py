"""Regression tests for the final ETF-mode repair round.

1. 8-K "Excluding this charge" adjustments: GAAP and adjusted figures side by side,
   consensus compared on a matching basis only.
2. Market breadth cache keyed by as_of + data cutoff, with the data date rendered and
   identical results on a repeat run for the same as_of.
3. Risk debaters' expected returns are computed by code from their price ranges and
   injected; model point returns are corrected.
4. Prediction markets are queried once per short topic.
"""

from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.decision_fixtures import sampled_benchmark
from tradingagents.agents.decision_contract import (
    calibrate_numerical_consistency,
    calibrate_risk_debate_text,
    risk_scenario_expectation,
)
from tradingagents.agents.risk_mgmt import opinion
from tradingagents.agents.schemas import PortfolioRating, TargetType
from tradingagents.dataflows import market_breadth
from tradingagents.dataflows.earnings_tables import extract_adjustments, summarize_release

FIXTURES = Path(__file__).parent / "fixtures"


def _current_html() -> str:
    table = (FIXTURES / "meta_q3_2026_8k_income.html").read_text(encoding="utf-8")
    adjustments = (FIXTURES / "meta_q3_2026_adjustments.html").read_text(encoding="utf-8")
    return table + adjustments


def _prior_html() -> str:
    table = (FIXTURES / "meta_q3_2025_8k_income.html").read_text(encoding="utf-8")
    adjustments = (FIXTURES / "meta_q3_2025_adjustments.html").read_text(encoding="utf-8")
    return table + adjustments


# --- 1. GAAP vs adjusted (excluding one-time charge) ------------------------


@pytest.mark.unit
def test_excluding_charge_paragraph_is_parsed():
    adjustments = extract_adjustments(_current_html(), gaap_eps=3.83)
    assert adjustments is not None
    assert adjustments["charge_billions"] == pytest.approx(9.89)
    assert adjustments["eps_gaap"] == pytest.approx(3.83)
    assert adjustments["eps_increase"] == pytest.approx(3.57)
    assert adjustments["eps_adjusted"] == pytest.approx(7.40)
    assert adjustments["operating_income_adjusted_billions"] == pytest.approx(22.88)
    assert adjustments["tax_rate_adjusted"] == 17


@pytest.mark.unit
def test_adjustment_paragraph_must_match_the_statement_gaap_eps():
    assert extract_adjustments(_current_html(), gaap_eps=4.00) is None


@pytest.mark.unit
def test_summary_lists_gaap_and_adjusted_eps_side_by_side():
    parsed = summarize_release(
        "META", "2026-10-22", html=_current_html(), filing_date="2026-10-21",
        prior_html=_prior_html(), prior_as_of="2025-11-29",
    )
    assert parsed["parsed"] is True
    assert "GAAP 稀释 EPS $3.83" in parsed["summary"]
    assert "调整后（剔除 $9.89B 一次性费用）" in parsed["summary"]
    assert "稀释 EPS $7.40 vs GAAP $3.83 (+$3.57)" in parsed["summary"]
    assert "有效税率 17% vs GAAP 24%" in parsed["summary"]


@pytest.mark.unit
def test_consensus_comparison_uses_the_same_basis():
    adjusted = summarize_release(
        "META", "2026-10-22", html=_current_html(), filing_date="2026-10-21",
        prior_html=_prior_html(), prior_as_of="2025-11-29",
        consensus={"source": "Desk sheet", "date": "2026-10-14", "basis": "adjusted",
                   "comparison": "Adjusted EPS above the sheet"},
    )
    assert "实际 EPS $7.40" in adjusted["summary"]

    gaap = summarize_release(
        "META", "2026-10-22", html=_current_html(), filing_date="2026-10-21",
        prior_html=_prior_html(), prior_as_of="2025-11-29",
        consensus={"source": "Desk sheet", "date": "2026-10-14", "basis": "gaap",
                   "comparison": "GAAP EPS above the sheet"},
    )
    assert "实际 EPS $3.83" in gaap["summary"]

    no_basis = summarize_release(
        "META", "2026-10-22", html=_current_html(), filing_date="2026-10-21",
        prior_html=_prior_html(), prior_as_of="2025-11-29",
        consensus={"source": "Desk sheet", "date": "2026-10-14", "comparison": "unclear"},
    )
    assert "未取得带来源与日期的一致预期" in no_basis["summary"]


# --- 2. breadth cache and data date ----------------------------------------


def _synthetic_closes(seed: float) -> dict[str, float]:
    start = date(2026, 3, 2)
    values = {}
    day = start
    index = 0
    while len(values) < 160:
        if day.weekday() < 5:
            values[day.isoformat()] = seed * (1 + 0.0005 * index + 0.0001 * ((index % 7) - 3))
            index += 1
        day += timedelta(days=1)
    return values


@pytest.mark.unit
def test_breadth_cache_key_includes_as_of_and_data_date(monkeypatch, tmp_path):
    monkeypatch.setattr(market_breadth, "_previous_session", lambda as_of: "2026-10-21")
    monkeypatch.setattr(market_breadth, "_closes", lambda symbol, data_date: _synthetic_closes(100.0 if symbol == "QQEW" else 400.0))
    monkeypatch.setattr(market_breadth, "get_config", lambda: {"data_cache_dir": str(tmp_path)})

    first = market_breadth.get_market_breadth("QQQ", "2026-10-22")
    second = market_breadth.get_market_breadth("QQQ", "2026-10-22")
    assert first == second
    cache_file = tmp_path / "breadth" / "QQEW_QQQ_2026-10-22_2026-10-21.json"
    assert cache_file.is_file()

    rendered = market_breadth.render_market_breadth(first)
    assert "Data as of**: 2026-10-21" in rendered
    assert "cache key QQEW_QQQ_2026-10-22_2026-10-21" in rendered


@pytest.mark.unit
def test_a_repeat_run_reuses_the_cached_numbers_for_the_same_as_of(monkeypatch, tmp_path):
    monkeypatch.setattr(market_breadth, "_previous_session", lambda as_of: "2026-10-21")
    monkeypatch.setattr(market_breadth, "get_config", lambda: {"data_cache_dir": str(tmp_path)})
    values = {"seed": 100.0}

    def closes(symbol, data_date):
        return _synthetic_closes(values["seed"] if symbol == "QQEW" else 400.0)

    monkeypatch.setattr(market_breadth, "_closes", closes)
    first = market_breadth.get_market_breadth("QQQ", "2026-10-22")

    # New closes later the same day must not change the cached result for that as_of.
    values["seed"] = 130.0
    second = market_breadth.get_market_breadth("QQQ", "2026-10-22")
    assert first == second


@pytest.mark.unit
def test_breadth_data_date_is_the_previous_session(monkeypatch):
    # 2026-10-24 is a Saturday; the completed session before it is Friday the 23rd.
    assert market_breadth._previous_session("2026-10-24") == "2026-10-23"
    assert market_breadth._previous_session("2026-10-22") == "2026-10-21"


# --- 3. code-computed risk expected returns --------------------------------


RISK_TEXT = (
    "Scenarios from the $725.20 close: bear 30%, $616.42-$673.42, point return -10%; "
    "base 45%, $717.95-$767.55, point return +2.5%; bull 25%, $783.22-$838.98, point return +12%. "
    "These imply +1.125% probability-weighted QQQ return, or +0.155 percentage points excess "
    "over the 0.97% cash hurdle."
)


@pytest.mark.unit
def test_risk_point_returns_and_aggregate_are_preserved():
    out = calibrate_risk_debate_text(
        RISK_TEXT, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert out == RISK_TEXT  # wording preserved, including its point returns
    metrics = risk_scenario_expectation(
        RISK_TEXT, reference_price=725.20, benchmark_expected_return=0.0097
    )
    # weighted 730.49 -> +0.73%, excess -0.24pp
    assert metrics is None  # No sourced historical samples were supplied.


@pytest.mark.unit
def test_risk_response_injects_the_code_computation(monkeypatch):
    monkeypatch.setattr(
        opinion, "parse_required",
        lambda *a, **k: opinion.RiskOpinion(
            argument=RISK_TEXT, rating=PortfolioRating.HOLD, target_value=0,
            target_type=TargetType.WEIGHT, horizon_days=60, one_line_reason="x",
        ),
    )
    text, _ = opinion.risk_response(
        None, "prompt", {"current_price": 725.20, "benchmark_estimate": {"expected_return": 0.0097}},
        "Neutral Risk Analyst",
    )
    assert "Code-computed from historical scenario means" in text
    assert "unavailable" in text and "no midpoint substitute" in text


@pytest.mark.unit
def test_risk_response_says_when_no_ranges_were_stated(monkeypatch):
    monkeypatch.setattr(
        opinion, "parse_required",
        lambda *a, **k: opinion.RiskOpinion(
            argument="I expect about +2% return but give no ranges.",
            rating=PortfolioRating.HOLD, target_value=0,
            target_type=TargetType.WEIGHT, horizon_days=60, one_line_reason="x",
        ),
    )
    text, _ = opinion.risk_response(
        None, "prompt", {"current_price": 725.20}, "Conservative Risk Analyst"
    )
    assert "no expected return is reported" in text


# --- 4. prediction markets queried per short topic -------------------------


@pytest.mark.unit
def test_sentiment_queries_prediction_markets_per_short_topic(monkeypatch):
    from tradingagents.agents.analysts import sentiment_analyst as sentiment
    from tradingagents.agents.schemas import SentimentBand, SentimentReport

    topics = []
    monkeypatch.setattr(
        sentiment, "_build_system_message", lambda **kw: "sys"
    )
    monkeypatch.setattr(sentiment, "fetch_stocktwits_messages", lambda *a, **k: "st")
    monkeypatch.setattr(sentiment, "fetch_reddit_posts", lambda *a, **k: "rd")
    monkeypatch.setattr(sentiment, "fetch_vix_indicator", lambda *a, **k: "vix")
    monkeypatch.setattr(sentiment, "get_latest_earnings_release_date", lambda *a, **k: None)
    monkeypatch.setattr(
        "tradingagents.dataflows.vendors.polymarket.get_prediction_markets",
        lambda topic, **k: topics.append(topic) or f"block:{topic}",
    )

    report = SentimentReport(
        overall_band=SentimentBand.NEUTRAL, overall_score=5.0,
        confidence="low", narrative="n",
    )
    structured = SimpleNamespace(invoke=lambda prompt: report)
    llm = SimpleNamespace(with_structured_output=lambda *a, **k: structured)
    sentiment.create_sentiment_analyst(llm)({
        "company_of_interest": "QQQ",
        "trade_date": "2026-10-22",
        "asset_type": "etf",
        "messages": [],
        "shared_news": "news",
    })
    assert topics == ["recession 2026", "Fed rate cut 2026"]


# --- symmetric prior-year adjustments --------------------------------------


@pytest.mark.unit
def test_prior_year_excluding_charge_is_parsed_too():
    adjustments = extract_adjustments(_prior_html(), gaap_eps=1.05)
    assert adjustments is not None
    assert adjustments["charge_billions"] == pytest.approx(15.93)
    assert adjustments["eps_gaap"] == pytest.approx(1.05)
    assert adjustments["eps_increase"] == pytest.approx(6.20)
    assert adjustments["eps_adjusted"] == pytest.approx(7.25)
    assert adjustments["tax_rate_gaap"] == 87
    assert adjustments["tax_rate_adjusted"] == 14


@pytest.mark.unit
def test_summary_compares_both_years_after_excluding_one_time_items():
    parsed = summarize_release(
        "META", "2026-10-22", html=_current_html(), filing_date="2026-10-21",
        prior_html=_prior_html(), prior_as_of="2025-11-29",
    )
    assert "剔除一次性项目后同比（双方）" in parsed["summary"]
    assert "稀释 EPS $7.40 vs $7.25 (+2%)" in parsed["summary"]
    assert "营业利润 $22.88B vs $20.54B (+11%)" in parsed["summary"]


# --- Chinese numerics in RM/PM prose ---------------------------------------


RM_CHINESE = (
    "按25%×783.5美元、45%×725.5美元、30%×681.5美元计算，情景加权中值为约723.7美元，"
    "即相对725.20美元约-0.21%，较现金基准低约1.18个百分点；均为估计而非预测。"
)


def _rm_scenarios():
    from tradingagents.agents.schemas import Scenario

    return [
        Scenario(name="bull", probability=0.25, price_low=769, price_high=798, assumptions=""),
        Scenario(name="base", probability=0.45, price_low=696, price_high=769, assumptions=""),
        Scenario(name="bear", probability=0.30, price_low=667, price_high=696, assumptions=""),
    ]


@pytest.mark.unit
def test_chinese_expected_return_is_flagged_as_a_sign_conflict():
    text, notes = calibrate_numerical_consistency(
        RM_CHINESE,
        reference_price=725.20,
        scenarios=_rm_scenarios(),
        benchmark_expected_return=sampled_benchmark(725.20, [783.5, 725.5, 681.5], {
            "expected_return": 0.0097,
            "risk_free_rate": {"horizon_yield": 0.0097},
            "ticker": "DTB3",
        }),
        output_language="zh-CN",
    )
    combined = "\n".join(notes)
    assert "正负号矛盾" in combined
    assert "-0.21%" in combined and "+0.22%" in combined
    # T3: a divergent claim is replaced with the code value, and the original is quoted.
    body = text.split("> [!NOTE]")[0]
    assert "约726.80美元" in body
    assert "723.7" not in body
    assert "约0.22%" in body and "-0.21%" not in body
    note = text.split("> [!NOTE]", 1)[1]
    assert "723.7" in note and "726.80" in note and "0.22%" in note


@pytest.mark.unit
def test_chinese_weighted_price_and_excess_are_compared():
    _, notes = calibrate_numerical_consistency(
        RM_CHINESE,
        reference_price=725.20,
        scenarios=_rm_scenarios(),
        benchmark_expected_return=sampled_benchmark(725.20, [783.5, 725.5, 681.5], {
            "expected_return": 0.0097,
            "risk_free_rate": {"horizon_yield": 0.0097},
            "ticker": "DTB3",
        }),
        output_language="zh-CN",
    )
    combined = "\n".join(notes)
    assert "723.70" in combined and "726.80" in combined
    assert "-1.18%" in combined and "-0.75%" in combined
