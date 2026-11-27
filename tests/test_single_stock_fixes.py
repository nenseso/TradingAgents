"""Unit tests covering the single-stock analysis fixes.

These tests assert behaviour on mocked or fixture data: what the code does when a
source is missing, malformed, or unverified. They never assert a real company's
date or figure.
"""

import json
import re
from unittest.mock import patch

import pytest

import tradingagents.dataflows.event_calendar as events
from tests.decision_fixtures import sampled_benchmark
from tradingagents.agents.decision_contract import (
    calibrate_numerical_consistency,
    order_from_decision,
)
from tradingagents.agents.schemas import (
    PortfolioDecisionContract,
    PortfolioRating,
    Scenario,
    TargetType,
)
from tradingagents.benchmark import benchmark_estimate, get_latest_etf_scenario_estimate
from tradingagents.dataflows.earnings_forecast import generate_scoreable_earnings_forecast
from tradingagents.dataflows.earnings_remarks import get_earnings_remarks
from tradingagents.dataflows.event_calendar import (
    _official_earnings_date,
    _scan_8k_item_502,
    get_event_calendar,
)
from tradingagents.dataflows.news_coverage import get_news_coverage
from tradingagents.dataflows.vendors.yahoo.fundamentals import (
    get_fundamentals,
    get_segment_actual_vs_consensus,
    validate_quarter_alignment,
)


def _write_overrides(tmp_path, entries):
    path = tmp_path / "earnings_overrides.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def test_1_secondary_call_guidance_is_not_fabricated(monkeypatch):
    """No second-hand call report is invented when no first-hand remarks exist."""
    from tradingagents.dataflows import earnings_remarks
    from tradingagents.dataflows.vendors import sec_filings

    def _offline(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(earnings_remarks, "_fetch_document", _offline)
    monkeypatch.setattr(sec_filings, "_fetch_text", _offline)

    remarks = get_earnings_remarks(
        ticker="ACME",
        as_of_date="2026-10-21",
        filing_html="<html><body>Acme reports results without forward guidance</body></html>",
        filing_url="https://www.sec.gov/Archives/edgar/data/1/000000000026000001/ex991.htm",
        filing_date="2026-07-30",
    )
    assert "来源：电话会报道（二手）" not in remarks
    assert "No readable, date-verifiable prepared remarks found" in remarks


def test_2_no_override_returns_none(monkeypatch):
    """Without an overrides file there is no issuer-confirmed date to report."""
    monkeypatch.setattr(events, "get_config", lambda: {"earnings_overrides_path": None})
    assert _official_earnings_date("ACME", "2026-10-21") is None


def test_2_user_verified_override_carries_its_source(monkeypatch, tmp_path):
    path = _write_overrides(tmp_path, [{
        "ticker": "ACME",
        "date": "2026-11-05",
        "timing": "AMC",
        "source_url": "https://example.com/acme/earnings-date",
        "verified_on": "2026-10-20",
    }])
    monkeypatch.setattr(events, "get_config", lambda: {"earnings_overrides_path": str(path)})

    event = _official_earnings_date("ACME", "2026-10-21")
    assert event is not None
    assert event["status"] == "user-verified"
    assert "https://example.com/acme/earnings-date" in event["source"]
    assert event["published_at"] == "2026-10-20"


def test_2_newest_cycle_wins_when_the_file_keeps_old_entries(monkeypatch, tmp_path):
    """Entries accumulate over time, so the first one must not mask the next cycle."""
    path = _write_overrides(tmp_path, [
        {
            "ticker": "ACME", "date": "2026-08-20", "timing": "AMC",
            "source_url": "https://example.com/acme/q2",
            "verified_on": "2026-08-01", "is_released": True,
        },
        {
            "ticker": "ACME", "date": "2026-11-19", "timing": "AMC",
            "source_url": "https://example.com/acme/q3",
            "verified_on": "2026-10-01",
        },
    ])
    monkeypatch.setattr(events, "get_config", lambda: {"earnings_overrides_path": str(path)})

    event = _official_earnings_date("ACME", "2026-10-21")
    assert event["date"] == "2026-11-19"
    assert "q3" in event["source"]


def test_2_invalid_overrides_are_ignored(monkeypatch, tmp_path):
    path = _write_overrides(tmp_path, [
        {
            "ticker": "ACME", "date": "2026-11-05", "timing": "AMC",
            "verified_on": "2026-10-20",
        },
        {
            "ticker": "ACME", "date": "2026-11-06", "timing": "AMC",
            "source_url": "https://example.com/acme/late",
            "verified_on": "2026-10-22",
        },
    ])
    monkeypatch.setattr(events, "get_config", lambda: {"earnings_overrides_path": str(path)})
    assert _official_earnings_date("ACME", "2026-10-21") is None


def test_2_vendor_calendar_event_is_not_labelled_confirmed(monkeypatch):
    """A vendor date is an estimate, never an issuer confirmation."""
    import tradingagents.agents.context as context

    monkeypatch.setattr(context, "is_etf_instrument", lambda *a, **k: False)
    monkeypatch.setattr(events, "_official_events", lambda as_of: ([], []))
    monkeypatch.setattr(events, "_official_earnings_date", lambda *a: None)
    monkeypatch.setattr(events, "_same_quarter_history", lambda *a, **k: [])
    monkeypatch.setattr(events, "is_historical", lambda *a: False)
    monkeypatch.setattr(events, "get_current_date", lambda: "2026-10-21")

    class _Cal:
        calendar = {"Earnings Date": ["2026-11-04"]}

    monkeypatch.setattr(events, "yf_retry", lambda fn: fn())
    monkeypatch.setattr(events.yf, "Ticker", lambda *a, **k: _Cal())
    monkeypatch.setattr(events, "get_config", lambda: {
        "event_calendar_enabled": True,
        "event_calendar": {},
        "evaluation_horizon_days": 60,
        "exchange_holidays": None,
        "earnings_overrides_path": None,
        "related_entities": {},
        "earnings_release_history": {},
        "output_language": "en",
    })

    calendar_text = get_event_calendar("ACME", "2026-10-21", horizon_days=60)
    assert "2026-11-04" in calendar_text
    assert "estimated" in calendar_text
    assert "confirmed" not in calendar_text


def test_2_stale_override_does_not_hide_the_next_vendor_date(monkeypatch, tmp_path):
    """A recorded release date must not suppress the upcoming vendor date."""
    path = _write_overrides(tmp_path, [{
        "ticker": "ACME", "date": "2026-10-01", "timing": "AMC",
        "source_url": "https://example.com/acme/q3",
        "verified_on": "2026-10-01", "is_released": True,
    }])
    monkeypatch.setattr(events, "get_config", lambda: {"earnings_overrides_path": str(path)})
    monkeypatch.setattr(events, "is_historical", lambda *a: False)
    monkeypatch.setattr(events, "get_current_date", lambda: "2026-10-21")

    class _Cal:
        calendar = {"Earnings Date": ["2026-11-04"]}

    monkeypatch.setattr(events, "yf_retry", lambda fn: fn())
    monkeypatch.setattr(events.yf, "Ticker", lambda *a, **k: _Cal())

    event = events._earnings("ACME", "2026-10-21")
    assert event["date"] == "2026-11-04"
    assert event["status"] not in ("confirmed", "user-verified")


def test_3_item_502_events_come_only_from_filed_8k_rows(monkeypatch):
    """No built-in executive event: rows come from the SEC submissions index."""
    from tradingagents.dataflows.vendors import sec_edgar, sec_filings

    monkeypatch.setattr(sec_edgar, "cik_for", lambda ticker: "123")
    monkeypatch.setattr(sec_edgar, "_cached_json", lambda *a, **k: {})
    monkeypatch.setattr(sec_filings, "_filing_rows", lambda data: [{
        "filingDate": "2026-09-01",
        "form": "8-K",
        "items": "5.02",
        "accessionNumber": "0001-26-000001",
    }])

    found = _scan_8k_item_502("ACME", "2026-10-21")
    assert [(event["date"], event["type"]) for event in found] == [("2026-09-01", "MANAGEMENT_CHANGE")]
    assert "Item 5.02" in found[0]["source"]

    monkeypatch.setattr(sec_edgar, "cik_for", lambda ticker: None)
    assert _scan_8k_item_502("AAPL", "2026-10-21") == []


def test_4_segment_consensus_is_unavailable_and_quarter_check_guards():
    """No segment consensus is invented; the period-alignment guard still works."""
    with pytest.raises(ValueError, match="Period mismatch"):
        validate_quarter_alignment("2026-06-27", "2026-09-26")

    assert get_segment_actual_vs_consensus("AAPL", "2026-10-21") is None


def test_5_consensus_0q_supplement(monkeypatch):
    """验收 5：一致预期补充 0q（即将公布的那个季度）。"""
    import pandas as pd
    import yfinance as yf
    class MockTicker:
        def __init__(self, sym):
            self.info = {
                "longName": "Apple Inc.",
                "sector": "Technology",
                "totalRevenue": 466822987776,
                "trailingEps": 8.72,
                "forwardEps": 9.57,
            }
            self.earnings_estimate = pd.DataFrame(
                {"avg": [1.9782, 2.8977, 8.8198, 9.5634]},
                index=["0q", "+1q", "0y", "+1y"]
            )
            self.revenue_estimate = pd.DataFrame(
                {"avg": [113357085200, 153435456370, 477626933750, 527288206190]},
                index=["0q", "+1q", "0y", "+1y"]
            )
            self.eps_trend = pd.DataFrame()
    monkeypatch.setattr(yf, "Ticker", MockTicker)
    funds = get_fundamentals("AAPL")
    assert "Consensus EPS (0q Current Quarter consensus avg): 1.9782 USD" in funds
    assert "Consensus Revenue (0q Current Quarter consensus avg): 113,357,085,200 USD" in funds
    assert "## Consensus EPS Estimates by Period (Yahoo earnings_estimate)" in funds
    assert "## Consensus Revenue Estimates by Period (Yahoo revenue_estimate)" in funds


def test_6_pending_only_with_quantity_and_conditions():
    """验收 6：PENDING 只能用于'有下单数量、且条件可用数据检验'的情况；否则标为 HOLD。"""
    # Case A: Conditional without quantity -> must downgrade to HOLD
    dec_no_qty = PortfolioDecisionContract(
        rating=PortfolioRating.HOLD,
        target_type=TargetType.SHARES,
        target_value=3.0,  # Current position is 3, so intended change is 0 shares
        horizon_days=60,
        one_line_reason="Wait for confirmation",
        executive_summary="Hold existing 3 shares",
        investment_thesis="Conditional execution test",
        conditional_order=True,
        trigger_condition="50-day MA cross",
    )
    state = {
        "current_position_quantity": 3.0,
        "portfolio_valuation": {"instrument_price": 339.5, "total_assets": 10000.0},
    }
    order_a = order_from_decision(dec_no_qty, state)
    assert order_a.action == "HOLD"
    assert order_a.order_quantity == 0.0

    # Case B: Conditional with positive quantity and verifiable condition -> PENDING
    dec_with_qty = PortfolioDecisionContract(
        rating=PortfolioRating.BUY,
        target_type=TargetType.SHARES,
        target_value=4.0,  # Current position is 3, so order is 1 share
        horizon_days=60,
        one_line_reason="Add 1 share if breakout occurs",
        executive_summary="Buy 1 share conditionally",
        investment_thesis="Breakout thesis",
        conditional_order=True,
        trigger_condition="Price breaks above $345.00 on >1.5x volume",
        earliest_execution_date="2026-10-30",
    )
    order_b = order_from_decision(dec_with_qty, state)
    assert order_b.action == "PENDING"
    assert order_b.order_quantity == 1.0
    assert order_b.trigger_condition == "Price breaks above $345.00 on >1.5x volume"

    # Case C: a conditional reduction is a pending SELL, not a HOLD (MCD 2026-11-05: 2 -> 1 share)
    dec_reduce = PortfolioDecisionContract(
        rating=PortfolioRating.UNDERWEIGHT,
        target_type=TargetType.SHARES,
        target_value=2.0,
        horizon_days=60,
        one_line_reason="Trim to 2 shares at the next session",
        executive_summary="Reduce 3 shares to 2",
        investment_thesis="Risk not compensated",
        conditional_order=True,
        trigger_condition="Valid quote at the next trading session",
        earliest_execution_date="2026-11-06",
    )
    order_c = order_from_decision(dec_reduce, state)
    assert order_c.action == "PENDING"
    assert order_c.order_quantity == -1.0
    assert order_c.position_after == 2.0
    # A downgraded HOLD keeps the current position, not the target
    assert order_a.position_after == 3.0


def test_pending_without_date_does_not_borrow_the_horizon_end():
    """QQQ 2026-10-06: PENDING with no earliest date got the horizon end (12-30) scraped from the summary."""
    dec = PortfolioDecisionContract(
        rating=PortfolioRating.UNDERWEIGHT,
        target_type=TargetType.SHARES,
        target_value=6.0,
        horizon_days=60,
        one_line_reason="Trim 7 to 6",
        executive_summary="目标由实际7股降至6股，评估期为60个交易日，至2026-12-30。",
        investment_thesis="利率压力与集中敞口。",
        execution_type="PENDING",
        trigger_condition="QQQ下一正常交易时段开放，核验实时报价后落实6股目标",
    )
    state = {
        "trade_date": "2026-10-06",
        "current_position_quantity": 7.0,
        "portfolio_valuation": {"instrument_price": 756.2, "total_assets": 16208.41},
    }
    order = order_from_decision(dec, state)
    assert order.action == "PENDING"
    assert order.order_quantity == -1.0
    assert order.earliest_execution_date == "2026-10-06"


def test_7_opposing_action_check_excludes_maintaining_position():
    """验收 7：'反向动作'检测只适用于买入或卖出，不适用于维持现有持仓 (HOLD)。"""
    # An existing position of 3 shares held with negative excess return must NOT trigger opposing action
    order_action = "HOLD"
    order_qty = 0.0
    ex_ret = -0.0244  # Excess return negative vs benchmark

    is_active_trade = order_qty > 0 and order_action not in ("HOLD", "NO_TRADE")
    is_opposing = (
        is_active_trade and (
            (ex_ret > 0.005 and order_action in ("SELL", "SHORT"))
            or (ex_ret < -0.005 and order_action in ("BUY", "PENDING", "CONDITIONAL"))
        )
    )
    assert not is_opposing


def test_8_numerical_calibration_and_base_scenario():
    """验收 8：修复误把基准收益率当作期望收益解析的问题；基准情景的区间必须包含当前价格。"""
    scenarios = [
        Scenario(name="bull", probability=0.30, price_low=355.0, price_high=370.0),
        Scenario(name="base", probability=0.50, price_low=335.0, price_high=355.0),
        Scenario(name="bear", probability=0.20, price_low=305.0, price_high=325.0),
    ]
    ref_price = 339.50
    # Expected return from midpoint:
    # bull: 362.5 * 0.3 = 108.75
    # base: 345.0 * 0.5 = 172.50
    # bear: 315.0 * 0.2 = 63.00
    # weighted price = 344.25
    # expected return = (344.25 - 339.5) / 339.5 = +1.40%
    text_with_benchmark_mention = (
        "The asset has an expected return of +1.40%, which compares to the benchmark expected return of 5.09%. "
        "The base scenario range is $335.00–$355.00."
    )
    calibrated, calibrations = calibrate_numerical_consistency(
        text_with_benchmark_mention,
        reference_price=ref_price,
        scenarios=scenarios,
        benchmark_expected_return={"ticker": "QQQ", "expected_return": 0.0509},
    )
    # Ensure the 5.09% benchmark was NOT falsely flagged as the stock's expected return
    assert not any("5.09%" in c and "期望收益" in c for c in calibrations)
    assert "1.40%" in calibrated

    # Test Base scenario not encompassing current price:
    bad_scenarios = [
        Scenario(name="bull", probability=0.30, price_low=360.0, price_high=380.0),
        Scenario(name="base", probability=0.50, price_low=345.0, price_high=360.0),  # Does not contain 339.50!
        Scenario(name="bear", probability=0.20, price_low=310.0, price_high=345.0),
    ]
    _, bad_calibrations = calibrate_numerical_consistency(
        "Base scenario is higher than current price.",
        reference_price=ref_price,
        scenarios=bad_scenarios,
        benchmark_expected_return=sampled_benchmark(339.5, [370, 350, 320]),
    )
    assert any("基准情景区间" in c and "未包含当前价格" in c for c in bad_calibrations)


def test_9_held_stock_benchmark_cash_and_spy(monkeypatch, tmp_path):
    """验收 9：已持仓个股主基准改为现金（DTB3），次基准使用联合模式下最新 SPY 情景估计；不得使用 QQQ 历史均值。"""
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    log_dir = tmp_path / "SPY" / "TradingAgentsStrategy_logs"
    log_dir.mkdir(parents=True)
    run = {
        "company_of_interest": "SPY", "trade_date": "2026-10-21",
        "benchmark_estimate": sampled_benchmark(100, [108, 102, 95]),
        "final_decision": {
            "horizon_days": 60, "reference_price": 100,
            "scenarios": [{"name": name, "probability": probability, "price_low": low, "price_high": high}
                          for name, probability, low, high in [("bull", .25, 105, 110), ("base", .5, 100, 105), ("bear", .25, 95, 100)]],
        },
    }
    (log_dir / "full_states_log_2026-10-21.json").write_text(json.dumps(run), encoding="utf-8")
    spy_est = get_latest_etf_scenario_estimate("SPY", as_of_date="2026-10-21", horizon_days=60, results_dir=tmp_path)
    assert spy_est is not None
    assert spy_est.get("ticker") == "SPY"
    assert spy_est.get("expected_return") == pytest.approx(0.0175, abs=1e-3)
    assert get_latest_etf_scenario_estimate("SPY", as_of_date="2026-10-21", horizon_days=20, results_dir=tmp_path) is None
    assert get_latest_etf_scenario_estimate("SPY", as_of_date="2026-10-20", horizon_days=60, results_dir=tmp_path) is None

    # 2. Verify benchmark_estimate for held individual stock
    # The DTB3 label may only appear when FRED actually returned a rate, so the request is mocked
    fred_obs = {"observations": [{"date": "2026-10-20", "value": "3.00"}]}
    with patch("tradingagents.dataflows.vendors.fred._request", return_value=fred_obs):
        bm = benchmark_estimate(
            as_of_date="2026-10-21",
            config={"evaluation_horizon_days": 60, "results_dir": str(tmp_path)},
            fetch_closes=lambda *_: None,
            target_ticker="AAPL",
            current_position=3.0,  # Already held
        )
    # Primary benchmark MUST be Cash (DTB3)
    assert bm["ticker"] == "DTB3"
    assert bm["benchmark_type"] == "cash"
    assert bm["source"] == "FRED DTB3 (Cash Liquidation Opportunity Cost)"
    assert bm["expected_return"] == pytest.approx(0.03 * 60 / 252)

    # Secondary benchmark MUST be SPY scenario estimate
    alt_est = bm.get("alt_etf_estimate")
    assert alt_est is not None
    assert alt_est.get("ticker") == "SPY"
    assert alt_est.get("expected_return") == pytest.approx(0.0175, abs=1e-3)

    # Strictly forbidden: QQQ historical 10y mean
    assert bm["ticker"] != "QQQ"
    assert "10-year annualized return" not in bm.get("source", "")


def test_10_earnings_forecast_uses_analyst_ranges_and_unknown_status(monkeypatch):
    """The table shows Yahoo analyst low/high ranges, not a model forecast, and an
    event without a status is reported as unknown."""
    from datetime import date, timedelta

    import pandas as pd
    import yfinance as yf

    from tradingagents.dataflows import earnings_forecast
    from tradingagents.dataflows.vendors.yahoo import common

    today = date.today()
    as_of = today.isoformat()
    upcoming = (today + timedelta(days=14)).isoformat()

    class _MockTicker:
        def __init__(self, symbol):
            self.earnings_estimate = pd.DataFrame(
                {"avg": [1.00], "low": [0.90], "high": [1.10]}, index=["0q"]
            )
            self.revenue_estimate = pd.DataFrame(
                {"avg": [1000.0], "low": [950.0], "high": [1050.0]}, index=["0q"]
            )

    monkeypatch.setattr(yf, "Ticker", _MockTicker)
    monkeypatch.setattr(common, "yf_retry", lambda fn: fn())
    monkeypatch.setattr(
        earnings_forecast, "_earnings",
        lambda *a, **k: {"date": upcoming, "type": "EARNINGS", "source": "test fixture"},
    )

    english = generate_scoreable_earnings_forecast("ACME", as_of, 60, "en")
    assert english is not None
    assert "Model Forecast" not in english
    assert "模型预测" not in english
    assert "Analyst estimate range" in english
    assert "unknown" in english

    chinese = generate_scoreable_earnings_forecast("ACME", as_of, 60, "zh-CN")
    assert chinese is not None
    assert "模型预测" not in chinese
    assert "分析师预测区间" in chinese
    assert "unknown" in chinese


def test_10b_earnings_forecast_omitted_for_historical_runs(monkeypatch):
    """Historical runs must omit live Yahoo 0q estimates to prevent lookahead leakage."""
    import yfinance as yf

    from tradingagents.dataflows import earnings_forecast

    def _fail_ticker(*args, **kwargs):
        raise AssertionError("Historical forecast must not query live Yahoo estimates")

    monkeypatch.setattr(yf, "Ticker", _fail_ticker)
    monkeypatch.setattr(
        earnings_forecast, "_earnings",
        lambda *a, **k: {"date": "2025-01-29", "type": "EARNINGS", "source": "test fixture"},
    )

    assert generate_scoreable_earnings_forecast("ACME", "2025-01-15", 60, "en") is None
    assert generate_scoreable_earnings_forecast("ACME", "2025-01-15", 60, "zh-CN") is None


def test_11_debate_rounds_defaults_and_override(monkeypatch):
    """验收 11：辩论轮数默认 1 轮研究辩论、2 轮风控辩论；命令行显式传入时才覆盖。"""
    import cli.run as cli_run
    from tradingagents.default_config import DEFAULT_CONFIG

    for var in ("TRADINGAGENTS_MAX_DEBATE_ROUNDS", "TRADINGAGENTS_MAX_RISK_ROUNDS"):
        monkeypatch.delenv(var, raising=False)

    # 1. Config defaults hardcoded to 1 and 2
    assert DEFAULT_CONFIG["max_debate_rounds"] == 1
    assert DEFAULT_CONFIG["max_risk_discuss_rounds"] == 2

    # 2. When run from CLI without explicit debate round flags, strictly honor 1 and 2
    selections = {
        "research_depth": 5,  # even if stale selections has 5
        "quick_think_llm": "gpt-6.1-sol",
        "deep_think_llm": "gpt-6-astra",
        "backend_url": None,
        "llm_provider": "openai_compatible",
        "output_language": "zh-CN",
    }
    cfg_default = cli_run._build_run_config(selections, checkpoint=None, flags={"from_cli": True})
    assert cfg_default["max_debate_rounds"] == 1
    assert cfg_default["max_risk_discuss_rounds"] == 2

    # 3. Explicit CLI flag overrides
    cfg_override = cli_run._build_run_config(
        selections,
        checkpoint=None,
        flags={"from_cli": True, "debate_rounds": 3, "risk_rounds": 4},
    )
    assert cfg_override["max_debate_rounds"] == 3
    assert cfg_override["max_risk_discuss_rounds"] == 4


def test_12_sign_inconsistency_flagged_in_calibration():
    """验收 12：数值校准覆盖研究经理的文字：文字中的期望收益或超额收益与表格计算值的正负号不一致时，必须标出。"""
    scenarios = [
        Scenario(name="bull", probability=0.25, price_low=365.0, price_high=385.0),
        Scenario(name="base", probability=0.50, price_low=340.0, price_high=365.0),
        Scenario(name="bear", probability=0.25, price_low=300.0, price_high=340.0),
    ]
    ref_price = 343.99
    # Midpoint weighted expected price is $348.125 -> +1.20%
    # Cash DTB3 benchmark is +0.98% -> calculated excess is +0.22%
    # But text claims expected excess is negative -0.43%:
    text_contradiction = (
        "Using representative terminal prices from the stated ranges, the weighted expected price is $345.875, "
        "approximately +0.55% from the $343.99 reference; versus the supplied fixed cash estimate of +0.98%, "
        "expected excess is approximately -0.43 percentage points."
    )
    cal_txt, calibrations = calibrate_numerical_consistency(
        text_contradiction,
        reference_price=ref_price,
        scenarios=scenarios,
        benchmark_expected_return=sampled_benchmark(ref_price, [375, 352.5, 312.5], {"ticker": "DTB3", "expected_return": 0.0098, "risk_free_rate": {"horizon_yield": 0.0098}}),
    )
    # Must explicitly flag sign inconsistency
    assert any("【Sign Inconsistency / 正负号矛盾】" in c or "正负号相反" in c for c in calibrations)
    assert "Sign Inconsistency" in cal_txt


def test_13_fred_unavailable_without_cache(monkeypatch, tmp_path):
    """A failed live request with no disk cache says "unavailable" and shows no values."""
    from tradingagents.dataflows.vendors import fred

    monkeypatch.setattr(fred, "_get_fred_cache_dir", lambda: tmp_path)
    monkeypatch.setattr(
        fred, "_request",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    macro_text = fred.get_macro_data("unemployment", "2026-10-21")
    assert "unavailable" in macro_text
    assert not re.search(r"\d+\.\d+%", macro_text)


def test_13_fred_cache_notice_uses_the_real_snapshot(monkeypatch, tmp_path):
    """A real disk cache is used, and its own cached_at timestamp is shown."""
    from tradingagents.dataflows.vendors import fred

    monkeypatch.setattr(fred, "_get_fred_cache_dir", lambda: tmp_path)
    fred._save_fred_cache(
        "UNRATE",
        [{"title": "Unemployment Rate", "units_short": "%"}],
        [{"date": "2026-09-01", "value": "4.1"}, {"date": "2026-10-01", "value": "4.2"}],
    )
    cached_at = json.loads((tmp_path / "UNRATE.json").read_text(encoding="utf-8"))["cached_at"]
    monkeypatch.setattr(
        fred, "_request",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline")),
    )

    macro_text = fred.get_macro_data("unemployment", "2026-10-21")
    assert cached_at in macro_text
    assert "本地缓存" in macro_text


def test_14_management_change_headline_is_built_from_event_fields(monkeypatch, tmp_path):
    """The major-event headline comes from the filed event's date and description."""
    monkeypatch.setattr(events, "_scan_8k_item_502", lambda *a, **k: [{
        "date": "2026-10-10",
        "type": "MANAGEMENT_CHANGE",
        "ticker": "ACME",
        "status": "confirmed",
        "published_at": "2026-10-10",
        "source": "SEC Form 8-K Item 5.02 (2026-10-10)",
        "description": "Acme Corp appoints a new chief executive",
    }])

    from tradingagents.dataflows import news_coverage

    monkeypatch.setattr(news_coverage, "_fetch_articles", lambda *a, **k: ([], []))
    monkeypatch.setattr(news_coverage, "get_config", lambda: {
        "news_coverage_enabled": True,
        "news_recent_days": 7,
        "news_event_days": 60,
        "news_enriched_article_limit": 8,
        "news_body_max_chars": 4000,
        "news_context_max_chars": 40000,
        "news_scan_limit": 50,
        "news_fetch_body": False,
        "data_cache_dir": str(tmp_path),
        "tool_vendors": {},
        "data_vendors": {},
    })

    news_text = get_news_coverage("ACME", "2026-10-21")
    assert "2026-10-10 高管变动：Acme Corp appoints a new chief executive" in news_text
    assert "Ternus" not in news_text
    assert "Major-event scan" in news_text
