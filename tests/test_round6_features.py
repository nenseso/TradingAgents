

from tests.decision_fixtures import sampled_benchmark
from tradingagents.agents.analysts.sentiment_analyst import tag_outdated_expectations
from tradingagents.agents.decision_contract import calibrate_numerical_consistency
from tradingagents.agents.managers.research_manager import cross_check_news_and_fundamentals
from tradingagents.agents.risk_mgmt.opinion import record_opinion
from tradingagents.agents.schemas import (
    PortfolioDecisionContract,
    PortfolioRating,
    Scenario,
    TargetType,
)
from tradingagents.dataflows.event_calendar import get_event_calendar
from tradingagents.execution import resolve_order
from tradingagents.reporting import _header


def test_tie_break_semantics_and_rounding():
    # 5.0 shares current, target 4.5 -> delta -0.5
    # toward_hold -> executed delta rounds to 0 (holds 5.0)
    res_hold = resolve_order(
        "Hold",
        5.0,
        target_type="shares",
        target_value=4.5,
        config={"rounding": "nearest", "tie_break": "toward_hold", "allow_fractional": False},
    )
    assert res_hold.action == "HOLD"
    assert res_hold.order_quantity == 0.0

    # toward_trade -> executed delta rounds away from 0 (sells 1.0)
    res_trade = resolve_order(
        "Underweight",
        5.0,
        target_type="shares",
        target_value=4.5,
        config={"rounding": "nearest", "tie_break": "toward_trade", "allow_fractional": False},
    )
    assert res_trade.action == "SELL"
    assert res_trade.order_quantity == -1.0


def test_discretion_execution_consistency_and_override_flag():
    from unittest.mock import MagicMock

    from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager

    class MockLLM:
        def invoke(self, messages):
            return MagicMock(content="Option A. We should execute the sell to reduce risk.")

    mock_llm = MockLLM()
    pm_node = create_portfolio_manager(mock_llm, quick_llm=mock_llm)

    state = {
        "company_of_interest": "MU",
        "trade_date": "2026-10-20",
        "current_position_quantity": 5.0,
        "portfolio_valuation": {"instrument_price": 100.0, "total_assets": 10000.0},
        "execution_config": {"rounding": "nearest", "tie_break": "toward_hold", "allow_fractional": False},
        "investment_plan": "RM plan: target 4.5 shares",
        "trader_investment_plan": "Trader: HOLD 0 shares",
        "trader_order": {"action": "HOLD", "order_quantity": 0.0},
        "risk_debate_state": {
            "history": "Debate history",
            "aggressive_history": "",
            "conservative_history": "",
            "neutral_history": "",
            "current_aggressive_response": "",
            "current_conservative_response": "",
            "current_neutral_response": "",
            "count": 3,
        },
    }

    # Simulate PM decision returning Underweight, 4.5 shares
    dec = PortfolioDecisionContract(
        rating=PortfolioRating.UNDERWEIGHT,
        target_type=TargetType.SHARES,
        target_value=4.5,
        horizon_days=60,
        one_line_reason="Trim position",
        executive_summary="Trim exposure to 4.5 shares.",
        investment_thesis="Reduce memory risk.",
    )

    from unittest.mock import patch
    with patch("tradingagents.agents.managers.portfolio_manager.parse_required", return_value=dec):
        res = pm_node(state)

    final_order = res["final_order"]
    # PM chose Option A (Sell 1 share to reach 4 shares)
    assert final_order["action"] == "SELL"
    assert final_order["order_quantity"] == -1.0
    assert final_order["target_quantity"] == 4.0
    # Overrode trader's HOLD
    assert final_order["pm_override"] is True

    # Execution Detail in final_trade_decision must match SELL 1 shares, not HOLD 0 shares
    text = res["final_trade_decision"]
    assert "**Action**: SELL" in text
    assert "**Order Quantity**: -1" in text
    assert "**Execution Detail**: 4.5 shares → theoretical target 4.5 shares → whole-share rung discretion (Option A) → discrete target 4 shares → SELL 1 shares" in text
    # Config was toward_hold, but PM chose toward_trade -> violation tag present
    assert "[违背配置的平局规则: 配置为 toward_hold]" in text


def test_reporting_pm_override_badge_and_role_inversion():
    state = {
        "trade_date": "2026-10-20",
        "final_rating": "Underweight",
        "final_trade_decision": "Decision text",
        "final_order": {
            "action": "SELL",
            "order_quantity": -1.0,
            "position_after": 4.0,
            "requested_target": 4.5,
            "target_quantity": 4.0,
            "rounding_affected": True,
            "pm_override": True,
        },
        "risk_debate_state": {
            "role_inversion_detected": True,
            "role_inversion_details": "Aggressive target (4 shares) < Conservative target (5 shares)",
        },
    }
    hdr = _header("MU", state, {"version": "0.1.0"})
    assert "[PM override]" in hdr
    assert "风控角色立场颠倒警告" in hdr
    assert "Aggressive target (4 shares) < Conservative target (5 shares)" in hdr


def test_scenario_inheritance_and_dual_comparison():
    from unittest.mock import MagicMock, patch

    from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager

    mock_llm = MagicMock()
    pm_node = create_portfolio_manager(mock_llm)

    rm_scenarios = [
        {"name": "bull", "probability": 0.3, "price_low": 120.0, "price_high": 140.0, "assumptions": "AI boom"},
        {"name": "base", "probability": 0.5, "price_low": 90.0, "price_high": 120.0, "assumptions": "Steady"},
        {"name": "bear", "probability": 0.2, "price_low": 70.0, "price_high": 90.0, "assumptions": "Down"},
    ]

    state = {
        "company_of_interest": "MU",
        "trade_date": "2026-10-20",
        "current_position_quantity": 10.0,
        "portfolio_valuation": {"instrument_price": 100.0, "total_assets": 10000.0},
        "benchmark_estimate": sampled_benchmark(100, [140, 105, 70], {"ticker": "QQQ", "expected_return": .05}),
        "research_target": {
            "scenarios": rm_scenarios,
            "reference_price": 100.0,
        },
        "investment_plan": "RM Plan",
        "trader_investment_plan": "Trader Plan",
        "risk_debate_state": {"history": "", "aggressive_history": "", "conservative_history": "", "neutral_history": "", "current_aggressive_response": "", "current_conservative_response": "", "current_neutral_response": "", "count": 1},
    }

    # Case 1: PM defaults to inheriting RM scenarios
    pm_dec_empty = PortfolioDecisionContract(
        rating=PortfolioRating.BUY,
        target_type=TargetType.SHARES,
        target_value=12.0,
        horizon_days=60,
        one_line_reason="Grow",
        executive_summary="Buy more",
        investment_thesis="Good outlook",
    )
    with patch("tradingagents.agents.managers.portfolio_manager.parse_required", return_value=pm_dec_empty):
        res1 = pm_node(state)
        assert len(res1["final_decision"]["scenarios"]) == 3
        assert res1["final_decision"]["scenarios"][0]["name"] == "bull"

    # Case 2: PM adopts different scenarios -> dual comparison rendered
    pm_custom_scenarios = [
        Scenario(name="bull", probability=0.1, price_low=120.0, price_high=130.0, assumptions="Weak"),
        Scenario(name="base", probability=0.4, price_low=90.0, price_high=120.0, assumptions="Flat"),
        Scenario(name="bear", probability=0.5, price_low=60.0, price_high=90.0, assumptions="Crash"),
    ]
    pm_dec_custom = PortfolioDecisionContract(
        rating=PortfolioRating.SELL,
        target_type=TargetType.SHARES,
        target_value=5.0,
        horizon_days=60,
        one_line_reason="Sell down",
        executive_summary="Sell",
        investment_thesis="Pessimistic outlook",
        scenarios=pm_custom_scenarios,
        reference_price=100.0,
    )
    with patch("tradingagents.agents.managers.portfolio_manager.parse_required", return_value=pm_dec_custom):
        res2 = pm_node(state)
        assert "双重情景收益对比 (Scenario Comparison: RM vs PM)" in res2["final_trade_decision"]
        assert "研究经理 (RM)" in res2["final_trade_decision"]
        assert "投资经理 (PM 自定)" in res2["final_trade_decision"]


def test_opposing_excess_return_action_justification():
    from unittest.mock import MagicMock, patch

    from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager

    mock_llm = MagicMock()
    pm_node = create_portfolio_manager(mock_llm)

    # Scenarios give strong positive return (expected return > 15%, excess > 10%)
    bullish_scenarios = [
        Scenario(name="bull", probability=0.7, price_low=120.0, price_high=150.0, assumptions="Soar"),
        Scenario(name="base", probability=0.2, price_low=90.0, price_high=120.0, assumptions="Rise"),
        Scenario(name="bear", probability=0.1, price_low=60.0, price_high=90.0, assumptions="Slight drop"),
    ]
    # But action is SELL 2 shares
    pm_sell = PortfolioDecisionContract(
        rating=PortfolioRating.SELL,
        target_type=TargetType.SHARES,
        target_value=3.0,
        horizon_days=60,
        one_line_reason="Risk trimming",
        executive_summary="Selling",
        investment_thesis="Defensive action",
        scenarios=bullish_scenarios,
        reference_price=100.0,
    )
    state = {
        "company_of_interest": "MU",
        "trade_date": "2026-10-20",
        "current_position_quantity": 5.0,
        "portfolio_valuation": {"instrument_price": 100.0, "total_assets": 10000.0},
        "benchmark_estimate": sampled_benchmark(100, [140, 105, 70], {"ticker": "QQQ", "expected_return": .05}),
        "investment_plan": "RM Plan",
        "trader_investment_plan": "Trader Plan",
        "risk_debate_state": {"history": "", "aggressive_history": "", "conservative_history": "", "neutral_history": "", "current_aggressive_response": "", "current_conservative_response": "", "current_neutral_response": "", "count": 1},
    }
    with patch("tradingagents.agents.managers.portfolio_manager.parse_required", return_value=pm_sell):
        res = pm_node(state)
        assert "收益反向动作说明" in res["final_trade_decision"]
        assert "PM 最终动作 (SELL) 与自定/沿用情景的预期超额收益" in res["final_trade_decision"]


def test_risk_role_inversion_detection():
    state = {
        "current_position_quantity": 5.0,
        "portfolio_valuation": {"instrument_price": 100.0, "total_assets": 10000.0},
    }
    debate = {"count": 2, "recommendations": {}}

    # Aggressive recommends target 4 shares (less than current 5)
    agg_op = {
        "rating": "Underweight",
        "target_type": "shares",
        "target_value": 4.0,
        "horizon_days": 60,
        "one_line_reason": "Be careful",
        "argument": "Aggressive wants to trim",
    }
    debate = record_opinion(debate, "Aggressive", agg_op, state)

    # Conservative recommends target 6 shares (more than Aggressive)
    cons_op = {
        "rating": "Buy",
        "target_type": "shares",
        "target_value": 6.0,
        "horizon_days": 60,
        "one_line_reason": "Buy strong",
        "argument": "Conservative wants to buy",
    }
    debate = record_opinion(debate, "Conservative", cons_op, state)

    assert debate["role_inversion_detected"] is True
    assert "Aggressive target (4 shares) < Conservative target (6 shares)" in debate["role_inversion_details"]


def test_suspicious_earnings_date_estimation():
    from unittest.mock import patch
    # Mock _earnings to return a suspicious event (e.g. Christmas Eve 2026-12-24)
    # and _same_quarter_history to return past Dec dates
    with patch("tradingagents.dataflows.event_calendar._earnings", return_value={
        "date": "2026-12-24",
        "type": "EARNINGS",
        "ticker": "MU",
        "status": "suspicious",
        "published_at": "2026-10-20",
        "source": "Yahoo",
        "reasons": ["date falls on Christmas Eve market early close"],
    }), patch("tradingagents.dataflows.event_calendar._same_quarter_history", return_value=[
        "2023-12-20", "2024-12-18", "2025-12-17"
    ]):
        cal = get_event_calendar("MU", "2026-10-20")
        assert "【可疑 - 建议参考历史规律估算: 2026-12-16 (周三)】" in cal


def test_numerical_calibration_output_language():
    scenarios = [
        {"name": "bull", "probability": 0.5, "price_low": 110.0, "price_high": 130.0},
        {"name": "base", "probability": 0.5, "price_low": 90.0, "price_high": 110.0},
        {"name": "bear", "probability": 0, "price_low": 50.0, "price_high": 90.0},
    ]
    # Weighted price = 110, expected return = 10%
    text = "Our expected return is 25.0%."

    # When language is 'en', no Chinese characters should be in calibration note
    cal_text_en, _ = calibrate_numerical_consistency(
        text,
        reference_price=100.0,
        scenarios=scenarios,
        benchmark_expected_return=sampled_benchmark(100, [120, 100, 70], {"ticker": "DTB3", "expected_return": .05}),
        output_language="en",
    )
    assert "**Numerical Consistency Calibration**:" in cal_text_en
    assert "Stated expected return in text (25.00%) diverges" in cal_text_en
    assert "数值一致性校准" not in cal_text_en


def test_cross_check_news_and_fundamentals():
    news = (
        "Q2 FY27 revenue was $7.75 billion and quarterly EPS of $1.18, "
        "with gross margin of 36.5%."
    )
    fundamentals = (
        "Q2 FY27 Total Revenue: $7.75 billion. "
        "Q2 FY27 Diluted EPS: $1.18. "
        "Q2 FY27 Gross Margin: 36.5%."
    )

    summary = cross_check_news_and_fundamentals(news, fundamentals, "zh-CN")
    assert "[与基本面报告一致]" in summary
    assert "7,750,000,000 USD" in summary
    assert "$1.18" in summary
    assert "36.5%" in summary
    assert "[与基本面报告矛盾]" not in summary
    assert "已被一手来源证实" not in summary

    news_bad = "Q2 FY27 revenue was $12.0 billion."
    summary_bad = cross_check_news_and_fundamentals(news_bad, fundamentals, "zh-CN")
    assert "[与基本面报告矛盾]" in summary_bad


def test_outdated_expectations_tagging():
    # Latest earnings date was 2026-09-23
    text1 = "分析师指出，公司在 2026-06-25 超出分析师预期，但指引偏谨慎。"
    tagged1 = tag_outdated_expectations(text1, "2026-09-23")
    assert "[发布前的旧预期]" in tagged1

    text2 = "发布前超预期的数据不可直接推及本季。"
    tagged2 = tag_outdated_expectations(text2, "2026-09-23")
    assert "[发布前的旧预期]" in tagged2
