

from tests.decision_fixtures import sampled_benchmark
from tradingagents.agents.decision_contract import calibrate_risk_debate_text
from tradingagents.agents.schemas import _extract_change_conditions_from_plan
from tradingagents.dataflows.event_calendar import (
    _estimate_earnings_from_history,
    compute_trading_calendar_end,
)
from tradingagents.dataflows.portfolio_valuation import holding_classification, value_portfolio
from tradingagents.dataflows.vendors.yahoo.fundamentals import compute_point_in_time_valuation_block
from tradingagents.portfolio import PortfolioContext, Position


def test_trading_calendar_end_and_earnings_estimation(monkeypatch):
    # 60 trading days from 2026-10-16 using XNYS (inclusive of as_of)
    end_d = compute_trading_calendar_end("2026-10-16", 60)
    assert end_d == "2027-01-12"
    assert end_d < "2027-01-27"


    # MU historical earnings estimation
    monkeypatch.setattr(
        "tradingagents.dataflows.event_calendar._same_quarter_history",
        lambda *a, **k: ["2022-12-21", "2023-12-20", "2024-12-18", "2025-12-17"]
    )
    est_event = _estimate_earnings_from_history("MU", "2026-10-16")
    assert est_event is not None
    assert est_event["date"] == "2026-12-16"
    assert "未确认" in est_event["status"]
    assert "周三" in est_event["status"]


def test_calibrate_risk_debate_text():
    neutral_text = """
    Using MU’s verified $878.84 reference, my illustrative 60-session scenarios are: bull 25%, $982.97-$1,032.86; base 45%, $875-$982.97; bear 30%, $717.62-$875. Their probability-weighted midpoint is approximately $918.24, implying an estimated 4.48% price return and approximately -0.61 percentage points of expected excess return versus the supplied QQQ historical 60-session mean of 5.09%.
    """
    calibrated = calibrate_risk_debate_text(neutral_text, reference_price=878.84, benchmark_expected_return=0.0509)
    # The analyst's wording is preserved; code values are available separately.
    assert calibrated == neutral_text
    from tradingagents.agents.decision_contract import risk_scenario_expectation
    metrics = risk_scenario_expectation(neutral_text, reference_price=878.84, benchmark_expected_return=0.0509)
    assert metrics is None  # No sourced historical samples were supplied.


def test_extract_change_conditions_from_plan():
    from unittest.mock import Mock
    mock_plan = Mock(
        rationale="1. If HBM3E yield drops below 70%, downgrade rating to SELL.\n2. If capex increases beyond $15B, reduce target price.\n3. Monitor CXMT expansion and DRAM spot pricing closely.",
        investment_thesis="",
        strategic_actions="",
        executive_summary=""
    )
    conditions = _extract_change_conditions_from_plan(mock_plan)
    assert len(conditions) > 0
    assert any("HBM3E" in c for c in conditions)


def test_portfolio_sector_weights_with_fallback():
    cat_mu, _ = holding_classification("MU", "2026-10-16", {})
    assert cat_mu == "semiconductor"
    cat_orcl, _ = holding_classification("ORCL", "2026-10-16", {})
    assert cat_orcl == "technology"
    cat_mcd, _ = holding_classification("MCD", "2026-10-16", {})
    assert cat_mcd == "other"

    pf = PortfolioContext(
        cash=50000.0,
        currency="USD",
        positions=[
            Position(ticker="MU", quantity=2),
            Position(ticker="ORCL", quantity=5),
            Position(ticker="MCD", quantity=10),
        ]
    )
    def mock_fetch(ticker, as_of):
        prices = {"MU": 878.84, "ORCL": 175.0, "MCD": 290.0}
        return {"price": prices[ticker], "price_date": as_of, "currency": "USD"}

    res = value_portfolio(pf, "2026-10-16", {}, fetch_price=mock_fetch)
    assert res["semiconductor_weight"] is not None
    assert res["technology_weight"] is not None
    assert res["semiconductor_weight"] > 0
    assert res["technology_weight"] > 0


def test_point_in_time_valuation_block(monkeypatch):
    mock_release = """
    GAAP net income was $85,288 million, or $74.33 per diluted share.
    Non-GAAP net income was $86,654 million, or $75.52 per diluted share.
    weighted-average common shares outstanding - Diluted | 1,147
    """
    monkeypatch.setattr(
        "tradingagents.dataflows.vendors.sec_filings.get_latest_earnings_release",
        lambda *a, **k: mock_release
    )
    block = compute_point_in_time_valuation_block("MU", "2026-10-16", price=878.84)
    assert "11.82x" in block or "11.8" in block
    assert "11.64x" in block or "11.6" in block
    assert "$1.008T" in block or "1,008" in block


def test_minor_fixes_round(monkeypatch):
    from tradingagents.agents.decision_contract import calibrate_numerical_consistency
    from tradingagents.agents.schemas import Scenario
    from tradingagents.reporting import _header

    # 1. Header Intended line and Rounding Affected
    state = {
        "trade_date": "2026-10-16",
        "final_trade_decision": "**Rating**: Underweight",
        "final_rating": "Underweight",
        "final_decision": {
            "rating": "Underweight",
            "target_type": "delta_pct",
            "target_value": -0.2,
            "horizon_days": 60,
        },
        "final_order": {
            "action": "HOLD",
            "order_quantity": 0,
            "current_quantity": 2.0,
            "requested_target": 1.6,
            "position_after": 2.0,
            "intended_delta": "−20%",
            "effective_action": "HOLD 0 shares",
        },
    }
    header_text = _header("MU", state, {"version": "0.7.0", "config_hash": "test1234"})
    assert "- Intended: Underweight −20% (target 1.6 shares)" in header_text
    assert "| yes |" in header_text
    assert "| Underweight −20% (target 1.6 shares) |" in header_text

    # 2. Numerical consistency calibration on Research Manager text
    scenarios = [
        Scenario(name="bull", probability=0.25, price_low=982.97, price_high=1032.86),
        Scenario(name="base", probability=0.45, price_low=875.0, price_high=982.97),
        Scenario(name="bear", probability=0.30, price_low=717.62, price_high=875.0),
    ]
    rm_rationale = (
        "情景加权中值价格约为 $925.00，期望收益为 +6.50%，低于基准预期。"
    )
    calibrated_text, calibrations = calibrate_numerical_consistency(
        rm_rationale,
        reference_price=878.84,
        scenarios=scenarios,
        benchmark_expected_return=sampled_benchmark(878.84, [1007.915, 928.985, 796.31], {"ticker": "QQQ", "expected_return": .0509}),
    )
    assert len(calibrations) > 0
    assert "数值一致性校准" in calibrated_text
    assert "$908.92" in calibrated_text

    # 3. Calendar end date using XNYS
    assert compute_trading_calendar_end("2026-10-16", 60) == "2027-01-12"
    assert compute_trading_calendar_end("2026-10-21", 60) == "2027-01-15"


    # 4. Earnings date estimation
    monkeypatch.setattr(
        "tradingagents.dataflows.event_calendar._same_quarter_history",
        lambda *a, **k: ["2022-12-21", "2023-12-20", "2024-12-18", "2025-12-17"]
    )
    est = _estimate_earnings_from_history("MU", "2026-10-16")
    assert est is not None
    assert est["date"] == "2026-12-16"
    assert "周三" in est["status"]
    assert "3rd" in est["status"]
