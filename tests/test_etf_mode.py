"""Test suite for ETF Analysis Mode across all subsystems:
- ETF identification and routing
- ETF benchmark auto-switching and cash benchmark (DTB3)
- ETF fundamentals tool & PIT SEC N-PORT data
- Event calendar with macro releases, reconstitutions, and top constituent earnings
- Market breadth indicator (QQEW/QQQ)
- Macro fear (VIXCLS) and recession risk in sentiment
- Zero-holding staging plan and shares execution
- Portfolio classifications ("index_etf") and Look-through exposure
"""

import unittest
from unittest.mock import MagicMock, patch

from tradingagents.agents.context import is_etf_instrument
from tradingagents.agents.decision_contract import order_from_decision
from tradingagents.agents.schemas import PortfolioDecisionContract, PortfolioRating, TargetType
from tradingagents.benchmark import benchmark_estimate, render_benchmark
from tradingagents.dataflows.portfolio_valuation import (
    compute_look_through_exposure,
    holding_classification,
)

try:
    import pytest
    integration_test = pytest.mark.integration
except ImportError:
    def integration_test(fn):
        return fn


class TestETFMode(unittest.TestCase):

    def test_is_etf_instrument_detection(self):
        # 1. Configured etf_tickers
        self.assertTrue(is_etf_instrument("QQQ", config={"etf_tickers": ["QQQ", "SPY"]}))
        self.assertTrue(is_etf_instrument("SPY", config={"etf_tickers": ["QQQ", "SPY"]}))
        self.assertFalse(is_etf_instrument("AAPL", config={"etf_tickers": ["QQQ", "SPY"]}))

        # 2. Configured is_etf flag
        self.assertTrue(is_etf_instrument("CUSTOM", config={"is_etf": True}))

        # 3. Identity quote_type == 'ETF'
        self.assertTrue(is_etf_instrument("UNKNOWN", identity={"quote_type": "ETF"}))
        self.assertFalse(is_etf_instrument("UNKNOWN", identity={"quote_type": "EQUITY"}))

    @integration_test
    def test_etf_benchmark_switch_and_dual_benchmark(self):

        # When analyzing QQQ with default benchmark QQQ, it switches to SPY and DTB3
        est = benchmark_estimate("2026-10-16", config={"benchmark_ticker": "QQQ", "etf_benchmark": "SPY"}, target_ticker="QQQ")
        self.assertEqual(est["ticker"], "SPY")

        self.assertIn("risk_free_rate", est)
        self.assertEqual(est["risk_free_rate"]["ticker"], "DTB3")
        self.assertIn("target_historical_percentiles", est)
        p10 = est["target_historical_percentiles"]["p10"]
        p50 = est["target_historical_percentiles"]["p50"]
        p90 = est["target_historical_percentiles"]["p90"]
        self.assertTrue(p10 < p50 < p90)

        rendered = render_benchmark(est)
        self.assertIn("SPY", rendered)
        self.assertIn("DTB3", rendered)
        self.assertIn("Target QQQ Historical 60-Day Return Distribution", rendered)

    def test_portfolio_classification_index_etf(self):
        # Built-in or configured index_etf
        cat, src = holding_classification("QQQ", "2026-10-16", {})
        self.assertEqual(cat, "index_etf")

        # Explicit configured index_etf
        cat_custom, _ = holding_classification("MYETF", "2026-10-16", {"portfolio_classifications": {"MYETF": "index_etf"}})
        self.assertEqual(cat_custom, "index_etf")

    def test_zero_position_staging_order_resolution(self):
        decision = PortfolioDecisionContract(
            rating=PortfolioRating.BUY,
            target_type=TargetType.WEIGHT,
            target_value=0.10,  # 10% target weight
            horizon_days=60,
            one_line_reason="Strong technical breakout and positive fund flows",
            executive_summary="Initiate position in 2 tranches on dips.",
            investment_thesis="Sound fundamentals.",
            tranches=2,
        )
        state = {
            "current_position_quantity": 0,
            "portfolio_valuation": {
                "instrument_price": 500.0,
                "total_assets": 100000.0,
            },
        }
        order = order_from_decision(decision, state)
        # First tranche should be 10% / 2 = 5% of $100,000 = $5,000 / $500 = 10 shares
        self.assertEqual(order.action, "BUY")
        self.assertEqual(order.order_quantity, 10)
        self.assertIn("分批建仓", order.explanation)
        self.assertIn("首批折算执行 10 股", order.explanation)

    def test_look_through_exposure_computation(self):
        valuation = {
            "as_of_date": "2026-10-16",
            "currency": "USD",
            "cash": 45000.0,
            "total_assets": 100000.0,
            "instrument_price": 500.0,
            "semiconductor_weight": 0.05,
            "technology_weight": 0.10,
            "positions": [
                {
                    "ticker": "MU",
                    "quantity": 5,
                    "price": 1000.0,
                    "market_value": 5000.0,
                    "weight": 0.05,
                    "classification": "semiconductor",
                },
                {
                    "ticker": "AAPL",
                    "quantity": 25,
                    "price": 200.0,
                    "market_value": 5000.0,
                    "weight": 0.05,
                    "classification": "technology",
                },
                {
                    "ticker": "QQQ",
                    "quantity": 0,
                    "price": 500.0,
                    "market_value": 0.0,
                    "weight": 0.0,
                    "classification": "index_etf",
                },
            ],
        }
        order = {
            "action": "BUY",
            "order_quantity": 20,
            "position_after": 20,
        }

        # Invented constituent weights for a fictional index fund; the code under test must work from
        # whatever holdings it is given, so no real fund file is needed.
        holdings = [
            {"ticker": "NVDA", "name": "Chip Co A", "weight": 0.10},
            {"ticker": "AVGO", "name": "Chip Co B", "weight": 0.05},
            {"ticker": "AAPL", "name": "Device Co", "weight": 0.08},
        ]
        with patch("tradingagents.dataflows.vendors.etf.get_etf_holdings", return_value=holdings):
            lt_table = compute_look_through_exposure(valuation, "QQQ", "2026-10-16", order=order)
        self.assertIn("ETF Look-Through 组合穿透暴露分析", lt_table)
        self.assertIn("AVGO", lt_table)
        self.assertIn("半导体行业 (Semiconductor", lt_table)
        self.assertIn("信息技术行业 (Technology)", lt_table)
        self.assertIn("买入前穿透总权重", lt_table)
        self.assertIn("买入后穿透总权重", lt_table)
        self.assertIn("候选档位: 1 股", lt_table)
        self.assertIn("候选档位: 2 股", lt_table)


    @integration_test
    def test_market_breadth_indicator(self):
        from tradingagents.agents.analysts.market_analyst import _get_market_breadth_indicator
        breadth = _get_market_breadth_indicator("QQQ", "2026-10-16")
        self.assertIn("Market Breadth Indicator: QQEW", breadth)
        self.assertIn("Relative Strength", breadth)

    @integration_test
    def test_vix_indicator_fetch(self):
        from tradingagents.agents.analysts.sentiment_analyst import fetch_vix_indicator
        vix = fetch_vix_indicator("2026-10-16")
        self.assertIn("Latest VIX", vix)
        self.assertIn("1-Year Historical Percentile", vix)

    @integration_test
    def test_etf_fundamentals_tool(self):
        from tradingagents.agents.tools import etf_fundamentals
        report = etf_fundamentals.invoke({"ticker": "QQQ", "curr_date": "2026-10-16"})
        self.assertIn("QQQ ETF 基本面与持仓深度分析", report)
        self.assertIn("前十大成分股持仓与个股估值分布", report)
        self.assertIn("加权 Trailing P/E", report)
        self.assertIn("股权风险溢价 (ERP)", report)
        self.assertIn("申报滞后天数", report)

    @integration_test
    def test_event_calendar_etf(self):
        from tradingagents.dataflows.event_calendar import get_event_calendar
        cal = get_event_calendar("QQQ", "2026-10-16")
        self.assertIn("EARNINGS NVDA (权重 7.6%)", cal)
        self.assertIn("INDEX_REBALANCE QQQ", cal)
        self.assertIn("Nasdaq-100 Annual Reconstitution", cal)


    def test_pending_conditional_order(self):
        decision = PortfolioDecisionContract(
            rating=PortfolioRating.BUY,
            target_type=TargetType.WEIGHT,
            target_value=0.06,  # 6% target weight, split into 2 tranches -> 3.0% each ($300)
            horizon_days=60,
            one_line_reason="Buy on macro clarity",
            executive_summary="等待财报落地且价格回调至 480 美元后再执行建仓，最早执行日期 2026-10-25。",
            investment_thesis="Sound tech fundamentals.",
            tranches=2,
        )
        state = {
            "current_position_quantity": 0,
            "portfolio_valuation": {
                "instrument_price": 500.0,  # 1 share = $500 (5% weight), which is 1.67x planned 3% (> 1.25x)
                "total_assets": 10000.0,
            },
        }
        order = order_from_decision(decision, state)
        self.assertEqual(order.action, "PENDING")
        self.assertEqual(order.order_quantity, 1.0)
        self.assertEqual(order.planned_quantity, 1)
        self.assertEqual(order.earliest_execution_date, "2026-10-25")
        self.assertTrue(order.rounding_affected)
        self.assertIn("条件单 (PENDING)", order.explanation)

    def test_expense_ratio_normalization(self):
        from tradingagents.dataflows.vendors.etf import get_etf_fundamentals
        # Mock yfinance ticker info with percentage point netExpenseRatio 0.0945 (meaning 0.0945%)
        with patch("tradingagents.dataflows.vendors.etf.yf.Ticker") as mock_ticker:
            mock_inst = MagicMock()
            mock_inst.info = {
                "netExpenseRatio": 0.0945,  # 0.0945%
                "totalAssets": 500_000_000_000,
                "trailingPE": 28.0,
                "forwardPE": 24.0,
            }
            mock_ticker.return_value = mock_inst
            res = get_etf_fundamentals("SPY", "2026-10-21")
            self.assertAlmostEqual(res["expense_ratio"], 0.000945, places=5)
            self.assertTrue(res["expense_ratio"] < 0.005)

    def test_cross_etf_validation(self):
        from tradingagents.dataflows.vendors.etf import validate_cross_etf_holdings
        # Polluted holdings where QQQ has exact same AAPL weight as SPY
        polluted_holdings = [
            {"ticker": "NVDA", "weight": 0.07927084},
            {"ticker": "AAPL", "weight": 0.07551917},
            {"ticker": "MSFT", "weight": 0.05977343},
        ]
        from datetime import date

        with patch("tradingagents.dataflows.vendors.etf._fetch_ssga_spy_official_holdings") as mock_spy:
            mock_spy.return_value = {
                "holdings": [
                    {"ticker": "NVDA", "weight": 0.07927084},
                    {"ticker": "AAPL", "weight": 0.07551917},
                    {"ticker": "MSFT", "weight": 0.05977343},
                ]
            }
            warns = validate_cross_etf_holdings("QQQ", polluted_holdings, date.today().isoformat())
            self.assertTrue(any("跨 ETF 数据污染校验异常" in w for w in warns))


if __name__ == "__main__":
    unittest.main()

