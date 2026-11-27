"""Test suite for Joint Comparison Mode (--compare SPY,QQQ) and related features:
1. Cross-ETF data contamination validation (3+ stocks <= 0.3% threshold, soft ratio notes).
2. Internal ranking validation (AVGO < MU in QQQ, omission of top mega-cap constituents).
3. Alphabet (GOOG/GOOGL) multi-share class market cap apportionment (50%).
4. 1-2 Year Daily Return Beta and 60-day reference Beta.
5. Scenario beta anchors (Bull, Base, Bear) calculated via CAPM.
6. Report deduplication and merging for shared news/sentiment.
7. --from-cache version and config hash validation.
8. PENDING conditional order resolution with trigger condition & earliest execution date.
9. Informational 'lack of divergence' flag not altering PM decision logic.
"""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from tradingagents.benchmark import (
    calculate_scenario_beta_anchors,
    compute_historical_betas,
)
from tradingagents.compare_flow import (
    merge_and_deduplicate_reports,
    validate_cached_analyst_reports,
)
from tradingagents.dataflows.portfolio_valuation import compute_look_through_exposure
from tradingagents.dataflows.vendors.etf import (
    ETF_CACHE_CODE_VERSION,
    validate_cross_etf_holdings,
    validate_top_holdings_market_cap_ratio,
)
from tradingagents.execution import OrderResult


class TestCompareModeFeatures(unittest.TestCase):

    def test_cross_etf_contamination_validation(self):
        # Case 1: 3 or more stocks within 0.3% (0.003) -> flags contamination warning
        polluted_holdings = [
            {"ticker": "AAPL", "weight": 0.0700},
            {"ticker": "MSFT", "weight": 0.0650},
            {"ticker": "NVDA", "weight": 0.0600},
        ]
        from datetime import date

        live_date = date.today().isoformat()
        with patch("tradingagents.dataflows.vendors.etf._fetch_ssga_spy_official_holdings") as mock_spy:
            mock_spy.return_value = {
                "holdings": [
                    {"ticker": "AAPL", "weight": 0.0710},  # diff 0.0010 <= 0.003
                    {"ticker": "MSFT", "weight": 0.0660},  # diff 0.0010 <= 0.003
                    {"ticker": "NVDA", "weight": 0.0620},  # diff 0.0020 <= 0.003
                ]
            }
            warns = validate_cross_etf_holdings("QQQ", polluted_holdings, live_date)
            self.assertTrue(any("数据污染" in w or "Contamination" in w for w in warns))

        # Case 2: Only 1 or 2 stocks within 0.3% -> no contamination warning triggered
        clean_holdings = [
            {"ticker": "AAPL", "weight": 0.0890},
            {"ticker": "MSFT", "weight": 0.0780},
            {"ticker": "NVDA", "weight": 0.0850},
        ]
        with patch("tradingagents.dataflows.vendors.etf._fetch_ssga_spy_official_holdings") as mock_spy:
            mock_spy.return_value = {
                "holdings": [
                    {"ticker": "AAPL", "weight": 0.0710},  # diff 0.018 > 0.003
                    {"ticker": "MSFT", "weight": 0.0650},  # diff 0.013 > 0.003
                    {"ticker": "NVDA", "weight": 0.0600},  # diff 0.025 > 0.003
                ]
            }
            warns = validate_cross_etf_holdings("QQQ", clean_holdings, live_date)
            self.assertEqual(len(warns), 0)

    def test_no_ticker_specific_ranking_rule(self):
        # The old rule "AVGO must outweigh MU in QQQ" was a hard-coded stock pair. A holdings file in
        # which one stock outweighs another must not raise a ranking warning for any ETF.
        from tradingagents.dataflows.vendors import etf

        holdings = [
            {"ticker": "NVDA", "weight": 0.085},
            {"ticker": "MU", "weight": 0.045},
            {"ticker": "AVGO", "weight": 0.025},
        ]
        with patch.object(etf, "get_etf_holdings_with_source", return_value=(holdings, "test source (As of 2026-10-19)", [])), \
             patch.object(etf, "validate_cross_etf_holdings", return_value=[]), \
             patch.object(etf, "_get_holding_fundamentals", return_value={}):
            provenance = etf.get_etf_holdings_provenance("QQQ", "2026-10-21")
        self.assertFalse(any("排序" in w or "Ranking" in w for w in provenance["warnings"]))
        self.assertFalse(hasattr(etf, "validate_etf_internal_ranking"))

    def test_goog_multi_share_class_market_cap_apportionment(self):
        # Alphabet GOOG / GOOGL both exist in index; marketCap is company consolidated (~$2T)
        # Apportioning 50% ensures it does not trigger false >50% discrepancy alarm
        top10 = [
            {"ticker": "NVDA", "weight": 0.089, "market_cap": 5.2e12},
            {"ticker": "AAPL", "weight": 0.085, "market_cap": 4.9e12},
            {"ticker": "MSFT", "weight": 0.078, "market_cap": 3.9e12},
            {"ticker": "AMZN", "weight": 0.052, "market_cap": 2.8e12},
            {"ticker": "AVGO", "weight": 0.048, "market_cap": 1.6e12},
            {"ticker": "META", "weight": 0.043, "market_cap": 1.7e12},
            {"ticker": "GOOGL", "weight": 0.032, "market_cap": 2.0e12},
            {"ticker": "GOOG", "weight": 0.030, "market_cap": 2.0e12},
            {"ticker": "TSLA", "weight": 0.028, "market_cap": 1.4e12},
            {"ticker": "COST", "weight": 0.024, "market_cap": 4.4e11},
        ]
        warns = validate_top_holdings_market_cap_ratio(top10)
        # No false alarm on GOOG
        self.assertFalse(any("GOOG" in w and "> 50%" in w for w in warns))

    def test_historical_betas_calculation(self):
        # Construct synthetic prices for SPY and QQQ with realistic return variation
        dates = pd.date_range("2024-01-01", periods=300, freq="B")
        spy_prices = pd.Series([400.0 * (1.0 + 0.005 * (i % 3 - 1)) for i in range(300)], index=dates)
        # QQQ with ~1.2 beta to SPY
        qqq_prices = pd.Series([350.0 * (1.0 + 0.006 * (i % 3 - 1)) for i in range(300)], index=dates)

        def mock_fetch(tkr, start, end):
            return spy_prices if tkr == "SPY" else qqq_prices

        betas = compute_historical_betas(["SPY", "QQQ"], "2025-03-01", benchmark_ticker="SPY", fetch_closes=mock_fetch)
        self.assertEqual(betas["SPY"]["beta_long"], 1.0)
        self.assertEqual(betas["SPY"]["beta_60d"], 1.0)
        self.assertIn("QQQ", betas)
        self.assertIsNotNone(betas["QQQ"]["beta_long"])
        self.assertTrue(0.5 <= betas["QQQ"]["beta_long"] <= 2.0)
        self.assertTrue(0.5 <= betas["QQQ"]["beta_60d"] <= 2.0)

    def test_scenario_beta_anchors(self):
        betas = {
            "SPY": {"beta_long": 1.0, "beta_60d": 1.0},
            "QQQ": {"beta_long": 1.25, "beta_60d": 1.20},
        }
        scenarios = [
            {"name": "bull", "expected_return": 0.08},
            {"name": "base", "expected_return": 0.03},
            {"name": "bear", "expected_return": -0.05},
        ]
        cash_yield = 0.0098  # ~0.98%

        anchors = calculate_scenario_beta_anchors(betas, scenarios, cash_yield=cash_yield, benchmark_ticker="SPY")
        self.assertIn("QQQ", anchors)
        # In bull scenario: R_anchor = 0.0098 + 1.25 * (0.08 - 0.0098) = 0.09755
        expected_bull_anchor = cash_yield + 1.25 * (0.08 - cash_yield)
        self.assertAlmostEqual(anchors["QQQ"]["bull"]["anchor_return"], expected_bull_anchor, places=4)
        # In bear scenario: R_anchor = 0.0098 + 1.25 * (-0.05 - 0.0098)
        expected_bear_anchor = cash_yield + 1.25 * (-0.05 - cash_yield)
        self.assertAlmostEqual(anchors["QQQ"]["bear"]["anchor_return"], expected_bear_anchor, places=4)

    def test_report_deduplication_and_merging(self):
        report_spy = (
            "# Macro & Market News\n"
            "US inflation cooled slightly according to latest CPI release.\n"
            "Fed signals cautious stance toward policy rate adjustments.\n\n"
            "## SPY Specific\n"
            "SPY saw net inflows of $1.2B this week."
        )
        report_qqq = (
            "# Macro & Market News\n"
            "US inflation cooled slightly according to latest CPI release.\n"  # Duplicate!
            "Tech earnings preview shows cloud acceleration.\n\n"
            "## QQQ Specific\n"
            "QQQ saw trading volume above 50-day average."
        )
        merged = merge_and_deduplicate_reports([report_spy, report_qqq], report_type="news")
        self.assertIn("SPY Specific", merged)
        self.assertIn("QQQ Specific", merged)
        # Duplicate line appears only once in the deduplicated stream
        self.assertEqual(merged.count("US inflation cooled slightly according to latest CPI release."), 1)

    def test_from_cache_version_validation(self, tmp_path=None):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            res_dir = Path(tmp_dir)
            spy_rep = res_dir / "SPY" / "2026-10-21" / "reports"
            spy_rep.mkdir(parents=True, exist_ok=True)
            (spy_rep / "market_report.md").write_text("SPY Market", encoding="utf-8")
            (spy_rep / "fundamentals_report.md").write_text("SPY Fundamentals", encoding="utf-8")

            # Case A: Track record with matched config hash
            track_file = res_dir / "runs" / "track_record.jsonl"
            track_file.parent.mkdir(parents=True, exist_ok=True)
            rec = {
                "ticker": "SPY",
                "as_of_date": "2026-10-21",
                "config_hash": "my_valid_hash",
                "version": ETF_CACHE_CODE_VERSION,
            }
            track_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")

            res = validate_cached_analyst_reports("SPY", "2026-10-21", res_dir, current_config_hash="my_valid_hash")
            self.assertIsNotNone(res)
            self.assertIn("fundamentals_report", res)

            # Case B: Incompatible version -> fundamentals report is discarded
            track_file.write_text(json.dumps({"ticker": "SPY", "as_of_date": "2026-10-21", "config_hash": "diff_hash", "version": "0.1.0"}) + "\n", encoding="utf-8")
            res_inval = validate_cached_analyst_reports("SPY", "2026-10-21", res_dir, current_config_hash="new_hash", current_code_version="2.2.0")
            # If invalid, fundamentals report is rejected
            if res_inval:
                self.assertNotIn("fundamentals_report", res_inval)

    def test_pending_conditional_order_resolution(self):
        # OrderResult supports PENDING / CONDITIONAL actions with trigger_condition and earliest_execution_date
        pending_order = OrderResult(
            rating="Hold",
            current_quantity=0.0,
            requested_target=1.0,
            target_quantity=1.0,
            order_quantity=1.0,
            position_after=0.0,
            action="PENDING",
            explanation="Wait for 2026-10-22 META/TSLA earnings release before execution",
            trigger_condition="META and TSLA earnings confirm AI revenue conversion",
            earliest_execution_date="2026-10-23",
        )
        self.assertEqual(pending_order.action, "PENDING")
        self.assertEqual(pending_order.earliest_execution_date, "2026-10-23")
        self.assertIn("AI revenue", pending_order.trigger_condition)

    def test_pure_look_through_unavailable_when_missing(self):
        # When ETF constituent data is missing, display 'unavailable' with reason, no proxy values
        with patch("tradingagents.dataflows.vendors.etf.get_etf_holdings") as mock_holdings:
            mock_holdings.side_effect = Exception("Official issuer feed connection failed")
            valuation = {"total_assets": 100000.0, "positions": []}
            res = compute_look_through_exposure(valuation, "QQQ", "2026-10-21")
            self.assertIn("不可用", res)
            self.assertIn("不使用任何假设替代数值", res)

    def test_beta_unavailable_when_data_missing_never_default_1(self):
        # Requirement 3: When data acquisition fails or days < 30, display 'unavailable' (None), never default to 1.0
        def fake_empty_closes(sym, s, e):
            return pd.Series(dtype=float)

        betas = compute_historical_betas(["SPY", "QQQ"], "2026-10-21", fetch_closes=fake_empty_closes)
        for tkr in ("SPY", "QQQ"):
            self.assertIsNone(betas[tkr]["beta_long"], f"{tkr} beta_long should be None on failure, never 1.0")
            self.assertIsNone(betas[tkr]["beta_60d"], f"{tkr} beta_60d should be None on failure, never 1.0")
            self.assertEqual(betas[tkr]["status"], "unavailable")

        # Also test calculate_scenario_beta_anchors returns unavailable when beta is None
        anchors = calculate_scenario_beta_anchors(betas, [{"name": "bull", "expected_return": 0.08}], cash_yield=0.01)
        self.assertIsNone(anchors["QQQ"]["bull"]["anchor_return"])
        self.assertEqual(anchors["QQQ"]["bull"]["status"], "unavailable")

    def test_common_scenario_table_expected_return_computation(self):
        # Requirement 1 & 2: Expected returns must be strictly computed by code from this run's common scenario table
        from tradingagents.compare_flow import parse_and_compute_common_scenarios
        debate_text = """
        宏观三情景假设：
        - 牛市 (Bull): 概率 30%，SPY 价格区间 820-860 (中点 +9.00%)，QQQ 价格区间 780-830 (中点 +12.00%)
        - 基准 (Base): 概率 50%，SPY 价格区间 760-800 (中点 +2.00%)，QQQ 价格区间 700-750 (中点 +1.50%)
        - 熊市 (Bear): 概率 20%，SPY 价格区间 680-720 (中点 -8.00%)，QQQ 价格区间 600-660 (中点 -14.00%)
        """
        ref_prices = {"SPY": 769.05, "QQQ": 717.63}
        res = parse_and_compute_common_scenarios(debate_text, ["SPY", "QQQ"], ref_prices, cash_yield=0.0098)

        # Check probabilities
        self.assertEqual(res["probabilities"]["bull"], 0.30)
        self.assertEqual(res["probabilities"]["base"], 0.50)
        self.assertEqual(res["probabilities"]["bear"], 0.20)

        # SPY expected return: 0.30*0.09 + 0.50*0.02 + 0.20*(-0.08) = 0.027 + 0.010 - 0.016 = +0.021 (+2.10%)
        spy_exp = res["scenarios"]["SPY"]["exp_return"]
        self.assertAlmostEqual(spy_exp, 0.021, places=3)
        # Check SPY did NOT use old run 3.43%
        self.assertNotEqual(round(spy_exp, 4), 0.0343)
        self.assertIn("30.0%", res["scenarios"]["SPY"]["formula"])

    def test_combination_exposure_matrix_strictly_additive(self):
        # Requirement 6: Combination exposure must be strictly additive by code
        from tradingagents.compare_flow import compute_joint_candidate_exposure_matrix
        val = {
            "total_assets": 10000.0,
            "semiconductor_weight": 0.1000,
            "technology_weight": 0.2000,
            "positions": [],
        }
        ref_prices = {"SPY": 500.0, "QQQ": 500.0}
        scenario_info = {
            "scenarios": {
                "SPY": {"exp_return": 0.025},
                "QQQ": {"exp_return": 0.030},
            }
        }
        # Mock ETF holdings
        with patch("tradingagents.compare_flow.get_etf_holdings") as mock_h:
            # SPY: semi 10%, tech 40%
            # QQQ: semi 30%, tech 60%
            def get_h(tkr, dt):
                if tkr == "SPY":
                    return [{"ticker": "NVDA", "weight": 0.10}, {"ticker": "AAPL", "weight": 0.30}]
                else:
                    return [{"ticker": "NVDA", "weight": 0.30}, {"ticker": "AAPL", "weight": 0.30}]
            mock_h.side_effect = get_h

            matrix = compute_joint_candidate_exposure_matrix(
                ["SPY", "QQQ"], val, ref_prices, scenario_info, "2026-10-21", cash_yield=0.01
            )
            comb_row = next(r for r in matrix["rows"] if "组合方案" in r["option"] or "Combination" in r["option"])

            # Allocation delta per asset = 500 / 10000 = 0.05
            # SPY semi delta: 0.05 * 0.10 = 0.005 (50 bps)
            # QQQ semi delta: 0.05 * 0.30 = 0.015 (150 bps)
            # Additive total semi delta = 50 + 150 = 200 bps
            self.assertEqual(comb_row["semi_delta_bps"], 200)

            # SPY tech delta: 0.05 * 0.40 = 0.020 (200 bps)
            # QQQ tech delta: 0.05 * 0.60 = 0.030 (300 bps)
            # Additive total tech delta = 200 + 300 = 500 bps
            self.assertEqual(comb_row["tech_delta_bps"], 500)

    def test_check_pending_orders_evaluation(self):
        # Requirement 4, 5, 7: Pending orders verification with dates, indicators, and mutex rules
        import tempfile

        from tradingagents.pending_checker import check_pending_orders

        test_orders = {
            "as_of_date": "2026-10-21",
            "orders": [
                {
                    "ticker": "SPY",
                    "action": "PENDING BUY",
                    "shares": 1,
                    "priority": 1,
                    "earliest_execution_date": "2026-10-30",
                    "mutex_rule": "无 (主选标的)",
                    "conditions": [
                        {"indicator": "Close", "operator": ">=", "threshold": 770.0, "description": "收盘价站上 770"},
                    ],
                },
                {
                    "ticker": "QQQ",
                    "action": "PENDING BUY",
                    "shares": 1,
                    "priority": 2,
                    "earliest_execution_date": "2026-10-20",
                    "mutex_rule": "若 SPY 成交则失效",
                    "conditions": [
                        {"indicator": "Close", "operator": ">=", "threshold": 700.0, "description": "收盘价站上 700"},
                    ],
                },
            ]
        }
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "pending_orders.json"
            f.write_text(json.dumps(test_orders), encoding="utf-8")

            # Check as of 2026-10-21:
            # SPY earliest date 2026-10-30 is NOT met
            # QQQ earliest date 2026-10-20 IS met
            res = check_pending_orders(as_of_date="2026-10-21", orders_file=f, print_output=False)
            spy_res = next(o for o in res["orders"] if o["ticker"] == "SPY")
            qqq_res = next(o for o in res["orders"] if o["ticker"] == "QQQ")

            self.assertFalse(spy_res["date_check"]["met"])
            self.assertFalse(spy_res["can_execute"])
            self.assertIn("未满足", spy_res["verdict"])

            self.assertTrue(qqq_res["date_check"]["met"])

    def test_regression_joint_debate_parsing_and_hard_assertions(self):
        # Regression test for Item 1:
        # Base scenario row was previously overwritten by Bear scenario row.
        # SPY Base must be +1.0% to +5.0% (mid +3.00%), QQQ Base -0.5% to +4.5% (mid +2.00%).
        from tradingagents.compare_flow import parse_and_compute_common_scenarios
        debate_text = """
# SPY、QQQ 与现金联合投资研究辩论

**分析基准日：2026-10-21｜评估期限：60 个交易日，至 2027-01-15**

## 一、共同宏观情景与概率

| 情景 | 概率 | 宏观与市场假设 |
|---|---:|---|
| 牛市 Bull | 25% | 通胀和长端利率回落，财报与指引确认盈利和 AI 投入正在转化为收入或利润；风险偏好改善，成长股估值压力缓解。 |
| 基准 Base | 50% | 通胀黏性与经济韧性并存，利率维持偏高；大型公司盈利没有明显恶化，但财报、政策和估值因素造成板块分化与震荡。 |
| 熊市 Bear | 25% | 通胀或收益率重新上行，或大型公司财报与指引不及预期；AI 资本开支回报和融资风险受到更严格审视，估值收缩并伴随风险偏好下降。 |

## 二、各情景收益区间

| 情景 | 资产 | 60 日收益区间 [price_low, price_high] | 区间中点 | 相对现金中点超额 |
|---|---|---:|---:|---:|
| 牛市 Bull | 现金 | [+0.98%, +0.98%] | +0.98% | 0.00 个百分点 |
| 牛市 Bull | SPY | [+7.00%, +12.00%] | +9.50% | +8.52 个百分点 |
| 牛市 Bull | QQQ | [+10.00%, +17.00%] | +13.50% | +12.52 个百分点 |
| 基准 Base | 现金 | [+0.98%, +0.98%] | +0.98% | 0.00 个百分点 |
| 基准 Base | SPY | [+1.00%, +5.00%] | +3.00% | +2.02 个百分点 |
| 基准 Base | QQQ | [−0.50%, +4.50%] | +2.00% | +1.02 个百分点 |
| 熊市 Bear | 现金 | [+0.98%, +0.98%] | +0.98% | 0.00 个百分点 |
| 熊市 Bear | SPY | [−8.00%, −3.00%] | −5.50% | −6.48 个百分点 |
| 熊市 Bear | QQQ | [−11.00%, −6.00%] | −8.50% | −9.48 个百分点 |

## 三、概率加权比较

按上述情景概率和中点计算：

| 资产 | 概率加权 60 日收益中点 | 相对现金基准超额 | 判断 |
|---|---:|---:|---|
| 现金 | +0.98% | 0.00 个百分点 | 收益基准确定性较高，但放弃股票上涨参与。 |
| SPY | +2.50% | +1.52 个百分点 | 模型中点高于现金；但基本面与技术面尚未给出强确认。 |
| QQQ | +2.25% | +1.27 个百分点 | 模型中点略高于现金，但高利率与成长股集中度带来更大的下行情景暴露。 |
"""
        ref_prices = {"SPY": 769.05, "QQQ": 717.63}
        res = parse_and_compute_common_scenarios(debate_text, ["SPY", "QQQ"], ref_prices, cash_yield=0.0098)

        # 1. Verify probabilities
        self.assertEqual(res["probabilities"]["bull"], 0.25)
        self.assertEqual(res["probabilities"]["base"], 0.50)
        self.assertEqual(res["probabilities"]["bear"], 0.25)

        # 2. SPY Scenarios: Base must NOT be overwritten by Bear!
        spy_sc = res["scenarios"]["SPY"]
        self.assertEqual(spy_sc["bull"]["range"], "+7.0% ~ +12.0%")
        self.assertEqual(spy_sc["bull"]["mid"], 0.095)
        self.assertEqual(spy_sc["base"]["range"], "+1.0% ~ +5.0%")
        self.assertEqual(spy_sc["base"]["mid"], 0.030)
        self.assertEqual(spy_sc["bear"]["range"], "-8.0% ~ -3.0%")
        self.assertEqual(spy_sc["bear"]["mid"], -0.055)
        # 0.25*0.095 + 0.50*0.030 + 0.25*(-0.055) = +0.025 (+2.50%)
        self.assertAlmostEqual(spy_sc["exp_return"], 0.0250, places=4)

        # 3. QQQ Scenarios: Base must NOT be overwritten by Bear!
        qqq_sc = res["scenarios"]["QQQ"]
        self.assertEqual(qqq_sc["bull"]["range"], "+10.0% ~ +17.0%")
        self.assertEqual(qqq_sc["bull"]["mid"], 0.135)
        self.assertEqual(qqq_sc["base"]["range"], "-0.5% ~ +4.5%")
        self.assertEqual(qqq_sc["base"]["mid"], 0.020)
        self.assertEqual(qqq_sc["bear"]["range"], "-11.0% ~ -6.0%")
        self.assertEqual(qqq_sc["bear"]["mid"], -0.085)
        # 0.25*0.135 + 0.50*0.020 + 0.25*(-0.085) = +0.0225 (+2.25%)
        self.assertAlmostEqual(qqq_sc["exp_return"], 0.0225, places=4)

        # 4. Hard assertion (a): identical scenarios test
        bad_debate_identical = debate_text.replace("[+1.00%, +5.00%]", "[+7.00%, +12.00%]").replace("+3.00%", "+9.50%")
        with self.assertRaises(ValueError) as cm_ident:
            parse_and_compute_common_scenarios(bad_debate_identical, ["SPY", "QQQ"], ref_prices, cash_yield=0.0098)
        self.assertIn("情景", str(cm_ident.exception))

        # 5. Hard assertion (b): stated return divergence > 0.1 pp test
        bad_debate_divergent = debate_text.replace("+2.50%", "+5.50%")
        with self.assertRaises(ValueError) as cm_div:
            parse_and_compute_common_scenarios(bad_debate_divergent, ["SPY", "QQQ"], ref_prices, cash_yield=0.0098)
        self.assertIn("硬校验失败", str(cm_div.exception))

    def test_validate_and_sanitize_pending_conditions_presatisfied(self):
        # Item 3: A trigger condition that is currently satisfied (e.g. SPY above SMA50)
        # cannot be a trigger condition; code must detect and adjust it.
        from tradingagents.compare_flow import validate_and_sanitize_pending_conditions
        # Construct synthetic OHLCV frame where Close=769.05 and SMA50=767.26 -> Close_vs_SMA50 >= 0 is True
        dates = pd.date_range("2026-08-01", periods=60, freq="B")
        closes = [767.26] * 59 + [769.05]
        mock_df = pd.DataFrame({"Date": dates.astype(str), "Close": closes})
        presatisfied_conds = [
            {"indicator": "Close_vs_SMA50", "operator": ">=", "threshold": 0.0, "description": "站上 50 日均线"},
        ]
        sanitized = validate_and_sanitize_pending_conditions(presatisfied_conds, "SPY", "2026-10-21", 769.05, frame=mock_df)
        # Verified that the pre-satisfied condition was replaced by an unmet forward threshold
        self.assertEqual(len(sanitized), 1)
        self.assertNotEqual(sanitized[0]["indicator"], "Close_vs_SMA50")
        self.assertTrue(sanitized[0]["indicator"] in ("MACD_hist", "Close"))

    def test_merge_and_deduplicate_reports_unified_schema(self):
        # Item 5: Merge into a single cohesive report without '---' raw concatenation
        from tradingagents.compare_flow import merge_and_deduplicate_reports
        rep1 = "# Report A\nEconomic data shows retail resilience.\nInflation continues gradual decline."
        rep2 = "# Report B\nEconomic data shows retail resilience.\nTech sector capital expenditure remains elevated."
        merged = merge_and_deduplicate_reports([rep1, rep2], report_type="news", output_language="zh-CN")
        # Ensure '---' raw concatenation is absent
        self.assertNotIn("---", merged)
        # Ensure single top-level title in output language
        self.assertIn("# 共有宏观与核心成分股新闻研报", merged)
        self.assertEqual(merged.count("Economic data shows retail resilience."), 1)

    def test_from_cache_rejects_corrupted_fundamentals(self):
        # Item 4: Cached fundamentals report with 13.2% GOOG or 46.71% Tech is rejected
        import tempfile

        from tradingagents.compare_flow import validate_cached_analyst_reports
        with tempfile.TemporaryDirectory() as td:
            res_dir = Path(td)
            rep_dir = res_dir / "SPY" / "2026-10-21" / "reports"
            rep_dir.mkdir(parents=True, exist_ok=True)
            (rep_dir / "market_report.md").write_text("SPY Market Report", encoding="utf-8")
            # Corrupted report with 13.2%
            (rep_dir / "fundamentals_report.md").write_text(
                "SPY Fundamentals: Technology 46.71%, reported market-cap-based share of 13.2%", encoding="utf-8"
            )
            # Valid track record
            track = res_dir / "runs" / "track_record.jsonl"
            track.parent.mkdir(parents=True, exist_ok=True)
            track.write_text(json.dumps({"ticker": "SPY", "as_of_date": "2026-10-21", "config_hash": "h", "version": "2.3.0"}) + "\n")

            loaded = validate_cached_analyst_reports("SPY", "2026-10-21", res_dir, current_config_hash="h", current_code_version="2.3.0")
            # Fundamentals report must be rejected
            self.assertIsNotNone(loaded)
            self.assertNotIn("fundamentals_report", loaded)
            self.assertIn("market_report", loaded)


if __name__ == "__main__":
    unittest.main()

