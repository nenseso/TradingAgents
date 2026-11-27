"""The Portfolio Manager never turns an unavailable benchmark return into 0.

Fictional numbers throughout; the PM's structured parse is mocked, nothing touches the network.
"""
from unittest.mock import MagicMock, patch

import pytest

from tests.decision_fixtures import sampled_benchmark
from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.schemas import (
    PortfolioDecisionContract,
    PortfolioRating,
    Scenario,
    TargetType,
)

pytestmark = pytest.mark.unit

RM_SCENARIOS = [
    {"name": "bull", "probability": 0.3, "price_low": 120.0, "price_high": 140.0, "assumptions": "up"},
    {"name": "base", "probability": 0.5, "price_low": 90.0, "price_high": 120.0, "assumptions": "flat"},
    {"name": "bear", "probability": 0.2, "price_low": 70.0, "price_high": 90.0, "assumptions": "down"},
]
PM_SCENARIOS = [
    Scenario(name="bull", probability=0.1, price_low=120.0, price_high=130.0, assumptions="weak"),
    Scenario(name="base", probability=0.4, price_low=90.0, price_high=120.0, assumptions="flat"),
    Scenario(name="bear", probability=0.5, price_low=60.0, price_high=90.0, assumptions="crash"),
]
BULLISH = [
    Scenario(name="bull", probability=0.7, price_low=120.0, price_high=150.0, assumptions="soar"),
    Scenario(name="base", probability=0.2, price_low=90.0, price_high=120.0, assumptions="rise"),
    Scenario(name="bear", probability=0.1, price_low=60.0, price_high=90.0, assumptions="slip"),
]


def _state(benchmark, lang="zh-CN"):
    return {
        "company_of_interest": "ACME",
        "trade_date": "2026-10-20",
        "output_language": lang,
        "current_position_quantity": 5.0,
        "portfolio_valuation": {"instrument_price": 100.0, "total_assets": 10000.0},
        "benchmark_estimate": sampled_benchmark(100, [140, 105, 70], {"ticker": "QQQ", **benchmark}),
        "research_target": {"scenarios": RM_SCENARIOS, "reference_price": 100.0},
        "investment_plan": "RM Plan",
        "trader_investment_plan": "Trader Plan",
        "risk_debate_state": {
            "history": "", "aggressive_history": "", "conservative_history": "", "neutral_history": "",
            "current_aggressive_response": "", "current_conservative_response": "",
            "current_neutral_response": "", "count": 1,
        },
    }


def _run(decision, state):
    node = create_portfolio_manager(MagicMock())
    with patch("tradingagents.agents.managers.portfolio_manager.parse_required", return_value=decision):
        return node(state)["final_trade_decision"]


def _decision(rating, target, scenarios):
    return PortfolioDecisionContract(
        rating=rating, target_type=TargetType.SHARES, target_value=target, horizon_days=60,
        one_line_reason="Risk trimming", executive_summary="Summary", investment_thesis="Thesis",
        scenarios=scenarios, reference_price=100.0,
    )


def _table_rows(text):
    return [line for line in text.splitlines() if line.startswith(("| 研究经理", "| 投资经理", "| Research Manager", "| Portfolio Manager"))]


# Shared historical samples: +40%, +5%, -30%; RM weights give +8.50%, PM weights give -9.00%.
@pytest.mark.parametrize("lang,na", [("zh-CN", "不可用"), ("en", "N/A")])
def test_comparison_table_shows_unavailable_excess_when_the_benchmark_has_no_return(lang, na):
    text = _run(_decision(PortfolioRating.SELL, 5.0, PM_SCENARIOS), _state({"expected_return": None}, lang))
    rows = _table_rows(text)
    assert len(rows) == 2
    for row in rows:
        assert row.rstrip(" |").endswith(na)
    # the expected returns themselves are still shown; they are not mistaken for excess returns
    assert "8.50%" in rows[0] and "-9.00%" in rows[1]
    assert rows[0].count("8.50%") == 1 and rows[1].count("-9.00%") == 1


def test_comparison_table_numbers_are_unchanged_when_the_benchmark_has_a_return():
    text = _run(_decision(PortfolioRating.SELL, 5.0, PM_SCENARIOS), _state({"expected_return": 0.05}))
    rm_row, pm_row = _table_rows(text)
    # T3/R4: expected returns use format_metric; excess is reported in percentage points.
    assert "8.50% | 3.50 个百分点 |" in rm_row
    assert "-9.00% | -14.00 个百分点 |" in pm_row


def test_no_opposing_action_note_without_a_benchmark_return():
    # strongly positive scenarios but the PM sells: opposing only if there is a benchmark to judge against
    sell = _decision(PortfolioRating.SELL, 3.0, BULLISH)
    without = _run(sell, _state({"expected_return": None}))
    assert "收益反向动作说明" not in without
    with_benchmark = _run(sell, _state({"expected_return": 0.05}))
    assert "收益反向动作说明" in with_benchmark
    assert "PM 最终动作 (SELL) 与自定/沿用情景的预期超额收益" in with_benchmark
