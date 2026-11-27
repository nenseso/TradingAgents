from unittest.mock import Mock

import pandas as pd
import pytest

from tradingagents.agents.decision_contract import failed_final, parse_required
from tradingagents.agents.schemas import (
    PortfolioDecisionContract,
    ResearchDecisionContract,
    TraderDecisionContract,
)
from tradingagents.agents.structured import StructuredParseError
from tradingagents.benchmark import benchmark_estimate
from tradingagents.dataflows.portfolio_valuation import value_portfolio
from tradingagents.execution import resolve_order
from tradingagents.portfolio import PortfolioContext


def fields(**overrides):
    return dict(
        rating="Underweight",
        target_type="delta_pct",
        target_value=-0.25,
        horizon_days=60,
        one_line_reason="估值回归，需要降低敞口。",
        **overrides,
    )


@pytest.mark.parametrize(
    "schema,extra",
    [
        (ResearchDecisionContract, {"rationale": "增长仍在", "strategic_actions": "降低敞口"}),
        (TraderDecisionContract, {"reasoning": "按照目标计算订单"}),
        (
            PortfolioDecisionContract,
            {"executive_summary": "维持部分持仓", "investment_thesis": "证据支持谨慎配置"},
        ),
    ],
)
def test_required_schema_retries_then_fails_without_prose(schema, extra):
    good = schema(**fields(), **extra)
    bound = Mock()
    bound.invoke.side_effect = [ValueError("bad json"), good]
    result = parse_required(bound, "prompt", "test", schema, {"evaluation_horizon_days": 60})
    assert result == good and bound.invoke.call_count == 2
    bound.invoke.side_effect = [ValueError("bad"), ValueError("bad again")]
    with pytest.raises(StructuredParseError):
        parse_required(bound, "prompt", "test", schema, {"evaluation_horizon_days": 60})
    failure = failed_final({"current_position_quantity": 1}, "invalid")
    assert failure["final_rating"] == "PARSE_ERROR"
    assert failure["final_order"]["order_quantity"] == 0
    assert failure["final_order"]["executable"] is False


def test_wrong_horizon_retries_and_is_not_silently_fixed():
    bad = TraderDecisionContract(**{**fields(), "horizon_days": 20}, reasoning="x")
    bound = Mock()
    bound.invoke.return_value = bad
    with pytest.raises(StructuredParseError):
        parse_required(
            bound, "prompt", "Trader", TraderDecisionContract, {"evaluation_horizon_days": 60}
        )
    assert bound.invoke.call_count >= 2


@pytest.mark.parametrize("delta,up,down", [(0.5, 1, 0), (-0.5, -1, 0), (1.5, 2, 1), (-1.5, -2, -1)])
def test_half_share_ties_are_explicit_and_direction_symmetric(delta, up, down):
    assert (
        resolve_order("Hold", 3, target_shares=3 + delta, config={"tie_break": "up"}).order_quantity
        == up
    )
    assert (
        resolve_order(
            "Hold", 3, target_shares=3 + delta, config={"tie_break": "down"}
        ).order_quantity
        == down
    )


def test_weight_target_uses_valuation_and_configured_cap_only():
    order = resolve_order(
        "Buy", 0, target_type="weight", target_value=0.25, total_assets=10000, current_price=100
    )
    assert order.order_quantity == 25
    capped = resolve_order(
        "Buy",
        0,
        target_type="shares",
        target_value=25,
        total_assets=10000,
        current_price=100,
        max_position_weight=0.1,
    )
    assert capped.order_quantity == 10
    assert "weight" in order.explanation and "theoretical" in order.explanation


def test_portfolio_valuation_shared_numbers_and_missing_prices():
    book = PortfolioContext(
        cash=500, positions=[{"ticker": "MU", "quantity": 2}, {"ticker": "MSFT", "quantity": 1}]
    )
    quotes = {"MU": 100, "MSFT": 300}

    def price(ticker, day):
        return {"price": quotes[ticker], "price_date": day, "source": "mock"}

    cfg = {"portfolio_classifications": {"MU": "semiconductor", "MSFT": "technology"}}
    valuation = value_portfolio(book, "2025-01-03", cfg, price)
    assert valuation["total_assets"] == 1000
    assert valuation["positions"][0]["weight"] == 0.2
    assert valuation["semiconductor_weight"] == 0.2
    assert valuation["technology_weight"] == 0.5
    quotes.pop("MU")
    missing = value_portfolio(book, "2025-01-03", cfg, price)
    assert missing["total_assets"] is None
    assert all(row["weight"] is None for row in missing["positions"])


def test_benchmark_is_fixed_config_or_dated_qqq_estimate():
    series = pd.Series([100, 110, 121, 133.1], index=pd.bdate_range("2025-01-01", periods=4))
    result = benchmark_estimate("2025-01-06", {"evaluation_horizon_days": 2}, lambda *a: series)
    assert result["expected_return"] == pytest.approx(0.21)
    assert result["sample_end"] == "2025-01-06" and result["window_count"] == 2
    result = benchmark_estimate("2025-01-02", {"evaluation_horizon_days": 2}, lambda *a: series)
    assert result["expected_return"] is None
    supplied = benchmark_estimate(
        "2025-01-06",
        {"evaluation_horizon_days": 2, "benchmark_expected_return": 0.04},
        lambda *a: (_ for _ in ()).throw(AssertionError("should not fetch")),
    )
    assert supplied["expected_return"] == 0.04 and "configuration" in supplied["source"]


def test_completed_session_bounds_relative_strength_and_benchmark(monkeypatch):
    monkeypatch.setattr("tradingagents.benchmark.get_latest_etf_scenario_estimate", lambda *a, **kw: None)
    monkeypatch.setattr("tradingagents.agents.context.is_etf_instrument", lambda *a, **kw: False)
    dates = pd.bdate_range("2025-01-01", periods=8)
    stock = pd.Series([100, 100, 101, 102, 103, 104, 105, 200], index=dates)
    qqq = pd.Series([100, 100, 101, 101, 102, 102, 103, 200], index=dates)
    valuation = benchmark_estimate(
        "2025-01-10", {"evaluation_horizon_days": 2}, lambda ticker, *_: stock if ticker == "ABC" else qqq,
        target_ticker="ABC", completed_through="2025-01-09",
    )
    assert valuation["sample_end"] == "2025-01-09"
    relative = valuation["relative_strength_5d"]
    assert relative["as_of"] == "2025-01-09"
    assert relative["target_return"] == pytest.approx(.05)
    assert relative["benchmark_return"] == pytest.approx(.03)


def test_stock_exposure_combines_alphabet_share_classes(monkeypatch):
    from tradingagents.dataflows.portfolio_valuation import stock_look_through_exposure

    monkeypatch.setattr("tradingagents.dataflows.vendors.etf.get_etf_holdings_with_source", lambda *a, **kw: (
        [{"ticker": "GOOGL", "weight": .03}, {"ticker": "GOOG", "weight": .02}],
        "Fund snapshot (2025-01-09)", [],
    ))
    valuation = {
        "total_assets": 10_000, "instrument_price": 200,
        "positions": [
            {"ticker": "SPY", "weight": .20, "classification": "index_etf"},
            {"ticker": "SGOV", "weight": .60, "classification": "other"},
        ],
    }
    result = stock_look_through_exposure(valuation, "GOOGL", "2025-01-09")
    assert "可见间接 1.00%" in result and "增加约 2.00%" in result
    assert "GOOG 2.00%, GOOGL 3.00%" in result and "底层披露覆盖 5.0%" in result


def test_strict_decision_cannot_set_its_own_benchmark_return():
    with pytest.raises(ValueError):
        PortfolioDecisionContract(
            **fields(), executive_summary="x", investment_thesis="y", benchmark_expected_return=0.99
        )


def test_missing_sector_can_use_current_profile_but_never_a_historical_one(monkeypatch):
    from tradingagents.dataflows import portfolio_valuation as valuation

    monkeypatch.setattr(valuation, "is_historical", lambda day: False)
    monkeypatch.setattr(
        valuation,
        "get_company_profile",
        lambda ticker: {"sector": "Technology", "industry": "Software"},
    )
    assert valuation.holding_classification("ABC", "2026-10-19", {})[0] == "technology"
    monkeypatch.setattr(valuation, "is_historical", lambda day: True)
    monkeypatch.setattr(
        valuation,
        "get_company_profile",
        lambda ticker: (_ for _ in ()).throw(AssertionError("not historical")),
    )
    assert valuation.holding_classification("ABC", "2025-01-01", {})[0] is None


def test_valuation_price_falls_back_to_unadjusted_close_and_filters_future_rows(monkeypatch):
    from datetime import datetime

    from tradingagents.dataflows import portfolio_valuation as valuation, reference_price as ref

    monkeypatch.setattr(ref, "get_reference_price", lambda *a, **k:
                        ref.ReferencePrice("ACME", None, None, "closed", "Unavailable"))

    seen = {}

    class Company:
        history_metadata = {"currency": "USD"}

        def history(self, **kwargs):
            seen.update(kwargs)
            return pd.DataFrame(
                {"Close": [100, 900, 950]}, index=pd.to_datetime(["2025-01-06", "2025-01-07", "2025-01-08"])
            )

    monkeypatch.setattr(valuation.yf, "Ticker", lambda ticker: Company())
    result = valuation.latest_price("ACME", "2025-01-07", now_utc=datetime.fromisoformat("2025-01-08T20:00:00+00:00"))
    assert seen["auto_adjust"] is False
    assert (
        result["price"] == 100
        and result["price_date"] == "2025-01-06"
        and result["currency"] == "USD"
    )


def test_disabled_execution_never_produces_order():
    from tradingagents.agents.decision_contract import order_from_decision
    from tradingagents.dataflows.config import run_config

    decision = TraderDecisionContract(**fields(), reasoning="降低仓位")
    with run_config({"execution_enabled": False}):
        order = order_from_decision(decision, {"current_position_quantity": 4})
    assert order.order_quantity == 0 and order.action == "NO_TRADE" and order.position_after == 4


def test_without_a_portfolio_a_weight_target_keeps_its_rating_and_places_no_order():
    from tradingagents.agents.decision_contract import order_from_decision

    decision = TraderDecisionContract(
        **{**fields(), "rating": "Buy", "target_type": "weight", "target_value": 0.1}, reasoning="建仓"
    )
    order = order_from_decision(decision, {"current_position_quantity": None, "portfolio_valuation": {}})
    assert order.rating == "Buy" and order.action == "NO_TRADE" and order.order_quantity == 0


def test_a_fractional_delta_on_a_flat_position_is_published_as_a_weight():
    bound = Mock()
    bound.invoke.return_value = TraderDecisionContract(
        **{**fields(), "rating": "Buy", "target_value": 0.5}, reasoning="建仓"
    )
    state = {"evaluation_horizon_days": 60, "current_position_quantity": 0}
    decision = parse_required(bound, "prompt", "test", TraderDecisionContract, state)
    assert decision.target_type.value == "weight" and decision.target_value == 0.5


def test_converted_target_overflow_is_rejected():
    with pytest.raises(ValueError, match="finite"):
        resolve_order("Buy", 1e308, target_type="delta_pct", target_value=1e308)
