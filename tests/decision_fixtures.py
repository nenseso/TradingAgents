"""Offline typed targets used by graph and prompt contract tests."""

from tradingagents.agents.schemas import (
    PortfolioDecisionContract,
    ResearchDecisionContract,
    TraderDecisionContract,
)


def sampled_benchmark(reference_price, prices, benchmark=None):
    """Small explicit historical samples for tests of formatting and agent handoffs."""
    from datetime import date, timedelta

    result = dict(benchmark or {})
    n = len(prices)
    prior = {
        "returns": [price / reference_price - 1 for price in prices],
        "episodes": n, "since": "2000-01-03", "horizon_days": 60,
        "episode_dates": [str(date(2000, 1, 3) + timedelta(days=i * 100)) for i in range(n)],
        "end_dates": [str(date(2000, 4, 3) + timedelta(days=i * 100)) for i in range(n)],
    }
    result.update(state_prior=prior, horizon_days=60)
    if result.get("ticker") not in (None, "DTB3") and result.get("expected_return") is not None:
        result["paired_benchmark"] = dict(
            prior, ticker=result["ticker"], target_returns=prior["returns"],
            benchmark_returns=[result["expected_return"]] * n,
        )
    return result


def decision_for(schema, **overrides):
    from tradingagents.agents.risk_mgmt.opinion import RiskOpinion

    fields = {
        "rating": "Hold",
        "target_type": "delta_pct",
        "target_value": 0,
        "horizon_days": 60,
        "one_line_reason": "按证据维持目标。",
    }
    if schema == PortfolioDecisionContract:
        fields.update(executive_summary="摘要", investment_thesis="投资依据")
    elif schema == ResearchDecisionContract:
        fields.update(rationale="研究依据", strategic_actions="按目标调整")
    elif schema == TraderDecisionContract:
        fields.update(reasoning="按目标计算执行")
    elif schema == RiskOpinion:
        fields.update(argument="只回应新增论点。")
    fields.update(overrides)
    return schema.model_validate(fields)
