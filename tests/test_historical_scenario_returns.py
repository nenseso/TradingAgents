"""Historical scenario means and benchmark windows share one auditable sample set."""

from copy import deepcopy

import pandas as pd
import pytest

from tradingagents.agents.decision_contract import calibrate_numerical_consistency
from tradingagents.agents.scenario_math import compute_scenario_metrics, fill_metric_placeholders
from tradingagents.agents.schemas import Scenario, render_scenarios
from tradingagents.benchmark import _target_history


def inputs():
    scenarios = [
        Scenario(name="bull", probability=.2, price_low=115, price_high=135),
        Scenario(name="base", probability=.5, price_low=95, price_high=115),
        Scenario(name="bear", probability=.3, price_low=80, price_high=95),
    ]
    prior = {
        "returns": [.3, .5, .1, 0, -.2, -.4], "episodes": 6, "since": "2000-01-03",
        "episode_dates": [f"2000-01-{d:02d}" for d in range(3, 9)],
        "end_dates": [f"2000-04-{d:02d}" for d in range(3, 9)], "horizon_days": 60,
    }
    paired = dict(prior, ticker="QQQ", target_returns=prior["returns"],
                  benchmark_returns=[.05, .07, .03, .09, -.01, -.03])
    return scenarios, {
        "ticker": "QQQ", "horizon_days": 60, "expected_return": .99,
        "risk_free_rate": {"horizon_yield": .01}, "state_prior": prior, "paired_benchmark": paired,
    }


def test_group_means_retain_tails_and_apply_identical_weights_to_qqq():
    scenarios, benchmark = inputs()
    metrics = compute_scenario_metrics(scenarios, 100, benchmark)
    # The base samples average 5%, irrespective of their displayed midpoint (105).
    assert metrics["expected_return"] == pytest.approx(.2 * .4 + .5 * .05 + .3 * -.3)
    assert metrics["weighted_price"] == pytest.approx(101.5)
    assert metrics["primary_benchmark_return"] == pytest.approx(.2 * .06 + .5 * .06 + .3 * -.02)
    assert metrics["excess_vs_QQQ"] == pytest.approx(.015 - .036)
    assert metrics["excess_vs_cash"] == pytest.approx(.005)
    assert metrics["scenario_stats"]["bear"]["mean_return"] == pytest.approx(-.3)
    assert metrics["scenario_stats"]["bull"]["mean_return"] == pytest.approx(.4)
    assert metrics["paired_episodes"] == 6
    assert fill_metric_placeholders("QQQ {{BENCHMARK_RETURN}}", metrics, "en") == ("QQQ 3.60%", [])
    # Changing display-only outer bounds cannot change the expected return.
    scenarios[0].price_high = 200
    scenarios[2].price_low = 50
    assert compute_scenario_metrics(scenarios, 100, benchmark) == metrics


@pytest.mark.parametrize("damage", ["no_history", "empty_group", "nonfinite", "gap", "overlap", "probabilities"])
def test_missing_or_invalid_groups_never_fall_back_to_midpoints(damage):
    scenarios, benchmark = inputs()
    if damage == "no_history":
        benchmark.pop("state_prior")
    elif damage == "empty_group":
        benchmark["state_prior"]["returns"] = [.1, 0, -.2]
    elif damage == "nonfinite":
        benchmark["state_prior"]["returns"][0] = float("nan")
    elif damage == "gap":
        scenarios[1].price_high = 110
    elif damage == "overlap":
        scenarios[1].price_high = 120
    else:
        scenarios[0].probability = .3
    assert compute_scenario_metrics(scenarios, 100, benchmark) == {}
    filled, notes = fill_metric_placeholders("{{EXPECTED_RETURN}}", {}, "zh")
    assert filled == "n/a" and "历史样本" in notes[0]


@pytest.mark.parametrize("field,value", [
    ("episode_dates", ["2001-01-01"] * 6), ("end_dates", ["2001-04-01"] * 6),
    ("horizon_days", 59), ("target_returns", [.01] * 6),
    ("benchmark_returns", [.01] * 5), ("benchmark_returns", [.01] * 5 + [None]),
])
def test_incomplete_pairs_do_not_use_the_unconditional_benchmark(field, value):
    scenarios, benchmark = inputs()
    benchmark["paired_benchmark"][field] = value
    metrics = compute_scenario_metrics(scenarios, 100, benchmark)
    assert metrics["expected_return"] == pytest.approx(.015)
    assert "excess_vs_QQQ" not in metrics and "primary_excess_key" not in metrics
    assert metrics["excess_vs_cash"] == pytest.approx(.005)


@pytest.mark.parametrize("language,text", [
    ("zh", "与 DTB3 同期现金收益 1.00% 相比，估计超额为 -2.10 个百分点。相对主基准 QQQ，预期超额收益为 -2.10 个百分点。"),
    ("en", "Compared with the cash yielding 1.00%, expected excess return is -2.10 pp. Versus QQQ, expected excess return is -2.10 pp."),
])
def test_cash_comparison_before_a_qqq_sentence_uses_cash(language, text):
    scenarios, benchmark = inputs()
    result, notes = calibrate_numerical_consistency(
        text, scenarios=scenarios, reference_price=100, benchmark_expected_return=benchmark,
        output_language=language, instrument_aliases=["GOOGL"],
    )
    body = result.split("> [!NOTE]")[0]
    assert "0.50" in body.split("QQQ")[0]
    assert "-2.10" in body.split("QQQ")[1]
    assert notes
    result2, notes2 = calibrate_numerical_consistency(
        body, scenarios=scenarios, reference_price=100, benchmark_expected_return=benchmark,
        output_language=language, instrument_aliases=["GOOGL"],
    )
    assert result2 == body and not notes2


def test_reporting_shows_group_means_and_the_actual_paired_benchmark():
    scenarios, benchmark = inputs()
    class Plan:
        reference_price = 100
        waiting_cost = ""
        change_conditions = []
    plan = Plan()
    plan.scenarios = scenarios
    text = render_scenarios(plan, benchmark, "zh")
    assert "$101.50" in text and "1.50%" in text and "3.60%" in text
    assert "-30.00%" in text and "40.00%" in text
    assert "历史样本均值" in text and "中值" not in text


def test_risk_and_research_notes_share_the_historical_means(monkeypatch):
    from tradingagents.agents.decision_contract import (
        calibrate_research_debate_text,
        risk_scenario_expectation,
    )
    from tradingagents.agents.risk_mgmt import opinion

    _, benchmark = inputs()
    text = "bull 20%, $115-$135; base 50%, $95-$115; bear 30%, $80-$95."
    metrics = risk_scenario_expectation(text, reference_price=100, benchmark_expected_return=benchmark)
    assert metrics["weighted_price"] == pytest.approx(101.5)
    assert metrics["excess_return"] == pytest.approx(-.021)
    note = calibrate_research_debate_text(text, reference_price=100, benchmark_expected_return=benchmark)
    assert "$101.50" in note and "QQQ超额 -2.10" in note and "现金 DTB3超额 0.50" in note
    monkeypatch.setattr(opinion, "parse_required", lambda *a: opinion.RiskOpinion(
        argument=text, rating="Hold", target_type="weight", target_value=0,
        horizon_days=60, one_line_reason="test"))
    rendered, _ = opinion.risk_response(None, "", {"current_price": 100, "benchmark_estimate": benchmark}, "Neutral")
    assert "weighted price $101.50" in rendered
    assert "excess vs QQQ -2.10" in rendered and "excess vs DTB3 +0.50" in rendered


def test_pairing_uses_the_targets_exact_end_date_despite_missing_benchmark_days(monkeypatch):
    dates = pd.bdate_range("2020-01-02", periods=5)
    target = pd.Series([100, 110, 130, 120, 140], index=dates)
    benchmark = pd.Series([200, 210, 220, 240, 260], index=dates, name="QQQ").drop(dates[1])
    prior = {"returns": [.3], "episode_dates": [str(dates[0].date())],
             "end_dates": [str(dates[2].date())], "horizon_days": 2}
    monkeypatch.setattr("tradingagents.benchmark.historical_state_prior", lambda *a: deepcopy(prior))
    _, _, comparison = _target_history(
        lambda *a: target, "GOOGL", dates[-1], str(dates[0].date()), "2020-01-09", 2, benchmark)
    paired = comparison["paired_benchmark"]
    assert paired["end_dates"] == prior["end_dates"]
    assert paired["benchmark_returns"] == pytest.approx([.1])
    assert paired["target_returns"] == [.3]
    # Missing the actual endpoint cannot silently roll the window forward.
    _, _, comparison = _target_history(
        lambda *a: target, "GOOGL", dates[-1], str(dates[0].date()), "2020-01-09", 2, benchmark.drop(dates[2]))
    assert "paired_benchmark" not in comparison
