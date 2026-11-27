"""Historical same-state prior, its per-range shares, and the options-implied event move."""
import numpy as np
import pandas as pd
import pytest

from tradingagents.agents.scenario_math import prior_band_shares
from tradingagents.agents.schemas import Scenario, _prior_lines
from tradingagents.benchmark import historical_state_prior, render_benchmark
from tradingagents.dataflows.event_calendar import _implied_move_lines, _straddle_move


def _walk(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, n))),
                     index=pd.bdate_range("2000-01-03", periods=n))


def test_prior_returns_are_completed_forward_windows_and_relaxes_when_sparse():
    c = _walk()
    full = historical_state_prior(c, 60, min_episodes=5)
    assert full and full["episodes"] == len(full["returns"]) >= 5 and len(full["deciles"]) == 9
    completed = set(np.round((c.shift(-60) / c - 1).dropna().to_numpy(), 12))
    assert all(round(r, 12) in completed for r in full["returns"])
    sparse = historical_state_prior(c, 60, min_episodes=full["episodes"] + 1)
    assert sparse is None or len(sparse["conditions"]) < len(full["conditions"])
    assert historical_state_prior(c.iloc[:250], 60) is None


def test_band_shares_partition_and_report_gaps():
    scen = [Scenario(name="bear", probability=.3, price_low=80, price_high=98),
            Scenario(name="base", probability=.4, price_low=98, price_high=101),
            Scenario(name="bull", probability=.3, price_low=105, price_high=130)]
    shares = prior_band_shares(scen, 100, [-0.1, -0.02, 0.0, 0.02, 0.06, 0.2])
    assert shares == pytest.approx({"bear": 1 / 6, "base": 2 / 6, "bull": 2 / 6, "unassigned": 1 / 6})


def test_zero_or_infinite_bounds_make_scenario_math_unavailable():
    # The 2026-11-09 rerun wrote open tails as 1e-304 and stored bull as 1e-307-733, giving a -32% "expected return".
    from tradingagents.agents.scenario_math import compute_scenario_metrics
    scen = [Scenario(name="bull", probability=.27, price_low=1e-307, price_high=733.39),
            Scenario(name="base", probability=.28, price_low=662.33, price_high=733.39),
            Scenario(name="bear", probability=.45, price_low=1e-304, price_high=662.33)]
    assert compute_scenario_metrics(scen, 656.10) == {}
    assert prior_band_shares(scen, 656.10, [0.0, 0.1]) == {}


def test_scenario_table_flags_drift_from_history():
    class Plan:
        reference_price = 100.0
        scenarios = [Scenario(name="bull", probability=.2, price_low=105, price_high=130),
                     Scenario(name="base", probability=.5, price_low=98, price_high=101),
                     Scenario(name="bear", probability=.3, price_low=80, price_high=98)]
    prior = {"episodes": 6, "since": "2000-05-10", "returns": [-0.1, -0.03, 0.0, 0.06, 0.1, 0.2]}
    zh = _prior_lines(Plan, {"state_prior": prior}, False)[0]
    assert "基准 17%" in zh and "基准（50% vs 17%）" in zh and "牛市（20% vs 50%）" in zh and "断档" not in zh
    assert "more than 10 pp" in _prior_lines(Plan, {"state_prior": prior}, True)[0]
    assert _prior_lines(Plan, {}, False) == []


def test_benchmark_text_carries_prior_and_mandate():
    text = render_benchmark({
        "output_language": "zh-CN", "target_ticker": "QQQ", "primary_benchmark_type": "cash",
        "expected_return": 0.0095, "source": "FRED DTB3", "risk_free_rate": {"horizon_yield": 0.0095},
        "state_prior": {"conditions": ["close vs 200d SMA: below"], "episodes": 4, "since": "2000-05-10",
                        "deciles": [0.0] * 9, "returns": [-0.1, 0.0, 0.02, 0.2]},
    })
    assert "4 次信号" in text and "50% 跑赢现金" in text and "情景概率先验指令" in text
    assert "远期收益窗口可能重叠" in text and "逐次收益：-10.00%" in text


def test_straddle_move_finds_atm_by_parity():
    calls = pd.DataFrame({"strike": [95, 100, 105], "bid": 0, "ask": 0, "lastPrice": [6.0, 2.5, 0.8]})
    puts = pd.DataFrame({"strike": [95, 100, 105], "bid": 0, "ask": 0, "lastPrice": [0.7, 2.0, 5.5]})
    move, spot, basis = _straddle_move(calls, puts)
    assert spot == pytest.approx(100.5) and move == pytest.approx(4.5 / 100.5) and basis == "last"
    calls[["bid", "ask"]] = [[5.8, 6.2], [2.4, 2.6], [0.7, 0.9]]
    puts[["bid", "ask"]] = [[0.6, 0.8], [1.9, 2.1], [5.4, 5.6]]
    assert _straddle_move(calls, puts)[2] == "mid"


def test_implied_move_skips_historical_runs():
    assert _implied_move_lines("QQQ", "2020-01-02", [{"date": "2020-01-14", "type": "CPI"}]) == []
