"""Research selection must not use the period whose performance is reported."""

import json
from dataclasses import asdict, replace
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import research_swing
from tradingagents.swing import SwingConfig, run_swing_backtest


def _record(index, development_return, development_dd, validation_return, validation_dd):
    return {"id": index,
            "development": {"return_pct": development_return, "max_drawdown_pct": development_dd},
            "validation": {"return_pct": validation_return, "max_drawdown_pct": validation_dd}}


def test_selection_rejects_risk_breaches_and_ignores_later_returns():
    records = [
        _record(0, 5, -5, 10, -3),
        _record(1, 5, -15, 100, -3),
        _record(2, -1, -5, 200, -3),
        _record(3, 5, -5, 300, -11),
        {**_record(4, 5, -5, 5, -3), "later_return_pct": 1000},
    ]
    assert research_swing.select_candidate(records, 10)["id"] == 0
    assert research_swing.select_candidate(records, 2) is None


def test_candidate_pool_keeps_entry_allocation_and_holding_horizon():
    configs = research_swing.candidates()
    assert len(configs) == len(set(configs)) == 23
    assert all(c.position_fraction == 0.25 and c.max_holding_days <= 20 for c in configs)
    assert SwingConfig(max_holding_days=20) in configs


def test_dynamic_pool_preserves_initial_allocation_and_fifty_percent_cap():
    configs = research_swing.dynamic_candidates()
    assert len(configs) == len(set(configs)) == 6
    assert all(c.strategy == "trend" and c.trend_days == 200
               and c.max_holding_days is None and c.position_fraction == 0.25
               and c.max_position_fraction == 0.5 for c in configs)
    assert {c.target_volatility for c in configs} == {0.04, 0.06, 0.08}
    assert {c.volatility_days for c in configs} == {20, 60}


def test_full_history_pool_and_selector_use_the_entire_period_drawdown():
    configs = research_swing.full_history_candidates()
    assert len(configs) == len(set(configs)) == 48
    assert all(c.trend_days == 200 and c.position_fraction == 0.25
               and c.max_position_fraction == 0.5 and c.max_holding_days is None for c in configs)
    records = [
        {"id": 0, "full_history": {"return_pct": 300, "max_drawdown_pct": -13}},
        {"id": 1, "full_history": {"return_pct": 200, "max_drawdown_pct": -9}},
        {"id": 2, "full_history": {"return_pct": 180, "max_drawdown_pct": -5}},
    ]
    assert research_swing.select_full_history(records, 10)["id"] == 1
    assert research_swing.select_full_history(records, 4) is None


def test_full_history_research_never_resets_at_2020(tmp_path, monkeypatch):
    source = tmp_path / "prices.csv"
    pd.DataFrame({"Date": ["1999-12-01", "2019-12-31", "2026-11-12"]}).to_csv(source, index=False)
    pool = research_swing.full_history_candidates()
    configs = [pool[0], next(c for c in pool if c.drawdown_brake is not None)]
    monkeypatch.setattr(research_swing, "full_history_candidates", lambda: configs)

    def backtest(prices, start, end, config):
        assert start == "2000-01-01" and end == "2026-11-12"
        braked = config.drawdown_brake is not None
        return SimpleNamespace(
            summary={"start": "2000-01-03", "end": end,
                     "return_pct": (195 if config.fee_bps == 5 else 200) if braked else 300,
                     "max_drawdown_pct": -9 if braked else -13,
                     "matched_buy_hold_return_pct": 187},
            daily=pd.DataFrame({"date": [start]}), trades=pd.DataFrame(columns=["action"]),
        )

    monkeypatch.setattr(research_swing, "run_swing_backtest", backtest)
    run = research_swing.full_history_research(source, "2026-11-12", tmp_path / "runs")
    result = json.loads((run / "comparison.json").read_text())
    assert result["analysis_type"] == "full_history_retrospective_optimization"
    assert result["selected_config"]["drawdown_brake"] == 0.06
    assert result["meets_goal"] and result["stress_meets_goal"]
    assert result["robust_goal_count"] == 1
    assert result["evaluation_window"] == ["2000-01-03", "2026-11-12"]


@pytest.mark.parametrize("dynamic", [False, True])
def test_selection_is_saved_before_later_prices_are_evaluated(tmp_path, monkeypatch, dynamic):
    source = tmp_path / "prices.csv"
    pd.DataFrame({"Date": ["1999-12-01", "2014-12-31", "2019-12-31", "2026-11-12"]}).to_csv(source, index=False)
    configs = (research_swing.dynamic_candidates()[:2] if dynamic
               else [SwingConfig(), replace(SwingConfig(), strategy="trend")])
    monkeypatch.setattr(research_swing, "dynamic_candidates" if dynamic else "candidates", lambda: configs)
    output = tmp_path / "runs"

    def backtest(prices, start, end, config=None):
        config = config or SwingConfig()
        if end < "2020-01-01":
            assert prices["Date"].max() < pd.Timestamp("2020-01-01")
        else:
            selection_file, = output.glob("*/selection.json")
            assert json.loads(selection_file.read_text())["config"] == asdict(configs[1])
        # Later breakout returns are better; they must not change pre-2020 selection.
        later = start >= "2020-01-01"
        value = (10 if config == configs[1] else 100) if later else (2 if config == configs[1] else 1)
        return SimpleNamespace(
            summary={"return_pct": value, "max_drawdown_pct": -1, "matched_buy_hold_return_pct": 20},
            daily=pd.DataFrame({"date": [start], "equity": [10_000]}),
            trades=pd.DataFrame(columns=["action"]),
        )

    monkeypatch.setattr(research_swing, "run_swing_backtest", backtest)
    run = research_swing.research(source, "2026-11-12", output, no_time_limit=True,
                                  dynamic_sizing=dynamic)
    comparison = json.loads((run / "comparison.json").read_text())
    assert comparison["selected_config"] == asdict(configs[1])
    assert comparison["posthoc_best_within_limit"]["config"] == asdict(configs[0])
    assert not comparison["meets_goal"]
    assert not comparison["beats_original"]
    assert comparison["candidates_beating_benchmark_within_limit"] == 1
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["no_time_limit"]
    assert manifest["dynamic_sizing"] == dynamic
    assert all(c["max_holding_days"] is None for c in manifest["candidates"])


def test_no_feasible_candidate_still_saves_later_diagnostics(tmp_path, monkeypatch):
    source = tmp_path / "prices.csv"
    pd.DataFrame({"Date": ["1999-12-01", "2019-12-31", "2026-11-12"]}).to_csv(source, index=False)
    monkeypatch.setattr(research_swing, "candidates", lambda: [SwingConfig(max_holding_days=20)])

    def backtest(prices, start, end, config=None):
        later = end >= "2020-01-01"
        return SimpleNamespace(
            summary={"return_pct": 30, "max_drawdown_pct": -5 if later else -15,
                     "matched_buy_hold_return_pct": 20},
            daily=pd.DataFrame({"date": [start]}), trades=pd.DataFrame(columns=["action"]),
        )

    monkeypatch.setattr(research_swing, "run_swing_backtest", backtest)
    run = research_swing.research(source, "2026-11-12", tmp_path / "runs", no_time_limit=True)
    comparison = json.loads((run / "comparison.json").read_text())
    assert json.loads((run / "selection.json").read_text()) is None
    assert comparison["selected"] is None and not comparison["meets_goal"]
    assert comparison["same_rules_no_time_limit"]["return_pct"] == 30
    assert comparison["candidates_beating_benchmark_within_limit"] == 1
    assert (run / "posthoc_best_trades.csv").exists()


def test_cash_return_uses_prior_rates_and_bond_trend_without_future_data(tmp_path):
    cash, bond = tmp_path / "dtb3.csv", tmp_path / "bond.csv"
    pd.DataFrame({"Date": ["2019-12-31", "2020-01-03"], "DTB3": [3.75, 7.4]}).to_csv(cash, index=False)
    pd.DataFrame({"Date": ["2019-12-31", "2020-01-02", "2020-01-03", "2020-01-06"],
                  "Close": [100, 100, 110, 99]}).to_csv(bond, index=False)
    prices = pd.DataFrame({"Date": ["2020-01-02", "2020-01-03", "2020-01-06"]})
    tbills = research_swing.with_cash_return(prices, cash, 10)["CashReturn"]
    # Each session earns the prior session's rate; Friday's rate covers the weekend.
    assert tbills.isna().iloc[0] and tbills.iloc[1:].tolist() == pytest.approx([0.0001, 0.0006])
    bonds = research_swing.with_cash_return(prices, cash, 10, bond)["CashReturn"]
    assert bonds.iloc[1:].tolist() == pytest.approx([0.1, -0.1])
    # The fund is above its 2-session average only at the 01-03 close, so only 01-06 holds it.
    trend = research_swing.with_cash_return(prices, cash, 10, bond, bond_trend_days=2)["CashReturn"]
    assert trend.iloc[1:].tolist() == pytest.approx([0.0001, -0.1])
    with pytest.raises(ValueError, match="cover"):
        research_swing.with_cash_return(pd.DataFrame({"Date": ["2019-12-30"]}), cash, 10)


def test_monthly_dual_momentum_sleeve_is_causal_and_applies_switching_costs(tmp_path):
    cash, bond = tmp_path / "dtb3.csv", tmp_path / "bond.csv"
    # Constant 3.75% DTB3 minus 10 bps spread = 3.65% annual (~0.01%/day, ~0.3%/month).
    pd.DataFrame({"Date": ["2019-10-31", "2020-04-30"], "DTB3": [3.75, 3.75]}).to_csv(cash, index=False)
    # Month-ends: Nov 100 -> Dec 105 (+5% > T-bill -> hold bond in Jan) -> Jan 105 (0% < T-bill -> T-bills in Feb).
    bond_rows = [
        ("2019-11-29", 100.0),
        ("2019-12-31", 105.0),
        ("2020-01-02", 107.1),  # +2% on first trading day of Jan (switch from T-bills -> bond)
        ("2020-01-15", 107.1),  # 0% mid-Jan
        ("2020-01-31", 105.0),  # month-end flat vs Dec -> Jan 1m return = 0% < T-bill -> Feb back to T-bills
        ("2020-02-03", 120.0),  # bond jumps in Feb, but Feb is back in T-bills (switch bond -> T-bills)
    ]
    pd.DataFrame(bond_rows, columns=["Date", "Close"]).to_csv(bond, index=False)
    prices = pd.DataFrame({"Date": [d for d, _ in bond_rows]})

    dm_free_df = research_swing.with_cash_return(prices, cash, 10, bond, bond_dual_momentum_months=1)
    dm_free = dm_free_df["CashReturn"]
    assert dm_free_df["RiskFreeReturn"].iloc[1] == pytest.approx(0.0032)
    assert dm_free_df["RiskFreeReturn"].iloc[5] == pytest.approx(0.0003)
    dm_cost = research_swing.with_cash_return(
        prices, cash, 10, bond, bond_dual_momentum_months=1, sleeve_switch_bps=10.0)["CashReturn"]
    # Dec uses Nov (no 1m warmup yet -> T-bills): 32 calendar days * 0.0001 = 0.0032
    assert dm_free.iloc[1] == pytest.approx(0.0032)
    assert dm_cost.iloc[1] == pytest.approx(0.0032)
    # Jan 2 switches from T-bills to bond: +2% gross, minus 10 bps switch cost multiplicatively.
    assert dm_free.iloc[2] == pytest.approx(0.02)
    assert dm_cost.iloc[2] == pytest.approx(1.02 * 0.999 - 1)
    # Jan 15 stays in bond (no switch cost).
    assert dm_cost.iloc[3] == pytest.approx(0.0)
    # Feb 3 switches back to T-bills (3 calendar days * 0.0001 = 0.0003), minus 10 bps switch cost.
    assert dm_free.iloc[5] == pytest.approx(0.0003)
    assert dm_cost.iloc[5] == pytest.approx(1.0003 * 0.999 - 1)

    # Causality / prefix invariance: truncating mid-January must not alter any return up to 2020-01-15.
    bond_mid = tmp_path / "bond_mid.csv"
    pd.DataFrame(bond_rows[:4], columns=["Date", "Close"]).to_csv(bond_mid, index=False)
    dm_mid = research_swing.with_cash_return(
        prices.iloc[:4], cash, 10, bond_mid, bond_dual_momentum_months=1, sleeve_switch_bps=10.0)["CashReturn"]
    pd.testing.assert_series_equal(dm_mid, dm_cost.iloc[:4], check_names=False)

    # Validation guards.
    with pytest.raises(ValueError, match="at most one"):
        research_swing.with_cash_return(prices, cash, 10, bond, bond_trend_days=2, bond_dual_momentum_months=1)
    with pytest.raises(ValueError, match="requires bond_csv"):
        research_swing.with_cash_return(prices, cash, 10, None, bond_dual_momentum_months=1)
    with pytest.raises(ValueError, match="sleeve_switch_bps"):
        research_swing.with_cash_return(prices, cash, 10, bond, bond_dual_momentum_months=1, sleeve_switch_bps=-1)


def test_neighborhood_arms_differ_only_by_the_entry_filter():
    control, treated = research_swing.neighborhood(), research_swing.neighborhood(20)
    assert len(control) == len(set(control)) == 75
    assert [replace(c, entry_slope_days=20) for c in control] == treated
    assert all(c.trend_days <= 200 and c.position_fraction == 0.25
               and c.max_position_fraction == 0.5 for c in control)


def _summary(ret, dd, bench=100):
    return {"return_pct": ret, "max_drawdown_pct": dd, "matched_buy_hold_return_pct": bench}


@pytest.mark.parametrize(("treated_dds", "treated_returns", "adopt"), [
    ([-8, -8, -12, -12], [150, 150, 50, 50], True),
    ([-8, -12, -12, -12], [150, 150, 50, 50], False),
    ([-8, -8, -12, -12], [150, 50, 50, 50], False),
])
def test_robustness_decision_needs_a_wider_plateau_and_no_lost_goal_hits(treated_dds, treated_returns, adopt):
    def rows(arm, dds, returns):
        return [{"arm": arm, "zero_cash": _summary(100, dd), "cash": _summary(r, -5),
                 "cash_stress": _summary(r, -5)} for dd, r in zip(dds, returns, strict=True)]

    decision = research_swing.robustness_decision(
        rows("control", [-8, -12, -12, -12], [150, 150, 50, 50])
        + rows("slope_filter", treated_dds, treated_returns))
    assert decision["arms"]["control"]["drawdown_within_limit_share"] == 0.25
    assert decision["adopt_slope_filter"] is adopt


def test_robustness_research_freezes_the_rule_before_backtests(tmp_path, monkeypatch):
    prices_csv, cash_csv = tmp_path / "prices.csv", tmp_path / "dtb3.csv"
    pd.DataFrame({"Date": ["1999-12-31", "2026-11-12"]}).to_csv(prices_csv, index=False)
    pd.DataFrame({"Date": ["1999-01-04", "2026-11-12"], "DTB3": [4.5, 3.7]}).to_csv(cash_csv, index=False)
    output, seen = tmp_path / "runs", []

    def backtest(prices, start, end, config):
        manifest, = output.glob("*/manifest.json")
        assert "decision_rule" in json.loads(manifest.read_text())
        seen.append(("CashReturn" in prices, config.fee_bps))
        filtered = config.entry_slope_days is not None
        return SimpleNamespace(summary=_summary(150 if filtered else 50, -8 if filtered else -12))

    monkeypatch.setattr(research_swing, "run_swing_backtest", backtest)
    run = research_swing.robustness_research(prices_csv, cash_csv, "2026-11-12", output)
    decision = json.loads((run / "decision.json").read_text())
    assert decision["adopt_slope_filter"]
    assert set(decision["centre_point"]) == {"control", "slope_filter"}
    assert seen.count((False, 1)) == seen.count((True, 1)) == seen.count((True, 5)) == 150


@pytest.mark.parametrize(("treasury", "trend", "adopted"), [
    ((-8, 6), (-8, 5.5), "treasuries"),
    ((-12, 6), (-8, 5.5), "treasuries_trend"),
    ((-12, 6), (-8, 5.2), None),
])
def test_treasury_decision_keeps_the_drawdown_plateau_and_needs_more_cagr(treasury, trend, adopted):
    def rows(arm, dd, cagr):
        summary = {**_summary(100, dd), "annualized_return_pct": cagr}
        return [{"arm": arm, "base": summary, "stress": summary}] * 2

    decision = research_swing.treasury_decision(
        rows("tbills", -8, 5) + rows("treasuries", *treasury) + rows("treasuries_trend", *trend))
    assert decision["adopted"] == adopted


def test_treasury_research_freezes_the_rule_and_runs_every_arm(tmp_path, monkeypatch):
    prices_csv, cash_csv, bond_csv = (tmp_path / n for n in ("prices.csv", "dtb3.csv", "bond.csv"))
    pd.DataFrame({"Date": ["1999-12-31", "2026-11-12"]}).to_csv(prices_csv, index=False)
    pd.DataFrame({"Date": ["1999-01-04", "2026-11-12"], "DTB3": [4.5, 3.7]}).to_csv(cash_csv, index=False)
    pd.DataFrame({"Date": ["1999-01-04", "2026-11-12"], "Close": [10, 20]}).to_csv(bond_csv, index=False)
    output, seen = tmp_path / "runs", []

    def backtest(prices, start, end, config):
        manifest, = output.glob("*/manifest.json")
        assert "decision_rule" in json.loads(manifest.read_text())
        seen.append(prices["CashReturn"].iloc[-1])
        return SimpleNamespace(summary={**_summary(100, -8), "annualized_return_pct": 5})

    monkeypatch.setattr(research_swing, "run_swing_backtest", backtest)
    run = research_swing.treasury_research(prices_csv, cash_csv, bond_csv, "2026-11-12", output)
    decision = json.loads((run / "decision.json").read_text())
    assert decision["adopted"] is None
    assert set(decision["centre_point"]) == set(research_swing.TREASURY_ARMS)
    # Three sleeves; the trend arm holds T-bills because the fund's average is not yet measurable.
    assert len(seen) == 3 * (75 * 2 + 2) and 1.0 in seen and len(set(seen)) == 2


def test_holdout_saves_the_rule_first_and_judges_the_next_close_run(tmp_path, monkeypatch):
    prices_csv, cash_csv, bond_csv = (tmp_path / n for n in ("prices.csv", "dtb3.csv", "bond.csv"))
    pd.DataFrame({"Date": ["1992-12-31", "1999-12-31"], "Open": [1, 2], "Close": [3, 4]}).to_csv(prices_csv, index=False)
    pd.DataFrame({"Date": ["1992-12-31", "1999-12-31"], "DTB3": [3.0, 5.0]}).to_csv(cash_csv, index=False)
    pd.DataFrame({"Date": ["1992-12-31", "1999-12-31"], "Close": [10, 11]}).to_csv(bond_csv, index=False)
    output, seen = tmp_path / "runs", []

    def backtest(prices, start, end, config):
        manifest, = output.glob("*/manifest.json")
        assert "pass_rule" in json.loads(manifest.read_text()) and (start, end) == ("1993-01-04", "1999-12-31")
        next_close = prices["Open"].equals(prices["Close"])
        seen.append(next_close)
        return SimpleNamespace(summary=_summary(150, -12 if next_close and config.fee_bps == 5 else -8))

    monkeypatch.setattr(research_swing, "run_swing_backtest", backtest)
    run = research_swing.holdout_research(prices_csv, cash_csv, bond_csv, "1993-01-04", "1999-12-31", output)
    decision = json.loads((run / "decision.json").read_text())
    # Only the stress-cost next-close run breaches the limit, and that run decides the verdict.
    assert not decision["drawdown_within_limit"]
    assert decision["beats_matched_benchmark"] == {"base": True, "stress": True}
    assert seen.count(True) == 4 and seen.count(False) == 2


def test_rolling_windows_start_each_month_and_end_inside_the_data():
    windows = research_swing.rolling_windows("2026-11-12", 10)
    assert windows[0] == ("2000-01-01", "2009-12-31")
    assert windows[-1] == ("2016-11-01", "2026-10-31")
    assert len(windows) == 203


def test_risk_budget_takes_the_best_point_whose_neighbours_also_fit():
    grid = {(0.5, 0.1): -12, (0.5, 0.2): -15, (0.5, 0.3): -18,
            (1.0, 0.1): -16, (1.0, 0.2): -19, (1.0, 0.3): -25}
    points = [{"cap": c, "tv": v, "worst_drawdown_pct": dd, "median_10y_cagr_pct": c * 10 + v * 10,
               "beat_matched_10y_share": 0} for (c, v), dd in grid.items()]
    # (1.0, 0.2) fits but sits next to a breach; (0.5, 0.3) fits but its neighbour (1.0, 0.3) breaches.
    selected = research_swing.select_risk_budget(points, 20)
    assert (selected["cap"], selected["tv"]) == (1.0, 0.1)
    assert research_swing.select_risk_budget(points, 10) is None
    assert len(research_swing.risk_dial()) == len(set(research_swing.risk_dial())) == 40


def test_cross_market_saves_the_rule_first_and_needs_every_market_to_pass(tmp_path, monkeypatch):
    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps({"chosen_config": asdict(SwingConfig(
        strategy="trend", trend_days=200, signal_days=5, target_volatility=0.14, max_position_fraction=0.75))}))
    markets = {}
    for name, level in (("calm", 100.0), ("crash", 50.0)):
        markets[name] = tmp_path / f"{name}.csv"
        pd.DataFrame({"Date": pd.bdate_range("1990-01-01", periods=300).strftime("%Y-%m-%d"),
                      "Open": 1.0, "Close": level}).to_csv(markets[name], index=False)
    output = tmp_path / "runs"

    def backtest(prices, start, end, config):
        manifest, = output.glob("*/manifest.json")
        assert "pass_rule" in json.loads(manifest.read_text())
        assert prices["Open"].equals(prices["Close"]) and start >= "1991-01-01"
        dd = -10 if prices["Close"].iloc[0] == 100 else -25
        summary = {**_summary(50, dd), "buy_hold_return_pct": 100, "annualized_return_pct": 4, "sessions": 2520}
        return SimpleNamespace(summary=summary, daily=pd.DataFrame({"date": [pd.Timestamp(start)], "equity": [9_000.0]}),
                               trades=pd.DataFrame())

    monkeypatch.setattr(research_swing, "run_swing_backtest", backtest)
    run = research_swing.cross_market_research(markets, choice, "2026-11-12", output)
    result = json.loads((run / "results.json").read_text())
    assert result["markets"]["calm"]["passes"] and not result["markets"]["crash"]["passes"]
    assert not result["generalizes"]
    assert result["markets"]["calm"]["evaluation_start"] == "1991-01-01"
    assert research_swing.rolling_windows("2026-11-12", 10, "1929-01-01")[0] == ("1929-01-01", "1938-12-31")


def test_window_slice_matches_the_full_history_run():
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, 900)))
    prices = pd.DataFrame({"Date": pd.bdate_range("2000-01-03", periods=900).strftime("%Y-%m-%d"),
                           "Open": close, "High": close, "Low": close, "Close": close})
    config = SwingConfig(strategy="trend", trend_days=200, signal_days=5, target_volatility=0.1)
    start, end = prices["Date"].iloc[[600, 899]]
    full = run_swing_backtest(prices, start, end, config).summary
    sliced = run_swing_backtest(prices.iloc[300:], start, end, config).summary
    assert full.keys() == sliced.keys()
    for key, value in full.items():
        assert sliced[key] == (pytest.approx(value) if isinstance(value, float) else value)


def test_development_saves_rules_first_and_writes_a_choice_cross_market_can_read(tmp_path, monkeypatch):
    qqq, cash, bond, other = (tmp_path / n for n in ("qqq.csv", "dtb3.csv", "bond.csv", "other.csv"))
    dates = pd.bdate_range("1998-01-01", periods=300).strftime("%Y-%m-%d")
    pd.DataFrame({"Date": dates, "Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0}).to_csv(qqq, index=False)
    pd.DataFrame({"Date": dates, "Open": 1.0, "Close": 2.0}).to_csv(other, index=False)
    pd.DataFrame({"Date": ["1997-01-02", "2026-11-12"], "DTB3": [5.0, 4.0]}).to_csv(cash, index=False)
    pd.DataFrame({"Date": ["1997-01-02", "2026-11-12"], "Close": [10, 11]}).to_csv(bond, index=False)
    output, seen = tmp_path / "runs", set()

    def backtest(prices, start, end, config):
        manifest, = output.glob("*/manifest.json")
        assert "selection_rule" in json.loads(manifest.read_text())
        seen.add("CashReturn" in prices or prices["Open"].equals(prices["Close"]))
        risk = config.max_position_fraction * config.target_volatility
        summary = {**_summary(100 * risk, -200 * risk), "buy_hold_return_pct": 100,
                   "annualized_return_pct": 100 * risk, "sessions": 2520}
        return SimpleNamespace(summary=summary, daily=pd.DataFrame({"date": [start], "equity": [1.0]}))

    monkeypatch.setattr(research_swing, "run_swing_backtest", backtest)
    run = research_swing.development_research(qqq, cash, bond, {"other": other}, "2026-11-12", output)
    choice = json.loads((run / "selection.json").read_text())
    assert seen == {True}
    assert choice["point"]["worst_drawdown_pct"] >= -20
    assert SwingConfig(**choice["chosen_config"]).target_volatility * choice["chosen_config"]["max_position_fraction"] <= 0.1


def test_paper_journal_logs_the_opening_decision_first_and_never_rewrites_rows(tmp_path):
    dates = pd.bdate_range("2025-01-01", periods=420)
    close = 100 * 1.001 ** np.arange(420)
    qqq = pd.DataFrame({"Date": dates, "Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close})
    fund = pd.DataFrame({"Date": dates, "Open": 10.0, "High": 10.0, "Low": 10.0, "Close": 10 + np.arange(420) / 1000})

    def fetch(end):
        keep = dates <= pd.Timestamp(end)
        return qqq.loc[keep].reset_index(drop=True), fund.loc[keep].reset_index(drop=True)

    def fetch_dtb3(path, end):
        pd.DataFrame({"Date": ["2024-12-31", end], "DTB3": [4.0, 4.0]}).to_csv(path, index=False)

    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps({"chosen_config": asdict(SwingConfig(
        strategy="trend", trend_days=200, signal_days=5, target_volatility=0.06, max_position_fraction=0.375))}))
    start = dates[400].strftime("%Y-%m-%d")

    def update(day, hour=12):
        now = datetime.combine(day.date(), datetime.min.time(), UTC).replace(hour=hour)
        return research_swing.paper_update(choice, start, tmp_path, now=now, fetch=fetch, fetch_dtb3=fetch_dtb3)

    assert update(dates[398]) is None  # data ends two sessions before start
    opening = update(dates[400])  # 07:00 New York on the start day, data through the prior session
    assert opening["next_session"] == start and opening["logged_before_open"]
    assert (opening["next_open_signal"], opening["next_open_target_weight"], opening["equity"]) == ("BUY", 0.25, 10_000)
    assert update(dates[400], hour=20) is None  # same data, already logged
    later = update(dates[405])
    assert later["sessions"] == 5 and later["weight"] > 0 and not later["stop"]
    assert later["sleeve_next_session"] == "treasury"
    journal = pd.read_csv(tmp_path / "journal.csv")
    assert journal["data_through"].tolist() == [dates[399].strftime("%Y-%m-%d"), dates[404].strftime("%Y-%m-%d")]


def test_paper_journal_supports_dynamic_entry_and_dual_momentum_sleeve(tmp_path):
    dates = pd.bdate_range("2024-01-01", periods=560)
    close = 100 * 1.001 ** np.arange(560)
    qqq = pd.DataFrame({"Date": dates, "Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close})
    # Bond rises ~12%/yr (clearly beating 4% T-bills).
    fund_close = 10 * (1.00045 ** np.arange(560))
    fund = pd.DataFrame({"Date": dates, "Open": fund_close, "High": fund_close, "Low": fund_close, "Close": fund_close})

    def fetch(end):
        keep = dates <= pd.Timestamp(end)
        return qqq.loc[keep].reset_index(drop=True), fund.loc[keep].reset_index(drop=True)

    def fetch_dtb3(path, end):
        pd.DataFrame({"Date": ["2023-12-29", end], "DTB3": [4.0, 4.0]}).to_csv(path, index=False)

    choice = tmp_path / "choice_dm12.json"
    choice.write_text(json.dumps({
        "chosen_config": asdict(SwingConfig(
            strategy="trend", trend_days=200, signal_days=5, target_volatility=0.10,
            max_position_fraction=0.5, dynamic_entry=True)),
        "sleeve": {"mode": "dual_momentum", "months": 12, "spread_bps": 10.0, "switch_bps": 6.0},
        "stop_drawdown_pct": 10,
    }))
    start = dates[500].strftime("%Y-%m-%d")
    now = datetime.combine(dates[500].date(), datetime.min.time(), UTC).replace(hour=12)
    opening = research_swing.paper_update(choice, start, tmp_path, now=now, fetch=fetch, fetch_dtb3=fetch_dtb3)
    # Calm uptrend enters directly at max_position_fraction (0.5), not fixed 0.25.
    assert opening["next_open_signal"] == "BUY"
    assert opening["next_open_target_weight"] == pytest.approx(0.5)
    assert opening["sleeve_next_session"] == "treasury"


def test_upgrade_research_writes_manifest_first_and_paper_ready_choices(tmp_path, monkeypatch):
    prices_csv, cash_csv, bond_csv = (tmp_path / n for n in ("qqq.csv", "dtb3.csv", "bond.csv"))
    dates = pd.bdate_range("1999-01-04", periods=300)
    pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Open": 100.0, "High": 101.0,
                  "Low": 99.0, "Close": 100.0}).to_csv(prices_csv, index=False)
    pd.DataFrame({"Date": ["1998-12-31", dates[-1].strftime("%Y-%m-%d")], "DTB3": [4.0, 4.0]}).to_csv(cash_csv, index=False)
    pd.DataFrame({"Date": dates.strftime("%Y-%m-%d"), "Close": 10.0}).to_csv(bond_csv, index=False)
    output = tmp_path / "runs"

    def backtest(prices, start, end, config):
        manifest, = output.glob("*/manifest.json")
        assert "changes" in json.loads(manifest.read_text())
        dd = -11.5 if config.max_position_fraction > 0.5 else -7.5
        daily = pd.DataFrame({
            "date": [pd.Timestamp(start), pd.Timestamp(end)],
            "equity": [10_000.0, 10_000.0 * (1.0 + dd / 100.0)],
        })
        return SimpleNamespace(summary={**_summary(200, dd), "buy_hold_return_pct": 150,
                                        "annualized_return_pct": 7.5, "sharpe_excess_cash_rate": 0.77},
                               daily=daily)

    monkeypatch.setattr(research_swing, "run_swing_backtest", backtest)
    run = research_swing.upgrade_research(prices_csv, cash_csv, bond_csv, "2026-11-20", output)
    ev = json.loads((run / "evaluation.json").read_text())
    assert ev["plateau_within_budget_share"] == 1.0
    assert ev["plateau_scope"] == "full_continuous_account_2000_to_end_base_and_stress"
    choice10 = json.loads((run / "choice_cap50_tv10.json").read_text())
    cfg10 = SwingConfig(**choice10["chosen_config"])
    assert cfg10.dynamic_entry is True
    assert cfg10.strict_cap_rebalance is False
    assert cfg10.conservative_cash_timing is True
    assert cfg10.cash_sleeve_trade_bps == 6.0
    assert choice10["sleeve"]["mode"] == "dual_momentum"
    assert choice10["sleeve"]["switch_bps"] == 12.0
    assert choice10["stop_drawdown_pct"] == 10
    assert "worst_stress_qqq_drawdown_pct" in choice10
    assert {"window_start", "window_end", "peak_date", "trough_date"} <= set(choice10["worst_stress_window"])
    choice375 = json.loads((run / "choice_cap37.5_tv6.json").read_text())
    assert SwingConfig(**choice375["chosen_config"]).max_position_fraction == 0.375


def test_nyse_calendar_handles_thanksgiving_holiday_and_early_close():
    from datetime import date

    assert research_swing._next_nyse_session("2026-11-25") == "2026-11-27"
    assert research_swing._latest_nyse_session_before(date(2026, 11, 27)) == "2026-11-25"
    assert research_swing._nyse_session_open_ny("2026-11-27").hour == 9
    assert research_swing._nyse_session_close_ny("2026-11-27").hour == 13


def test_dm12_missing_month_end_carries_forward_and_reports_gap(tmp_path):
    cash, bond = tmp_path / "dtb3.csv", tmp_path / "bond.csv"
    pd.DataFrame({"Date": ["2019-10-31", "2020-04-30"], "DTB3": [3.75, 3.75]}).to_csv(cash, index=False)
    # 2019-12 beats T-bills (True). 2020-01-31 drops (would flip False), but deleting 2020-01-31 must
    # carry forward True and record the missing NYSE month-end instead of silently using 2020-01-30!
    full_rows = [
        ("2019-11-29", 100.0),
        ("2019-12-31", 105.0),
        ("2020-01-30", 101.0),  # down vs Dec, would falsely flip to False if mistaken for month-end
        ("2020-01-31", 101.0),
        ("2020-02-03", 102.0),
    ]
    pd.DataFrame(full_rows, columns=["Date", "Close"]).to_csv(bond, index=False)
    flags_full, miss_full = research_swing._monthly_dual_momentum_flags(bond, cash, 10, 1, return_missing=True)
    assert miss_full == [] and bool(flags_full[pd.Period("2020-01", "M")]) is False

    bond_gap = tmp_path / "bond_gap.csv"
    pd.DataFrame([r for r in full_rows if r[0] != "2020-01-31"], columns=["Date", "Close"]).to_csv(bond_gap, index=False)
    flags_gap, miss_gap = research_swing._monthly_dual_momentum_flags(bond_gap, cash, 10, 1, return_missing=True)
    assert miss_gap == ["2020-01(2020-01-31)"]
    assert bool(flags_gap[pd.Period("2020-01", "M")]) is True  # carried forward from 2019-12


def test_paper_update_never_backfills_missed_sell_or_late_order_and_alerts_gaps(tmp_path):
    # Use actual NYSE sessions from 2025-01-02 through 2026-07-31.
    sessions = research_swing._nyse_calendar().sessions_in_range("2025-01-02", "2026-07-31")
    n = len(sessions)
    # Steady uptrend, then crash right after start so session[start_i] close triggers SELL!
    start_i = n - 6
    close = np.array([100 * (1.001 ** i) for i in range(n)], dtype=float)
    close[start_i:] = 50.0  # immediate plunge below SMA200 on start day close
    qqq = pd.DataFrame({"Date": sessions, "Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close})
    qqq.loc[start_i, "Open"] = close[start_i - 1]  # opens high on start day, then crashes to 50 by close
    qqq.loc[start_i, "High"] = max(qqq.loc[start_i, "High"], qqq.loc[start_i, "Open"])
    fund_close = 10 * (1.0005 ** np.arange(n))
    # Crash the bond fund on the penultimate session of prior month, then recover on actual month-end:
    # if month-end is missing, naive last() would falsely flip to tbills; hardened DM12 must carry forward bond!
    prior_me = research_swing._nyse_month_end_sessions()[sessions[start_i].to_period("M") - 1]
    prior_me_i = int(sessions.get_loc(prior_me))
    fund_close[prior_me_i - 1] = 1.0
    fund = pd.DataFrame({"Date": sessions, "Open": fund_close, "High": fund_close, "Low": fund_close, "Close": fund_close})

    def fetch_factory(drop_bond_date=None, stale=False):
        def fetch(end):
            cap = pd.Timestamp(end) - pd.Timedelta(days=1) if stale else pd.Timestamp(end)
            q_sub = qqq.loc[qqq["Date"] <= cap].reset_index(drop=True)
            f_sub = fund.loc[fund["Date"] <= cap].reset_index(drop=True)
            if drop_bond_date is not None:
                f_sub = f_sub.loc[f_sub["Date"] != pd.Timestamp(drop_bond_date)].reset_index(drop=True)
            return q_sub, f_sub
        return fetch

    def fetch_dtb3(path, end):
        pd.DataFrame({"Date": ["2024-12-31", end], "DTB3": [4.0, 4.0]}).to_csv(path, index=False)

    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps({
        "chosen_config": asdict(SwingConfig(
            strategy="trend", trend_days=200, signal_days=5, target_volatility=0.06,
            max_position_fraction=0.375, dynamic_entry=True, strict_cap_rebalance=False,
            cash_sleeve_trade_bps=6.0, conservative_cash_timing=True)),
        "sleeve": {"mode": "dual_momentum", "months": 12, "spread_bps": 10.0, "switch_bps": 12.0},
        "stop_drawdown_pct": 10,
    }))
    start = sessions[start_i].strftime("%Y-%m-%d")

    # 1. Stale QQQ data raises immediately.
    now_open = datetime.combine(sessions[start_i].date(), datetime.min.time(), UTC).replace(hour=12)
    with pytest.raises(ValueError, match="stale QQQ"):
        research_swing.paper_update(choice, start, tmp_path / "stale", now=now_open,
                                    fetch=fetch_factory(stale=True), fetch_dtb3=fetch_dtb3)

    # 2. Normal opening log before open -> BUY approved.
    jdir = tmp_path / "missed_sell"
    r0 = research_swing.paper_update(choice, start, jdir, now=now_open, fetch=fetch_factory(), fetch_dtb3=fetch_dtb3)
    assert r0["next_open_signal"] == "BUY" and r0["logged_before_open"] is True

    # 3. Skip running on sessions[start_i + 1] morning (so start_i close's SELL is MISSED!).
    #    Run on sessions[start_i + 2] morning instead: must NOT backfill the missed SELL!
    now_day2 = datetime.combine(sessions[start_i + 2].date(), datetime.min.time(), UTC).replace(hour=12)
    r2 = research_swing.paper_update(choice, start, jdir, now=now_day2, fetch=fetch_factory(), fetch_dtb3=fetch_dtb3)
    assert r2["weight"] > 0  # still holding QQQ because the SELL was never logged!
    assert r2["missed_sessions"] == 1
    assert r2["missed_actionable_signals"] == 1
    assert "missed_actionable_signals:1" in r2["alert"]
    assert r2["next_open_signal"] == "SELL"

    # 4. Late run (15:00 UTC = 11:00 EDT, after 09:30 open) marks logged_before_open=False and does NOT fill next day.
    jlate = tmp_path / "late_run"
    now_late = datetime.combine(sessions[start_i].date(), datetime.min.time(), UTC).replace(hour=15)
    rl0 = research_swing.paper_update(choice, start, jlate, now=now_late, fetch=fetch_factory(), fetch_dtb3=fetch_dtb3)
    assert rl0["logged_before_open"] is False and "late_after_open" in rl0["alert"]
    now_next = datetime.combine(sessions[start_i + 1].date(), datetime.min.time(), UTC).replace(hour=12)
    rl1 = research_swing.paper_update(choice, start, jlate, now=now_next, fetch=fetch_factory(), fetch_dtb3=fetch_dtb3)
    assert rl1["weight"] == 0.0  # late BUY was NOT retroactively filled!
    assert rl1["missed_actionable_signals"] == 1

    # 5. Month-turn with missing prior NYSE month-end NAV in bond data carries forward active sleeve
    #    ("treasury") and alerts, rather than reading the crashed penultimate session and flipping to tbills.
    jgap = tmp_path / "missing_me"
    start_me = sessions[prior_me_i].strftime("%Y-%m-%d")
    now_me = datetime.combine(sessions[prior_me_i].date(), datetime.min.time(), UTC).replace(hour=12)
    rg0 = research_swing.paper_update(choice, start_me, jgap, now=now_me,
                                      fetch=fetch_factory(), fetch_dtb3=fetch_dtb3)
    assert rg0["sleeve_next_session"] == "treasury"
    assert rg0["sleeve_data_warning"] == ""
    now_new_month = datetime.combine(sessions[prior_me_i + 1].date(), datetime.min.time(), UTC).replace(hour=12)
    rg1 = research_swing.paper_update(choice, start_me, jgap, now=now_new_month,
                                      fetch=fetch_factory(drop_bond_date=prior_me), fetch_dtb3=fetch_dtb3)
    assert rg1["sleeve_next_session"] == "treasury"
    assert "missing_month_end:" in rg1["sleeve_data_warning"]
    assert "missing_month_end:" in rg1["alert"]


def test_paper_update_rejects_interior_qqq_gap_nan_month_end_and_allows_preopen_supersede(tmp_path):
    """Reproduce Round-3 P0-5 & P1-4 exploits: missing interior QQQ session, VFITX Close=NaN on
    month-end, pre-open superseding publish when month-end NAV arrives before 09:30, and no repeat
    alerts on legacy 16-column journals."""
    sessions = research_swing._nyse_calendar().sessions_in_range("2025-01-02", "2026-07-31")
    n = len(sessions)
    prior_me = research_swing._nyse_month_end_sessions()[pd.Period("2026-06", "M")]
    prior_me_i = int(sessions.get_loc(prior_me))
    close = np.array([100 * (1.001 ** i) for i in range(n)], dtype=float)
    qqq = pd.DataFrame({"Date": sessions, "Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close})
    # Bond fund beats T-bills in May (treasury), then drops sharply on June month-end (tbills when valid).
    fund_close = 10 * (1.0005 ** np.arange(n))
    fund_close[prior_me_i:] = 5.0
    fund = pd.DataFrame({"Date": sessions, "Open": fund_close, "High": fund_close, "Low": fund_close, "Close": fund_close})

    def fetch_factory(drop_qqq_date=None, nan_bond_date=None):
        def fetch(end):
            cap = pd.Timestamp(end)
            q_sub = qqq.loc[qqq["Date"] <= cap].copy().reset_index(drop=True)
            f_sub = fund.loc[fund["Date"] <= cap].copy().reset_index(drop=True)
            if drop_qqq_date is not None:
                q_sub = q_sub.loc[q_sub["Date"] != pd.Timestamp(drop_qqq_date)].reset_index(drop=True)
            if nan_bond_date is not None:
                f_sub.loc[f_sub["Date"] == pd.Timestamp(nan_bond_date), "Close"] = np.nan
            return q_sub, f_sub
        return fetch

    def fetch_dtb3(path, end):
        pd.DataFrame({"Date": ["2024-12-31", end], "DTB3": [4.0, 4.0]}).to_csv(path, index=False)

    choice = tmp_path / "choice.json"
    choice.write_text(json.dumps({
        "chosen_config": asdict(SwingConfig(
            strategy="trend", trend_days=200, signal_days=5, target_volatility=0.06,
            max_position_fraction=0.375, dynamic_entry=True, strict_cap_rebalance=False,
            cash_sleeve_trade_bps=6.0, conservative_cash_timing=True)),
        "sleeve": {"mode": "dual_momentum", "months": 12, "spread_bps": 10.0, "switch_bps": 12.0},
        "stop_drawdown_pct": 10,
    }))
    start = sessions[prior_me_i].strftime("%Y-%m-%d")

    # 1. Start on 2026-06-30 (May month-end valid -> treasury).
    jdir = tmp_path / "supersede"
    now0 = datetime.combine(sessions[prior_me_i].date(), datetime.min.time(), UTC).replace(hour=12)
    r0 = research_swing.paper_update(choice, start, jdir, now=now0, fetch=fetch_factory(), fetch_dtb3=fetch_dtb3)
    assert r0["sleeve_next_session"] == "treasury"

    # 2. Next morning (2026-07-01, 08:00 EDT = 12:00 UTC): 2026-06-30 VFITX row exists but Close=NaN!
    #    Must trigger missing_month_end and carry forward treasury (NOT bypass alert!).
    now1_early = datetime.combine(sessions[prior_me_i + 1].date(), datetime.min.time(), UTC).replace(hour=12)
    r1_warn = research_swing.paper_update(choice, start, jdir, now=now1_early,
                                          fetch=fetch_factory(nan_bond_date=prior_me), fetch_dtb3=fetch_dtb3)
    assert r1_warn["sleeve_next_session"] == "treasury"
    assert "missing_month_end:" in r1_warn["sleeve_data_warning"]

    # 3a. Failed retry while month-end is still NaN MUST NOT create an orphan _r2 snapshot!
    now1_retry_fail = datetime.combine(sessions[prior_me_i + 1].date(), datetime.min.time(), UTC).replace(hour=12, minute=30)
    assert research_swing.paper_update(choice, start, jdir, now=now1_retry_fail,
                                       fetch=fetch_factory(nan_bond_date=prior_me), fetch_dtb3=fetch_dtb3) is None
    assert not (jdir / "snapshots" / f"{prior_me.strftime('%Y-%m-%d')}_r2").exists()

    # 3b. Concurrent clean pre-open retries (09:00 EDT = 13:00 UTC): exclusive lock ensures
    #     EXACTLY ONE superseding row and _r2 snapshot (no duplicate rows or _r3 collision)!
    from concurrent.futures import ThreadPoolExecutor

    now1_retry = datetime.combine(sessions[prior_me_i + 1].date(), datetime.min.time(), UTC).replace(hour=13)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = [
            pool.submit(research_swing.paper_update, choice, start, jdir, now1_retry, fetch_factory(), fetch_dtb3)
            for _ in range(2)
        ]
        results = [f.result() for f in futs]
    non_none = [r for r in results if r is not None]
    assert len(non_none) == 1
    r1_clean = non_none[0]
    assert r1_clean["sleeve_next_session"] == "tbills"
    assert r1_clean["sleeve_data_warning"] == ""
    assert (jdir / "snapshots" / f"{prior_me.strftime('%Y-%m-%d')}_r2").exists()
    assert not (jdir / "snapshots" / f"{prior_me.strftime('%Y-%m-%d')}_r3").exists()

    # 4. Missing interior QQQ session in evaluation window AND warmup window MUST raise!
    now2 = datetime.combine(sessions[prior_me_i + 2].date(), datetime.min.time(), UTC).replace(hour=12)
    with pytest.raises(ValueError, match="missing QQQ NYSE session"):
        research_swing.paper_update(choice, start, jdir, now=now2,
                                    fetch=fetch_factory(drop_qqq_date=prior_me), fetch_dtb3=fetch_dtb3)
    warmup_day = sessions[prior_me_i - 50]
    with pytest.raises(ValueError, match="missing QQQ NYSE session"):
        research_swing.paper_update(choice, start, jdir, now=now2,
                                    fetch=fetch_factory(drop_qqq_date=warmup_day), fetch_dtb3=fetch_dtb3)

    # 5. Truncated QQQ warmup (only 3 bars before start) MUST raise insufficient warmup!
    def fetch_short(end):
        q_sub = qqq.loc[(qqq["Date"] >= sessions[prior_me_i - 3]) & (qqq["Date"] <= pd.Timestamp(end))].reset_index(drop=True)
        f_sub = fund.loc[fund["Date"] <= pd.Timestamp(end)].reset_index(drop=True)
        return q_sub, f_sub

    with pytest.raises(ValueError, match="insufficient QQQ warmup history"):
        research_swing.paper_update(choice, start, tmp_path / "short_warmup", now=now0,
                                    fetch=fetch_short, fetch_dtb3=fetch_dtb3)

    # 6. CSV commit failure rolls back snapshot directory cleanly (no orphan snapshot left behind).
    jfail = tmp_path / "commit_fail"
    jfail.mkdir()
    (jfail / "journal.csv").mkdir()  # opening directory for append raises IsADirectoryError!
    with pytest.raises(OSError):
        research_swing.paper_update(choice, start, jfail, now=now0, fetch=fetch_factory(), fetch_dtb3=fetch_dtb3)
    assert not list((jfail / "snapshots").glob("*"))
