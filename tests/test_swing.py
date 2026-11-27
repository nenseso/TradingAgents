"""Cash, timing and data-boundary checks for the deterministic swing baseline."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from tradingagents.swing import SwingConfig, main, run_swing_backtest


def _prices(closes, opens=None):
    opens = closes if opens is None else opens
    return pd.DataFrame({
        "Date": pd.bdate_range("2020-01-01", periods=len(closes)),
        "Open": opens,
        "High": [max(o, c) + 0.1 for o, c in zip(opens, closes, strict=True)],
        "Low": [min(o, c) - 0.1 for o, c in zip(opens, closes, strict=True)],
        "Close": closes,
    })


@pytest.fixture
def config():
    return SwingConfig(trend_days=2, entry_days=2, exit_days=2,
                       max_holding_days=2, capital=1000, position_fraction=0.5,
                       fee_bps=0, slippage_bps=0)


@pytest.fixture
def prices():
    return _prices([100, 100, 110, 110, 100, 80, 90],
                   [100, 100, 110, 120, 100, 80, 90])


def test_fills_follow_signals_and_keep_overnight_gaps(prices, config):
    result = run_swing_backtest(prices, "2020-01-06", "2020-01-09", config)
    assert result.trades["action"].tolist() == ["BUY", "SELL"]
    assert result.trades["adjusted_fill_price"].tolist() == [120, 80]
    assert (result.trades["fill_date"] > result.trades["signal_date"]).all()
    assert result.trades.iloc[1]["holding_sessions"] == 2
    assert result.trades.iloc[1]["pnl"] == pytest.approx(-500 / 3)
    assert result.summary["final_equity"] == pytest.approx(1000 - 500 / 3)
    assert result.summary["closed_trades"] == 1
    assert not result.summary["open_position"]


def test_daily_drawdown_includes_initial_capital_and_unrealized_loss(prices, config):
    result = run_swing_backtest(prices, "2020-01-06", "2020-01-09", config)
    assert len(result.daily) == 4
    assert result.daily.iloc[0]["daily_return"] == pytest.approx(-1 / 24)
    assert result.summary["max_drawdown_pct"] == pytest.approx(-100 / 6)
    assert (result.daily["cash"] >= 0).all()
    assert result.daily["equity"].equals(result.daily["cash"] + result.daily["position_value"])


def test_costs_apply_on_both_sides_and_benchmarks_use_the_same_open(prices, config):
    cfg = replace(config, fee_bps=10, slippage_bps=20)
    result = run_swing_backtest(prices, "2020-01-06", "2020-01-09", cfg)
    units = 500 / (120 * 1.002 * 1.001)
    expected_equity = 500 + units * 80 * 0.998 * 0.999
    assert result.summary["final_equity"] == pytest.approx(expected_equity)
    assert result.summary["total_fees"] == pytest.approx(units * (120 * 1.002 + 80 * 0.998) * 0.001)
    assert result.daily.iloc[-1]["benchmark_equity"] == pytest.approx(2 * units * 90)
    assert result.daily.iloc[-1]["matched_benchmark_equity"] == pytest.approx(500 + units * 90)


def test_future_bars_cannot_change_past_results(prices, config):
    before = run_swing_backtest(prices, "2020-01-06", "2020-01-09", config)
    changed = prices.copy()
    changed.loc[6, ["Open", "High", "Low", "Close"]] *= 100
    after = run_swing_backtest(changed, "2020-01-06", "2020-01-09", config)
    pd.testing.assert_frame_equal(before.daily.iloc[:-1], after.daily.iloc[:-1])
    pd.testing.assert_frame_equal(before.trades, after.trades)
    prefix = run_swing_backtest(changed, "2020-01-06", "2020-01-08", config)
    pd.testing.assert_frame_equal(prefix.daily, after.daily.iloc[:-1].reset_index(drop=True))


def test_adjusted_price_scale_does_not_change_returns(prices, config):
    original = run_swing_backtest(prices, "2020-01-06", "2020-01-09", config)
    scaled = prices.copy()
    scaled[["Open", "High", "Low", "Close"]] *= 0.2
    result = run_swing_backtest(scaled, "2020-01-06", "2020-01-09", config)
    pd.testing.assert_frame_equal(original.daily, result.daily)


def test_last_close_signal_is_not_filled_without_a_following_open(config):
    prices = _prices([100, 100, 100, 100, 110])
    result = run_swing_backtest(prices, "2020-01-06", "2020-01-07", config)
    assert result.trades.empty
    assert result.summary["latest_signal"] == "BUY"
    assert result.summary["final_equity"] == 1000
    assert result.summary["win_rate_pct"] is None
    assert result.summary["sharpe_zero_cash_rate"] is None


def test_final_position_is_marked_without_forced_liquidation(prices, config):
    result = run_swing_backtest(prices, "2020-01-06", "2020-01-06", config)
    assert result.trades["action"].tolist() == ["BUY"]
    assert result.summary["open_position"]
    assert result.summary["closed_trades"] == 0
    assert result.summary["final_equity"] == pytest.approx(500 + 500 / 120 * 110)


@pytest.mark.parametrize(("closes", "trend_days", "exit_days"), [
    ([100, 100, 100, 100, 110, 108, 90], 2, 4),
    ([50, 50, 50, 100, 110, 99, 80], 5, 2),
])
def test_trend_and_channel_exits_work_without_the_time_limit(config, closes, trend_days, exit_days):
    cfg = replace(config, trend_days=trend_days, exit_days=exit_days, max_holding_days=20)
    result = run_swing_backtest(_prices(closes), "2020-01-08", "2020-01-09", cfg)
    assert result.trades["action"].tolist() == ["BUY", "SELL"]
    assert result.trades.iloc[-1]["holding_sessions"] == 1
    assert result.trades.iloc[-1]["adjusted_fill_price"] == closes[-1]


def test_pending_exit_is_not_treated_as_a_completed_trade(prices, config):
    result = run_swing_backtest(prices, "2020-01-06", "2020-01-07", config)
    assert result.summary["latest_signal"] == "SELL"
    assert result.summary["open_position"]
    assert result.summary["closed_trades"] == 0
    assert result.trades["action"].tolist() == ["BUY"]


@pytest.mark.parametrize("strategy", ["breakout", "trend"])
def test_unlimited_winner_keeps_holding_past_twenty_sessions(config, strategy):
    prices = _prices(list(range(100, 135)))
    cfg = replace(config, strategy=strategy, max_holding_days=None)
    start, end = prices["Date"].iloc[[3, -1]].dt.strftime("%Y-%m-%d")
    unlimited = run_swing_backtest(prices, start, end, cfg)
    capped = run_swing_backtest(prices, start, end, replace(cfg, max_holding_days=20))
    assert unlimited.trades["action"].tolist() == ["BUY"]
    assert unlimited.summary["max_holding_sessions"] == 32
    assert unlimited.summary["open_position"]
    assert unlimited.summary["latest_signal"] == "HOLD"
    assert (capped.trades["action"] == "SELL").any()
    assert unlimited.summary["return_pct"] > capped.summary["return_pct"]


@pytest.mark.parametrize("strategy", ["breakout", "pullback", "trend"])
def test_unlimited_mode_still_exits_on_strategy_signals(config, strategy):
    closes = ([100, 100, 110, 106, 108, 100] if strategy == "pullback"
              else [100, 100, 110, 111, 112, 90])
    prices = _prices(closes)
    cfg = replace(config, strategy=strategy, trend_days=4, max_holding_days=None)
    start, end = prices["Date"].iloc[[4, -1]].dt.strftime("%Y-%m-%d")
    # Pullback exits on recovery; the other modes exit the following open after the drop.
    if strategy != "pullback":
        prices = _prices([*closes, 80])
        end = prices["Date"].iloc[-1].strftime("%Y-%m-%d")
    result = run_swing_backtest(prices, start, end, cfg)
    assert result.trades["action"].tolist() == ["BUY", "SELL"]
    assert not result.summary["open_position"]
    assert (result.trades["fill_date"] > result.trades["signal_date"]).all()


def test_trend_entry_does_not_require_a_breakout(prices, config):
    prices.loc[1, "High"] = 200
    trend = run_swing_backtest(prices, "2020-01-06", "2020-01-09", replace(config, strategy="trend"))
    breakout = run_swing_backtest(prices, "2020-01-06", "2020-01-09", config)
    assert trend.trades["action"].tolist() == ["BUY", "SELL"]
    assert breakout.trades.empty


def test_pullback_enters_a_dip_and_exits_the_recovery_at_the_next_open(config):
    prices = _prices([100, 100, 110, 106, 108, 100])
    cfg = replace(config, strategy="pullback", trend_days=4, max_holding_days=20)
    result = run_swing_backtest(prices, "2020-01-07", "2020-01-08", cfg)
    assert result.trades["action"].tolist() == ["BUY", "SELL"]
    assert result.trades["adjusted_fill_price"].tolist() == [108, 100]
    assert result.trades.iloc[-1]["holding_sessions"] == 1
    assert result.trades.iloc[0]["signal_date"] == pd.Timestamp("2020-01-06")


@pytest.mark.parametrize("strategy", ["breakout", "pullback", "trend"])
def test_all_strategies_keep_prefix_results_when_future_prices_change(config, strategy):
    prices = _prices([100, 100, 110, 106, 108, 100, 105, 102, 107, 104])
    cfg = replace(config, strategy=strategy, trend_days=4)
    full = run_swing_backtest(prices, "2020-01-07", "2020-01-14", cfg)
    prices.loc[8:, ["Open", "High", "Low", "Close"]] *= 100
    prefix = run_swing_backtest(prices, "2020-01-07", "2020-01-10", cfg)
    # Later fills can promote cash and empty trade columns without changing past values.
    pd.testing.assert_frame_equal(prefix.daily, full.daily.iloc[:4].reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(prefix.trades, full.trades.loc[full.trades["fill_date"] <= pd.Timestamp("2020-01-10")].reset_index(drop=True), check_dtype=False)


def test_exposure_and_matched_benchmark_drawdown_are_measured(prices, config):
    result = run_swing_backtest(prices, "2020-01-06", "2020-01-09", config)
    assert result.summary["invested_sessions_pct"] == 50
    assert result.summary["mean_holding_sessions"] == 2
    exposure = result.daily["position_value"] / result.daily["equity"]
    assert result.summary["mean_exposure_pct"] == pytest.approx(exposure.mean() * 100)
    assert result.summary["matched_buy_hold_max_drawdown_pct"] == pytest.approx(-100 / 6)
    assert result.summary["matched_buy_hold_max_exposure_pct"] == pytest.approx((500 / 120 * 110) / (500 + 500 / 120 * 110) * 100)
    assert result.summary["annualized_return_pct"] is None


def _dynamic_config(config):
    return replace(config, strategy="trend", trend_days=60, max_holding_days=None,
                   position_fraction=0.25, target_volatility=0.06, fee_bps=5, slippage_bps=15)


def _dynamic_prices():
    rising = [100 * 1.002 ** i for i in range(80)]
    return _prices([*rising, *[rising[-1] * x for x in (1.08, 0.99, 1.1, 1.01, 1.07, 1, 1.04)], 80, 85])


def test_dynamic_sizing_adds_reduces_and_reconciles_a_closed_position(config):
    prices = _dynamic_prices()
    cfg = _dynamic_config(config)
    start, end = prices["Date"].iloc[[60, -1]].dt.strftime("%Y-%m-%d")
    result = run_swing_backtest(prices, start, end, cfg)
    fills = result.trades
    adjustments = fills.loc[fills["reason"] == "rebalance"]
    assert {"BUY", "SELL"} <= set(adjustments["action"])
    assert fills.iloc[0]["post_fill_weight"] == pytest.approx(0.25, abs=0.001)
    assert (fills["post_fill_weight"] <= 0.5 + 1e-12).all()
    assert (fills["notional"] > 0).all()
    assert (result.daily["cash"] >= -1e-10).all()
    assert (fills["fill_date"] > fills["signal_date"]).all()
    assert result.summary["closed_trades"] == 1
    assert result.summary["rebalance_count"] == len(adjustments)
    assert result.summary["total_fees"] == pytest.approx(fills["fee"].sum())
    assert not result.summary["open_position"]
    assert result.summary["final_equity"] == pytest.approx(cfg.capital + fills["pnl"].sum())
    assert fills["episode_pnl"].sum() == pytest.approx(fills["pnl"].sum())
    assert result.summary["win_rate_pct"] == (100 if result.summary["final_equity"] > cfg.capital else 0)
    assert (result.daily["next_open_target_weight"].dropna() <= 0.5).all()
    assert result.daily.iloc[0]["next_open_target_weight"] == 0.5
    assert (result.daily.iloc[21:]["next_open_target_weight"].dropna() < 0.4).any()


@pytest.mark.parametrize(("buffer", "brake", "signal_days"), [(0, None, 1), (0.01, 0.01, 1), (0, None, 5)])
def test_dynamic_sizing_has_no_future_information(config, buffer, brake, signal_days):
    prices = _dynamic_prices()
    cfg = replace(_dynamic_config(config), trend_buffer=buffer, drawdown_brake=brake,
                  signal_days=signal_days)
    start, end, cutoff = prices["Date"].iloc[[60, -1, 75]].dt.strftime("%Y-%m-%d")
    full = run_swing_backtest(prices, start, end, cfg)
    prices.loc[76:, ["Open", "High", "Low", "Close"]] *= 10
    prefix = run_swing_backtest(prices, start, cutoff, cfg)
    assert prefix.summary["open_position"] and prefix.summary["closed_trades"] == 0
    assert prefix.summary["win_rate_pct"] is None
    buys = prefix.trades.loc[prefix.trades["action"] == "BUY"]
    sells = prefix.trades.loc[prefix.trades["action"] == "SELL"]
    expected_cash = cfg.capital - (buys["notional"] + buys["fee"]).sum() + (sells["notional"] - sells["fee"]).sum()
    assert prefix.daily.iloc[-1]["cash"] == pytest.approx(expected_cash)
    pd.testing.assert_frame_equal(prefix.daily, full.daily.iloc[:16].reset_index(drop=True), check_dtype=False)
    pd.testing.assert_frame_equal(prefix.trades, full.trades.loc[full.trades["fill_date"] <= pd.Timestamp(cutoff)].reset_index(drop=True), check_dtype=False)


def test_weak_trend_halves_the_volatility_sized_position(config):
    prices = _prices([200] * 30 + [100] * 50 + [140] * 6)
    cfg = replace(_dynamic_config(config), target_volatility=1.0)
    start, end = prices["Date"].iloc[[80, -1]].dt.strftime("%Y-%m-%d")
    result = run_swing_backtest(prices, start, end, cfg)
    assert result.daily["next_open_target_weight"].max() == 0.25


def test_trend_buffer_prevents_early_entry_and_keeps_holdings_inside_the_band(config):
    prices = _prices([100] * 60 + [100.5, 101.5, 101.4, 99.8, 98.5, 98])
    cfg = replace(_dynamic_config(config), trend_buffer=0.01, fee_bps=0, slippage_bps=0)
    start, end = prices["Date"].iloc[[60, -1]].dt.strftime("%Y-%m-%d")
    result = run_swing_backtest(prices, start, end, cfg)
    assert result.trades.iloc[0]["fill_date"] == prices["Date"].iloc[62]
    assert result.daily.iloc[3]["position_value"] > 0
    assert result.daily.iloc[3]["next_open_signal"] != "SELL"
    assert result.trades.iloc[-1]["fill_date"] == prices["Date"].iloc[65]
    assert result.trades.iloc[-1]["position_closed"]


def test_smoothed_signal_keeps_the_position_until_the_average_crosses(config):
    prices = _prices([100] * 60 + [103, 103, 103, 99, 95, 95, 95])
    cfg = replace(_dynamic_config(config), signal_days=5, fee_bps=0, slippage_bps=0)
    start, end = prices["Date"].iloc[[60, -1]].dt.strftime("%Y-%m-%d")
    smoothed = run_swing_backtest(prices, start, end, cfg)
    raw = run_swing_backtest(prices, start, end, replace(cfg, signal_days=1))
    assert smoothed.daily.iloc[3]["next_open_signal"] != "SELL"
    assert smoothed.daily.iloc[4]["position_value"] > 0
    assert smoothed.trades.loc[smoothed.trades["position_closed"], "fill_date"].tolist() == [prices["Date"].iloc[66]]
    assert raw.trades.loc[raw.trades["position_closed"], "fill_date"].tolist() == [prices["Date"].iloc[64]]


def test_drawdown_brake_cuts_risk_next_open_and_restores_after_recovery(config):
    prices = _prices(list(range(100, 160)) + [160, 162, 170, 165, 166, 168, 180])
    cfg = replace(_dynamic_config(config), drawdown_brake=0.01, fee_bps=0, slippage_bps=0)
    start, end = prices["Date"].iloc[[60, -1]].dt.strftime("%Y-%m-%d")
    result = run_swing_backtest(prices, start, end, cfg)
    control = run_swing_backtest(prices, start, end, replace(cfg, drawdown_brake=None))
    pd.testing.assert_series_equal(result.daily["equity"].iloc[:4], control.daily["equity"].iloc[:4])
    assert result.daily["risk_scale"].tolist() == [1, 1, 1, 0.5, 0.5, 0.5, 1]
    assert result.daily.iloc[3]["next_open_signal"] == "REBALANCE"
    reduction = result.trades.loc[result.trades["fill_date"] == prices["Date"].iloc[64]].iloc[0]
    assert reduction["action"] == "SELL" and reduction["post_fill_weight"] <= 0.25 + 1e-12


def test_brake_retains_account_peak_after_exit_and_does_not_clip_gaps(config):
    prices = _prices(list(range(100, 160)) + [160, 162, 170, 40, 45, 180, 180])
    cfg = replace(_dynamic_config(config), drawdown_brake=0.01, fee_bps=0, slippage_bps=0)
    start, end = prices["Date"].iloc[[60, -1]].dt.strftime("%Y-%m-%d")
    result = run_swing_backtest(prices, start, end, cfg)
    assert result.summary["max_drawdown_pct"] < -20
    assert result.daily["risk_scale"].iloc[-3:].eq(0.5).all()
    entries = result.trades.loc[result.trades["reason"] == "entry"]
    assert entries["post_fill_weight"].tolist() == pytest.approx([0.25, 0.125])
    assert result.summary["closed_trades"] == 1


def test_dynamic_entry_sizes_entries_at_target_weight_without_future_data(config):
    # High-volatility choppy ramp where target_weight stays well below fixed 0.25.
    closes = [100 * (1.03 if i % 2 else 0.98) * (1.002 ** i) for i in range(70)]
    prices = _prices(closes)
    start, end, cutoff = prices["Date"].iloc[[60, -1, 65]].dt.strftime("%Y-%m-%d")
    base_cfg = replace(_dynamic_config(config), fee_bps=0, slippage_bps=0, target_volatility=0.06)
    legacy = run_swing_backtest(prices, start, end, base_cfg)
    upgraded = run_swing_backtest(prices, start, end, replace(base_cfg, dynamic_entry=True))
    assert legacy.trades.iloc[0]["post_fill_weight"] == pytest.approx(0.25)
    assert upgraded.trades.iloc[0]["post_fill_weight"] < 0.20
    # Immediate day-2 downward rebalance disappears because day-1 already sized to target_weight.
    assert upgraded.summary["rebalance_count"] < legacy.summary["rebalance_count"]
    # Low-volatility uptrend enters directly at max_position_fraction (0.5).
    calm = _prices([100 * 1.002 ** i for i in range(70)])
    calm_start, calm_end = calm["Date"].iloc[[60, -1]].dt.strftime("%Y-%m-%d")
    calm_res = run_swing_backtest(calm, calm_start, calm_end, replace(base_cfg, dynamic_entry=True))
    assert calm_res.trades.iloc[0]["post_fill_weight"] == pytest.approx(0.5)
    # Causality check: changing future prices does not alter past fills or equity.
    mutated = prices.copy()
    mutated.loc[66:, ["Open", "High", "Low", "Close"]] *= 10
    prefix = run_swing_backtest(mutated, start, cutoff, replace(base_cfg, dynamic_entry=True))
    pd.testing.assert_frame_equal(prefix.daily, upgraded.daily.iloc[:6].reset_index(drop=True), check_dtype=False)


def test_dynamic_entry_respects_drawdown_brake_on_reentry(config):
    prices = _prices(list(range(100, 160)) + [160, 162, 170, 40, 45, 180, 180])
    cfg = replace(_dynamic_config(config), drawdown_brake=0.01, fee_bps=0, slippage_bps=0,
                  dynamic_entry=True, target_volatility=0.5)
    start, end = prices["Date"].iloc[[60, -1]].dt.strftime("%Y-%m-%d")
    result = run_swing_backtest(prices, start, end, cfg)
    entries = result.trades.loc[result.trades["reason"] == "entry"]
    assert entries.iloc[0]["post_fill_weight"] == pytest.approx(0.5)
    assert entries.iloc[1]["post_fill_weight"] < 0.25


@pytest.mark.parametrize(("name", "value"), [
    ("target_volatility", 0), ("target_volatility", float("nan")),
    ("target_volatility", float("inf")), ("target_volatility", True),
    ("target_volatility", 1.1), ("volatility_days", 1),
    ("max_position_fraction", 0), ("max_position_fraction", 1.1),
    ("position_fraction", 0.75), ("strategy", "breakout"), ("max_holding_days", 20),
    ("trend_buffer", -0.01), ("trend_buffer", 1), ("trend_buffer", float("nan")),
    ("drawdown_brake", 0), ("drawdown_brake", 1), ("drawdown_brake", True),
    ("drawdown_brake", float("nan")),
    ("signal_days", 0), ("signal_days", True), ("signal_days", 1.5),
    ("entry_slope_days", 0), ("entry_slope_days", True), ("entry_slope_days", 1.5),
    ("dynamic_entry", 1),
    ("rebalance_band", 0), ("rebalance_band", 1.1), ("rebalance_band", True),
    ("strict_cap_rebalance", 1), ("conservative_cash_timing", 0),
    ("cash_sleeve_trade_bps", -1), ("cash_sleeve_trade_bps", 10_000), ("cash_sleeve_trade_bps", True),
])
def test_invalid_dynamic_sizing_is_rejected(config, name, value):
    with pytest.raises(ValueError):
        replace(_dynamic_config(config), **{name: value})


@pytest.mark.parametrize(("name", "value"), [
    ("capital", 0), ("capital", float("nan")), ("capital", float("inf")),
    ("position_fraction", -0.1), ("position_fraction", 1.1),
    ("fee_bps", -1), ("slippage_bps", 10_000), ("fee_bps", True),
    ("trend_days", 0), ("entry_days", 2.5), ("max_holding_days", True),
    ("max_holding_days", 0), ("max_holding_days", -1), ("max_holding_days", 2.5),
    ("strategy", "unknown"), ("entry_slope_days", 3), ("dynamic_entry", True),
])
def test_invalid_config_is_rejected(config, name, value):
    with pytest.raises(ValueError):
        replace(config, **{name: value})


@pytest.mark.parametrize(("column", "value"), [
    ("Open", 0), ("Close", float("nan")), ("High", float("inf")),
    ("High", 1), ("Low", 999),
])
def test_invalid_prices_are_rejected(prices, config, column, value):
    broken = prices.astype({"Open": float, "High": float, "Low": float, "Close": float})
    broken.loc[3, column] = value
    with pytest.raises(ValueError, match="OHLC"):
        run_swing_backtest(broken, "2020-01-06", "2020-01-09", config)


def test_cash_return_applies_after_open_fills_on_both_legs(prices, config):
    sleeve = prices.assign(CashReturn=0.01)
    sleeve.loc[:2, "CashReturn"] = float("nan")  # warmup rows are never used
    result = run_swing_backtest(sleeve, "2020-01-06", "2020-01-09", config)
    # Day one earns nothing; the 01-08 sale proceeds earn that day's return.
    expected = (500 * 1.01 + 500 / 120 * 80) * 1.01 ** 2
    assert result.summary["final_equity"] == pytest.approx(expected)
    assert result.summary["cash_sleeve_pnl"] == pytest.approx(expected - (1000 - 500 / 3))
    assert result.daily.iloc[-1]["matched_benchmark_equity"] == pytest.approx(500 * 1.01 ** 3 + 1000 / 120 * 90 / 2)
    plain = run_swing_backtest(prices, "2020-01-06", "2020-01-09", config)
    zero = run_swing_backtest(prices.assign(CashReturn=0.0), "2020-01-06", "2020-01-09", config)
    pd.testing.assert_frame_equal(plain.daily, zero.daily, check_dtype=False)
    assert plain.summary["cash_sleeve_pnl"] == 0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, 1, "x"])
def test_invalid_cash_return_is_rejected(prices, config, value):
    broken = prices.assign(CashReturn=0.01).astype({"CashReturn": object})
    broken.loc[4, "CashReturn"] = value
    with pytest.raises(ValueError, match="CashReturn"):
        run_swing_backtest(broken, "2020-01-06", "2020-01-09", config)
    broken_rf = prices.assign(RiskFreeReturn=0.001).astype({"RiskFreeReturn": object})
    broken_rf.loc[4, "RiskFreeReturn"] = value
    with pytest.raises(ValueError, match="RiskFreeReturn"):
        run_swing_backtest(broken_rf, "2020-01-06", "2020-01-09", config)


def test_no_strict_cap_rebalance_eliminates_micro_trims_until_band_is_breached(config):
    # Smooth steady uptrend: target_weight stays pinned at max_position_fraction=0.5.
    prices = _prices([100 * 1.003 ** i for i in range(100)])
    start, end = prices["Date"].iloc[[60, -1]].dt.strftime("%Y-%m-%d")
    base = replace(_dynamic_config(config), fee_bps=0, slippage_bps=0, dynamic_entry=True)
    strict = run_swing_backtest(prices, start, end, replace(base, strict_cap_rebalance=True))
    banded = run_swing_backtest(prices, start, end, replace(base, strict_cap_rebalance=False))
    assert strict.summary["rebalance_count"] >= 15
    assert banded.summary["rebalance_count"] == 0
    # Once price rallies enough to push weight above 0.55 (> cap + 0.05 band), it does rebalance.
    steep = _prices([100 * 1.003 ** i for i in range(60)] + [120 * 1.02 ** i for i in range(25)])
    s0, s1 = steep["Date"].iloc[[60, -1]].dt.strftime("%Y-%m-%d")
    steep_res = run_swing_backtest(steep, s0, s1, replace(base, strict_cap_rebalance=False))
    assert 0 < steep_res.summary["rebalance_count"] <= 3


def test_paired_cash_sleeve_trade_cost_deducts_on_both_sides_without_borrowing(prices, config):
    cfg = replace(config, fee_bps=10, slippage_bps=0, cash_sleeve_trade_bps=20)
    result = run_swing_backtest(prices, "2020-01-06", "2020-01-09", cfg)
    # BUY spends 500 = delta * 120 * (1 + 0.001 + 0.002); SELL receives delta * 80 * (1 - 0.001 - 0.002).
    units = 500 / (120 * 1.003)
    expected_equity = 500 + units * 80 * 0.997
    expected_sleeve_cost = units * (120 + 80) * 0.002
    assert result.summary["final_equity"] == pytest.approx(expected_equity)
    assert result.summary["total_sleeve_trade_costs"] == pytest.approx(expected_sleeve_cost)
    assert (result.daily["cash"] >= -1e-10).all()
    # Even at 100% allocation, cash never goes negative.
    full_alloc = run_swing_backtest(prices, "2020-01-06", "2020-01-09", replace(cfg, position_fraction=1.0))
    assert (full_alloc.daily["cash"] >= -1e-10).all()


def test_conservative_cash_timing_blocks_overnight_bond_freeride_on_sell_day(prices, config):
    # On 2020-01-08 (exit at Open=80), CashReturn spikes +5% while RiskFreeReturn is +0.1%.
    sleeve = prices.assign(CashReturn=0.0, RiskFreeReturn=0.001)
    sleeve.loc[5, "CashReturn"] = 0.05  # 2020-01-08 big overnight bond rally
    legacy = run_swing_backtest(sleeve, "2020-01-06", "2020-01-09",
                                replace(config, conservative_cash_timing=False))
    audited = run_swing_backtest(sleeve, "2020-01-06", "2020-01-09",
                                 replace(config, conservative_cash_timing=True))
    sale_proceeds = 500 / 120 * 80
    # Legacy awards +5% to both pre-open cash (500) and newly freed sale proceeds.
    assert legacy.summary["final_equity"] == pytest.approx((500 + sale_proceeds) * 1.05)
    # Audited awards +5% ONLY to pre-open cash (500); newly freed sale proceeds earn RiskFreeReturn (+0.1%).
    assert audited.summary["final_equity"] == pytest.approx(500 * 1.05 + sale_proceeds * 1.001)


def test_excess_sharpe_subtracts_risk_free_return(prices, config):
    plain = run_swing_backtest(prices, "2020-01-06", "2020-01-09", config)
    assert plain.summary["sharpe_excess_cash_rate"] is None
    with_rf = run_swing_backtest(prices.assign(CashReturn=0.005, RiskFreeReturn=0.005),
                                 "2020-01-06", "2020-01-09", config)
    assert with_rf.summary["sharpe_excess_cash_rate"] is not None
    assert with_rf.summary["sharpe_excess_cash_rate"] < with_rf.summary["sharpe_zero_cash_rate"]


def test_signal_equal_trend_keeps_positive_target_weight(config):
    from tradingagents.swing import add_signals

    # Constant price after warmup: signal_price == trend exactly, leave=False -> target_weight stays > 0.
    prices = _prices([100.0] * 70)
    cfg = replace(_dynamic_config(config), trend_days=60, signal_days=5, trend_buffer=0.0)
    sig = add_signals(prices.copy(), cfg)
    assert not bool(sig["leave"].iloc[-1])
    assert float(sig["target_weight"].iloc[-1]) > 0.0


def test_approved_orders_never_backfills_unlogged_exit(prices, config):
    # Without approved_orders, 2020-01-08 exits at Open=80.
    ideal = run_swing_backtest(prices, "2020-01-06", "2020-01-09", config)
    assert ideal.trades["action"].tolist() == ["BUY", "SELL"]
    # With approved_orders logging only the 2020-01-06 BUY and missing 2020-01-08 SELL:
    approved = {"2020-01-06": ("BUY", 0.5), "2020-01-07": ("HOLD", None), "2020-01-09": ("HOLD", None)}
    replayed = run_swing_backtest(prices, "2020-01-06", "2020-01-09", config, approved_orders=approved)
    assert replayed.trades["action"].tolist() == ["BUY"]
    assert replayed.summary["open_position"] is True
    assert replayed.summary["missed_sessions"] == 1
    assert replayed.summary["missed_actionable_signals"] == 1


def test_entry_slope_filter_waits_for_a_rising_trend_without_future_data(config):
    closes = [110, 108, 106, 104, 102, 100, 98, 105, 106, 107, 108, 109]
    cfg = replace(config, strategy="trend", trend_days=4, max_holding_days=None)
    plain = run_swing_backtest(_prices(closes), "2020-01-10", "2020-01-16", cfg)
    filtered = run_swing_backtest(_prices(closes), "2020-01-10", "2020-01-16", replace(cfg, entry_slope_days=3))
    # The close crosses above a still-falling average on 01-10; the average rises above its 3-session-old value on 01-14.
    assert plain.trades["fill_date"].tolist() == [pd.Timestamp("2020-01-13")]
    assert filtered.trades["fill_date"].tolist() == [pd.Timestamp("2020-01-15")]
    prefix = run_swing_backtest(_prices([*closes[:10], 1, 1]), "2020-01-10", "2020-01-14",
                                replace(cfg, entry_slope_days=3))
    pd.testing.assert_frame_equal(prefix.daily, filtered.daily.iloc[:3].reset_index(drop=True), check_dtype=False)


def test_rounding_noise_in_adjusted_high_low_is_accepted(prices, config):
    noisy = prices.astype({"High": float, "Low": float})
    noisy.loc[3, "High"] = max(noisy.loc[3, "Open"], noisy.loc[3, "Close"]) * (1 - 1e-16)
    noisy.loc[4, "Low"] = min(noisy.loc[4, "Open"], noisy.loc[4, "Close"]) * (1 + 1e-16)
    run_swing_backtest(noisy, "2020-01-06", "2020-01-09", config)


def test_dates_and_warmup_are_validated(prices, config):
    duplicated = pd.concat([prices.iloc[:2], prices.iloc[1:]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        run_swing_backtest(duplicated, "2020-01-06", "2020-01-09", config)
    with pytest.raises(ValueError, match="ordered"):
        run_swing_backtest(prices.iloc[::-1], "2020-01-06", "2020-01-09", config)
    with pytest.raises(ValueError, match="warmup"):
        run_swing_backtest(prices, "2020-01-02", "2020-01-09", config)
    with pytest.raises(ValueError, match="no price"):
        run_swing_backtest(prices, "2020-02-01", "2020-02-02", config)
    with pytest.raises(ValueError, match="start"):
        run_swing_backtest(prices, "2020-01-09", "2020-01-06", config)


def test_loader_requests_adjusted_prices_and_includes_end_day(monkeypatch):
    from tradingagents.dataflows.vendors.yahoo import ohlcv

    data = _prices([100, 101, 102]).set_index("Date")
    data.index = pd.DatetimeIndex(["2020-01-08", "2020-01-09", "2020-01-13"], tz="America/New_York", name="Date")
    calls = []

    def history(**kwargs):
        calls.append(kwargs)
        return data

    monkeypatch.setattr(ohlcv.yf, "Ticker", lambda symbol: SimpleNamespace(history=history))
    result = ohlcv.load_daily_prices("QQQ", "2020-01-08", "2020-01-10")
    assert calls == [{"start": "2020-01-08", "end": "2020-01-11", "auto_adjust": True, "actions": False}]
    assert result["Date"].dt.strftime("%Y-%m-%d").tolist() == ["2020-01-08", "2020-01-09"]
    assert result["Date"].dt.tz is None
    with pytest.raises(ValueError, match="before today"):
        ohlcv.load_daily_prices("QQQ", "2020-01-01", "2999-01-01")


@pytest.mark.parametrize(("holding_limit", "dynamic"), [(None, False), (20, False), (None, True)])
def test_csv_cli_saves_a_replayable_run_without_overwriting(tmp_path, capsys, holding_limit, dynamic):
    prices = _prices(list(range(100, 190)))
    source = tmp_path / "input.csv"
    prices.to_csv(source, index=False)
    start, end = prices["Date"].iloc[[55, -1]].dt.strftime("%Y-%m-%d")
    args = ["--ticker", "QQQ", "--start", start, "--end", end,
            "--prices-csv", str(source), "--output", str(tmp_path / "runs")]
    if holding_limit is not None:
        args.extend(["--max-holding-days", str(holding_limit)])
    if dynamic:
        args.extend(["--strategy", "trend", "--trend-days", "50", "--target-volatility", "0.06",
                     "--trend-buffer", "0.01", "--drawdown-brake", "0.06", "--signal-days", "5",
                     "--entry-slope-days", "5", "--dynamic-entry", "--no-strict-cap-rebalance",
                     "--cash-sleeve-trade-bps", "6", "--conservative-cash-timing"])
    main(args)
    main(args)
    outputs = list((tmp_path / "runs").iterdir())
    assert len(outputs) == 2
    output = outputs[0]
    assert {p.name for p in output.iterdir()} == {"daily.csv", "trades.csv", "prices.csv", "summary.json"}
    report = json.loads((output / "summary.json").read_text())
    assert report["config"]["max_holding_days"] == holding_limit
    assert report["config"]["target_volatility"] == (0.06 if dynamic else None)
    assert report["config"]["trend_buffer"] == (0.01 if dynamic else 0)
    assert report["config"]["drawdown_brake"] == (0.06 if dynamic else None)
    assert report["config"]["signal_days"] == (5 if dynamic else 1)
    assert report["config"]["entry_slope_days"] == (5 if dynamic else None)
    assert report["config"]["dynamic_entry"] is dynamic
    assert report["config"]["strict_cap_rebalance"] is (not dynamic)
    assert report["config"]["cash_sleeve_trade_bps"] == (6 if dynamic else 0)
    assert report["config"]["conservative_cash_timing"] is dynamic
    replay = run_swing_backtest(pd.read_csv(output / "prices.csv"), start, end, SwingConfig(**report["config"]))
    assert replay.summary == report["summary"]
    assert "Saved:" in capsys.readouterr().out
