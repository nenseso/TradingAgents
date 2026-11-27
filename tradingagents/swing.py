"""Deterministic daily swing research: breakout, pullback or trend, next-open fills.

Prices must be split/dividend-adjusted OHLC. Positions use synthetic fractional
units, not broker shares; adjusted returns imply dividend reinvestment. Cash
earns zero unless prices carry a ``CashReturn`` column: the decimal return of
uninvested money from the prior close to each close (T-bills or a bond fund),
applied after open fills to strategy and benchmark cash alike. Open positions
are marked at the last close, never forcibly sold.

    python -m tradingagents.swing --ticker QQQ --start 2020-01-01 --end 2026-11-12
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import pandas as pd

from tradingagents.dataflows.errors import VendorError


@dataclass(frozen=True)
class SwingConfig:
    trend_days: int = 50
    entry_days: int = 20
    exit_days: int = 10
    max_holding_days: int | None = None
    capital: float = 10_000
    position_fraction: float = 0.25
    fee_bps: float = 1
    slippage_bps: float = 5
    strategy: Literal["breakout", "pullback", "trend"] = "breakout"
    target_volatility: float | None = None
    volatility_days: int = 20
    max_position_fraction: float = 0.5
    trend_buffer: float = 0.0
    drawdown_brake: float | None = None
    signal_days: int = 1
    entry_slope_days: int | None = None
    dynamic_entry: bool = False
    rebalance_band: float = 0.05
    strict_cap_rebalance: bool = True
    cash_sleeve_trade_bps: float = 0.0
    conservative_cash_timing: bool = False

    def __post_init__(self):
        if self.strategy not in {"breakout", "pullback", "trend"}:
            raise ValueError("strategy must be breakout, pullback or trend")
        for name in ("trend_days", "entry_days", "exit_days", "max_holding_days", "volatility_days",
                     "signal_days", "entry_slope_days"):
            value = getattr(self, name)
            if name in {"max_holding_days", "entry_slope_days"} and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("capital", "position_fraction", "fee_bps", "slippage_bps", "max_position_fraction",
                     "trend_buffer", "rebalance_band", "cash_sleeve_trade_bps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.capital <= 0 or not 0 < self.position_fraction <= 1:
            raise ValueError("capital must be positive and position_fraction in (0, 1]")
        if not 0 <= self.fee_bps < 10_000 or not 0 <= self.slippage_bps < 10_000:
            raise ValueError("fee_bps and slippage_bps must be in [0, 10000)")
        if not 0 <= self.cash_sleeve_trade_bps < 10_000 or self.fee_bps + self.cash_sleeve_trade_bps >= 10_000:
            raise ValueError("cash_sleeve_trade_bps must be in [0, 10000) and fee_bps + cash_sleeve_trade_bps < 10000")
        if not 0 < self.rebalance_band <= 1:
            raise ValueError("rebalance_band must be in (0, 1]")
        if not isinstance(self.strict_cap_rebalance, bool) or not isinstance(self.conservative_cash_timing, bool):
            raise ValueError("strict_cap_rebalance and conservative_cash_timing must be booleans")
        if not 0 < self.max_position_fraction <= 1 or self.volatility_days < 2:
            raise ValueError("max_position_fraction must be in (0, 1] and volatility_days >= 2")
        if not 0 <= self.trend_buffer < 1 or (self.trend_buffer and self.strategy != "trend"):
            raise ValueError("trend_buffer must be in [0, 1) and requires trend strategy")
        if self.signal_days != 1 and self.strategy != "trend":
            raise ValueError("signal_days smoothing requires trend strategy")
        if self.entry_slope_days is not None and self.strategy != "trend":
            raise ValueError("entry_slope_days requires trend strategy")
        if not isinstance(self.dynamic_entry, bool):
            raise ValueError("dynamic_entry must be a boolean")
        if self.dynamic_entry and self.target_volatility is None:
            raise ValueError("dynamic_entry requires dynamic sizing")
        if self.drawdown_brake is not None and (
                isinstance(self.drawdown_brake, bool)
                or not isinstance(self.drawdown_brake, (int, float))
                or not math.isfinite(self.drawdown_brake) or not 0 < self.drawdown_brake < 1
                or self.target_volatility is None):
            raise ValueError("drawdown_brake must be in (0, 1) and requires dynamic sizing")
        if self.target_volatility is not None:
            if (isinstance(self.target_volatility, bool)
                    or not isinstance(self.target_volatility, (int, float))
                    or not math.isfinite(self.target_volatility)
                    or not 0 < self.target_volatility <= 1):
                raise ValueError("target_volatility must be an annualized fraction in (0, 1]")
            if self.strategy != "trend" or self.max_holding_days is not None:
                raise ValueError("dynamic sizing requires trend strategy without a holding limit")
            if self.position_fraction > self.max_position_fraction:
                raise ValueError("initial position_fraction exceeds the dynamic position cap")

    @property
    def warmup_bars(self) -> int:
        return max(self.trend_days, self.entry_days + 1, self.exit_days + 1,
                   self.volatility_days + 1 if self.target_volatility is not None else 0,
                   50 if self.target_volatility is not None else 0, self.signal_days)


@dataclass
class SwingResult:
    daily: pd.DataFrame
    trades: pd.DataFrame
    summary: dict


def _date(value: str) -> pd.Timestamp:
    parsed = pd.to_datetime(value, format="%Y-%m-%d")
    if pd.isna(parsed) or parsed.strftime("%Y-%m-%d") != value:
        raise ValueError("dates must use YYYY-MM-DD")
    return parsed


def add_signals(bars: pd.DataFrame, cfg: SwingConfig) -> pd.DataFrame:
    """Add close-time enter/leave flags (and dynamic target weights) that use data up to each close only."""
    # shortcut: supplied bars define sessions; add an exchange calendar before production use.
    bars["trend"] = bars["Close"].rolling(cfg.trend_days).mean()
    uptrend = bars["Close"] > bars["trend"]
    downtrend = bars["Close"] < bars["trend"]
    if cfg.strategy == "breakout":
        entry = bars["High"].shift(1).rolling(cfg.entry_days).max()
        exit_level = bars["Low"].shift(1).rolling(cfg.exit_days).min()
        bars["enter"] = uptrend & (bars["Close"] > entry)
        bars["leave"] = downtrend | (bars["Close"] < exit_level)
    elif cfg.strategy == "pullback":
        bars["enter"] = uptrend & (bars["Close"] < bars["Close"].rolling(cfg.entry_days).mean())
        bars["leave"] = downtrend | (bars["Close"] > bars["Close"].rolling(cfg.exit_days).mean())
    else:
        signal_price = bars["Close"].rolling(cfg.signal_days).mean()
        bars["enter"] = signal_price > bars["trend"] * (1 + cfg.trend_buffer)
        bars["leave"] = signal_price < bars["trend"] * (1 - cfg.trend_buffer)
        if cfg.entry_slope_days:
            # New entries wait for a measurably rising trend; an unmeasured slope blocks entry.
            bars["enter"] &= bars["trend"] > bars["trend"].shift(cfg.entry_slope_days)
    if cfg.target_volatility is not None:
        volatility = bars["Close"].pct_change().rolling(cfg.volatility_days).std() * math.sqrt(252)
        strength = (bars["Close"].rolling(50).mean() > bars["trend"]).map({True: 1.0, False: 0.5})
        position_allowed = (signal_price >= bars["trend"] * (1 - cfg.trend_buffer)
                            if cfg.trend_buffer else signal_price >= bars["trend"])
        bars["target_weight"] = ((cfg.target_volatility / volatility.clip(lower=1e-12))
                                 .clip(upper=cfg.max_position_fraction) * strength).where(position_allowed, 0.0)
    return bars


def run_swing_backtest(
    prices: pd.DataFrame, start: str, end: str, config: SwingConfig | None = None,
    approved_orders: dict[str, tuple[str, float | None]] | None = None,
) -> SwingResult:
    """One instrument and cash account, with optional trend/volatility rebalancing.

    Close signals use only data available by that close. Exit signals, including
    the holding limit, fill at the following open, so overnight gaps are retained.
    The benchmark holds the same instrument from the first evaluated open with
    the same costs, both at full allocation and at the strategy's entry allocation.
    """
    cfg = config or SwingConfig()
    start_date, end_date = _date(start), _date(end)
    if start_date > end_date:
        raise ValueError("start must be on or before end")
    required = ["Date", "Open", "High", "Low", "Close"]
    if not prices.columns.is_unique or not set(required) <= set(prices.columns):
        raise ValueError(f"prices require unique columns: {', '.join(required)}")
    has_cash_return = "CashReturn" in prices.columns
    has_rf_return = "RiskFreeReturn" in prices.columns
    extra_cols = (["CashReturn"] if has_cash_return else []) + (["RiskFreeReturn"] if has_rf_return else [])
    bars = prices[required + extra_cols].copy()
    bars["Date"] = pd.to_datetime(bars["Date"], format="%Y-%m-%d")
    dates = bars["Date"]
    if (dates.isna().any() or dates.dt.tz is not None
            or not dates.equals(dates.dt.normalize())
            or not dates.is_monotonic_increasing or dates.duplicated().any()):
        raise ValueError("Date must contain ordered, unique, timezone-naive daily dates")
    bars = bars.loc[dates <= end_date].copy()
    ohlc = bars[required[1:]].apply(pd.to_numeric, errors="raise")
    if (ohlc.isna().any().any() or ohlc.isin([math.inf, -math.inf]).any().any()
            or (ohlc <= 0).any().any()
            # Adjusted prices can miss High/Low by a rounding ulp; real breaches are far larger.
            or (ohlc["High"] < ohlc.max(axis=1) * (1 - 1e-9)).any()
            or (ohlc["Low"] > ohlc.min(axis=1) * (1 + 1e-9)).any()):
        raise ValueError("OHLC must be finite, positive and satisfy Low <= Open/Close <= High")
    bars[required[1:]] = ohlc
    first = int(bars["Date"].searchsorted(start_date))
    if first >= len(bars):
        raise ValueError("no price rows in the evaluation range")
    if first < cfg.warmup_bars:
        raise ValueError(f"need at least {cfg.warmup_bars} warmup bars before start")
    if has_cash_return:
        bars["CashReturn"] = pd.to_numeric(bars["CashReturn"], errors="coerce")
        if not bars["CashReturn"].iloc[first:].between(-1, 1, inclusive="neither").all():
            raise ValueError("CashReturn must be a finite daily return between -100% and 100% from start")
    if has_rf_return:
        bars["RiskFreeReturn"] = pd.to_numeric(bars["RiskFreeReturn"], errors="coerce")
        if not bars["RiskFreeReturn"].iloc[first:].between(-1, 1, inclusive="neither").all():
            raise ValueError("RiskFreeReturn must be a finite daily return between -100% and 100% from start")

    bars = add_signals(bars, cfg)
    dynamic = cfg.target_volatility is not None
    prior = bars.iloc[first - 1]
    pending = "BUY" if prior["enter"] else "HOLD"
    signal_date = prior["Date"]
    # shortcut: adjusted fractional units model reinvested returns; add raw-share accounting before broker execution.
    cash, units, held, entry_cost, episode_pnl = cfg.capital, 0.0, 0, 0.0, 0.0
    if pending == "BUY":
        pending_weight = float(prior["target_weight"]) if cfg.dynamic_entry else cfg.position_fraction
        if not math.isfinite(pending_weight) or pending_weight <= 0:
            pending, pending_weight = "HOLD", None
    else:
        pending_weight = None
    peak_equity, braked = cfg.capital, False
    fee, slip = cfg.fee_bps / 10_000, cfg.slippage_bps / 10_000
    sleeve_trade_rate = cfg.cash_sleeve_trade_bps / 10_000
    benchmark_units = cfg.capital / (float(bars.iloc[first]["Open"]) * (1 + slip) * (1 + fee))
    benchmark_cash, cash_pnl, total_sleeve_trade_costs = cfg.capital * (1 - cfg.position_fraction), 0.0, 0.0
    missed_sessions, missed_actionable_signals = 0, 0
    daily, trades = [], []

    for session, row in enumerate(bars.iloc[first:].itertuples(index=False)):
        cash_before_open = cash
        exec_signal, exec_weight = pending, pending_weight
        if approved_orders is not None:
            session_key = row.Date.strftime("%Y-%m-%d")
            if session_key in approved_orders:
                logged_sig, logged_w = approved_orders[session_key]
                if logged_sig == "BUY" and units > 0:
                    exec_signal = "REBALANCE" if logged_w is not None else "HOLD"
                    exec_weight = logged_w
                elif logged_sig == "SELL" and units == 0:
                    exec_signal, exec_weight = "HOLD", None
                elif logged_sig == "REBALANCE" and units == 0:
                    exec_signal = "BUY" if (logged_w is not None and logged_w > 0) else "HOLD"
                    exec_weight = logged_w
                elif logged_sig in {"BUY", "SELL", "REBALANCE", "HOLD"}:
                    exec_signal, exec_weight = logged_sig, logged_w
                else:
                    exec_signal, exec_weight = "HOLD", None
            else:
                exec_signal, exec_weight = "HOLD", None
                missed_sessions += 1
                if pending in {"BUY", "SELL", "REBALANCE"}:
                    missed_actionable_signals += 1
        if (exec_signal == "BUY" and (exec_weight is None or not math.isfinite(exec_weight) or exec_weight <= 0)
                or exec_signal == "REBALANCE" and (exec_weight is None or not math.isfinite(exec_weight))):
            exec_signal, exec_weight = "HOLD", None
        if exec_signal in {"BUY", "SELL", "REBALANCE"}:
            reason = "rebalance" if exec_signal == "REBALANCE" else ("entry" if exec_signal == "BUY" else "exit")
            if exec_signal == "BUY":
                delta = cash * exec_weight / (row.Open * (1 + slip) * (1 + fee + sleeve_trade_rate))
                episode_pnl = 0.0
            elif exec_signal == "SELL":
                delta = -units
            else:
                open_equity = cash + units * row.Open
                desired_delta_value = exec_weight * open_equity - units * row.Open
                direction = 1 if desired_delta_value >= 0 else -1
                cash_per_unit = row.Open * (1 + direction * slip) * (1 + direction * (fee + sleeve_trade_rate))
                unit_cost = direction * (cash_per_unit - row.Open)
                # Solve against equity after costs so fills respect the target without borrowing.
                delta = desired_delta_value / (row.Open + direction * exec_weight * unit_cost)
                delta = (-units if exec_weight == 0 else
                         max(-units, min(delta, cash / (row.Open * (1 + slip) * (1 + fee + sleeve_trade_rate)))))
            buying = delta > 0
            fill = row.Open * (1 + slip if buying else 1 - slip)
            notional = abs(delta) * fill
            trade_fee = notional * fee
            sleeve_trade_cost = notional * sleeve_trade_rate
            if buying:
                entry_cost += notional + trade_fee
                pnl = math.nan
            else:
                sold_cost = entry_cost * (-delta / units)
                entry_cost -= sold_cost
                pnl = notional - trade_fee - sold_cost
                episode_pnl += pnl
            cash -= delta * fill + trade_fee + sleeve_trade_cost
            total_sleeve_trade_costs += sleeve_trade_cost
            units += delta
            closed = not buying and units == 0
            if notional > 0:
                trades.append({
                    "signal_date": signal_date, "fill_date": row.Date, "action": "BUY" if buying else "SELL",
                    "adjusted_fill_price": fill, "notional": notional, "fee": trade_fee,
                    "pnl": pnl, "holding_sessions": held, "reason": reason,
                    "position_closed": closed, "episode_pnl": episode_pnl if closed else math.nan,
                    "post_fill_weight": units * row.Open / (cash + units * row.Open),
                })
            if closed:
                held, entry_cost = 0, 0.0
        if has_cash_return and session:  # the account opens at the first open, so day one earns nothing
            if cfg.conservative_cash_timing:
                # Only cash held prior to today's open earns the full close-to-close sleeve return;
                # cash freed by selling at today's open earns T-bills only (no overnight bond free-ride).
                untouched_cash = min(max(cash_before_open, 0.0), max(cash, 0.0))
                newly_freed_cash = max(0.0, cash - cash_before_open)
                rf_day = float(row.RiskFreeReturn) if has_rf_return else 0.0
                cash_gain = untouched_cash * row.CashReturn + newly_freed_cash * rf_day
                cash_pnl += cash_gain
                cash += cash_gain
            else:
                # legacy shortcut: the sleeve earns its close-to-close return on post-fill cash.
                cash_pnl += cash * row.CashReturn
                cash *= 1 + row.CashReturn
            benchmark_cash *= 1 + row.CashReturn
        if units:
            held += 1
        equity = cash + units * row.Close
        peak_equity = max(peak_equity, equity)
        was_braked = braked
        if cfg.drawdown_brake is not None:
            account_drawdown = 1 - equity / peak_equity
            if account_drawdown >= cfg.drawdown_brake:
                braked = True
            elif account_drawdown <= cfg.drawdown_brake / 2:
                braked = False
        risk_scale = 0.5 if braked else 1.0
        if units and (row.leave or (
                cfg.max_holding_days is not None and held >= cfg.max_holding_days)):
            pending = "SELL"
            pending_weight = 0.0
        elif not units and row.enter:
            entry_weight = float(row.target_weight) if cfg.dynamic_entry else cfg.position_fraction
            if math.isfinite(entry_weight) and entry_weight > 0:
                pending = "BUY"
                pending_weight = entry_weight * risk_scale
            else:
                pending = "HOLD"
                pending_weight = None
        elif units and dynamic:
            pending_weight = row.target_weight * risk_scale
            weight = units * row.Close / equity
            pending = ("REBALANCE" if abs(weight - pending_weight) >= cfg.rebalance_band
                       or (cfg.strict_cap_rebalance and weight > cfg.max_position_fraction + 1e-12)
                       or was_braked != braked
                       or (braked and weight > pending_weight + 1e-12) else "HOLD")
        else:
            pending = "HOLD"
            pending_weight = None
        signal_date = row.Date
        benchmark = benchmark_units * row.Close
        daily.append({
            "date": row.Date, "cash": cash, "position_value": units * row.Close,
            "equity": equity, "holding_sessions": held, "risk_scale": risk_scale,
            "benchmark_equity": benchmark,
            "matched_benchmark_equity": benchmark_cash + benchmark * cfg.position_fraction,
            "next_open_signal": pending,
            "next_open_target_weight": pending_weight if pending_weight is not None else math.nan,
        })

    curve = pd.DataFrame(daily)
    equity_with_initial = pd.Series([cfg.capital, *curve["equity"]])
    curve["daily_return"] = equity_with_initial.pct_change().iloc[1:].to_numpy()
    curve["drawdown"] = (equity_with_initial / equity_with_initial.cummax() - 1).iloc[1:].to_numpy()
    fills = pd.DataFrame(trades, columns=[
        "signal_date", "fill_date", "action", "adjusted_fill_price", "notional", "fee",
        "pnl", "holding_sessions",
        "reason", "position_closed", "episode_pnl", "post_fill_weight",
    ])
    exits = fills.loc[fills["position_closed"].eq(True)]
    daily_returns = curve["daily_return"]
    volatility = daily_returns.std()
    sharpe_excess = None
    if has_rf_return:
        rf_series = bars["RiskFreeReturn"].iloc[first:].to_numpy(dtype=float).copy()
        rf_series[0] = 0.0
        excess_returns = daily_returns - rf_series
        excess_vol = excess_returns.std()
        if pd.notna(excess_vol) and excess_vol > 0:
            sharpe_excess = float(excess_returns.mean() / excess_vol * math.sqrt(252))
    matched = pd.Series([cfg.capital, *curve["matched_benchmark_equity"]])
    matched_exposure = curve["benchmark_equity"] * cfg.position_fraction / curve["matched_benchmark_equity"]
    exposure = curve["position_value"] / curve["equity"]
    summary = {
        "start": curve["date"].iloc[0].strftime("%Y-%m-%d"),
        "end": curve["date"].iloc[-1].strftime("%Y-%m-%d"),
        "sessions": len(curve), "initial_capital": cfg.capital,
        "final_equity": float(curve["equity"].iloc[-1]),
        "return_pct": float((curve["equity"].iloc[-1] / cfg.capital - 1) * 100),
        "annualized_return_pct": (float(((curve["equity"].iloc[-1] / cfg.capital)
                                         ** (252 / len(curve)) - 1) * 100)
                                  if len(curve) >= 252 else None),
        "max_drawdown_pct": float(curve["drawdown"].min() * 100),
        "sharpe_zero_cash_rate": (float(daily_returns.mean() / volatility * math.sqrt(252))
                                  if pd.notna(volatility) and volatility > 0 else None),
        "sharpe_excess_cash_rate": sharpe_excess,
        "buy_hold_return_pct": float((curve["benchmark_equity"].iloc[-1] / cfg.capital - 1) * 100),
        "matched_buy_hold_return_pct": float((curve["matched_benchmark_equity"].iloc[-1] / cfg.capital - 1) * 100),
        "matched_buy_hold_max_drawdown_pct": float((matched / matched.cummax() - 1).min() * 100),
        "matched_buy_hold_mean_exposure_pct": float(matched_exposure.mean() * 100),
        "matched_buy_hold_max_exposure_pct": float(matched_exposure.max() * 100),
        "mean_exposure_pct": float(exposure.mean() * 100),
        "max_exposure_pct": float(exposure.max() * 100),
        "invested_sessions_pct": float((curve["position_value"] > 0).mean() * 100),
        "mean_holding_sessions": float(exits["holding_sessions"].mean()) if len(exits) else None,
        "max_holding_sessions": int(curve["holding_sessions"].max()),
        "closed_trades": len(exits), "total_fees": float(fills["fee"].sum()),
        "total_sleeve_trade_costs": total_sleeve_trade_costs,
        "cash_sleeve_pnl": cash_pnl,
        "win_rate_pct": float((exits["episode_pnl"] > 0).mean() * 100) if len(exits) else None,
        "open_position": bool(units), "latest_signal": pending,
        "latest_target_weight": pending_weight,
        "rebalance_count": int((fills["reason"] == "rebalance").sum()),
        "risk_reduced_sessions": int((curve["risk_scale"] < 1).sum()),
        "missed_sessions": missed_sessions,
        "missed_actionable_signals": missed_actionable_signals,
    }
    return SwingResult(curve, fills, summary)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ticker", default="QQQ")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True, help="inclusive; before today in New York")
    parser.add_argument("--prices-csv", type=Path, help="saved adjusted OHLC, including warmup bars")
    parser.add_argument("--capital", type=float, default=10_000)
    parser.add_argument("--position-fraction", type=float, default=0.25)
    parser.add_argument("--fee-bps", type=float, default=1)
    parser.add_argument("--slippage-bps", type=float, default=5)
    parser.add_argument("--strategy", choices=["breakout", "pullback", "trend"], default="breakout")
    parser.add_argument("--trend-days", type=int, default=50)
    parser.add_argument("--entry-days", type=int, default=20, help="prior highs for breakout; close average for pullback; unused for trend")
    parser.add_argument("--exit-days", type=int, default=10, help="prior lows for breakout; close average for pullback; unused for trend")
    parser.add_argument("--max-holding-days", type=int, default=None,
                        help="optional positive holding limit; default: signal-based exits only")
    parser.add_argument("--target-volatility", type=float, default=None,
                        help="enable trend/volatility sizing with an annualized account volatility target")
    parser.add_argument("--volatility-days", type=int, default=20)
    parser.add_argument("--max-position-fraction", type=float, default=0.5,
                        help="dynamic target cap; prices may drift beyond it between fills")
    parser.add_argument("--trend-buffer", type=float, default=0,
                        help="fractional band around the trend average, e.g. 0.01")
    parser.add_argument("--drawdown-brake", type=float, default=None,
                        help="halve risk at this account drawdown; restore below half the threshold")
    parser.add_argument("--signal-days", type=int, default=1,
                        help="average this many closes before the trend comparison")
    parser.add_argument("--entry-slope-days", type=int, default=None,
                        help="trend only: enter only when the trend average exceeds its value this many sessions ago")
    parser.add_argument("--dynamic-entry", action="store_true",
                        help="dynamic sizing only: size initial entries at target_weight instead of fixed position_fraction")
    parser.add_argument("--rebalance-band", type=float, default=0.05,
                        help="minimum absolute weight deviation required to trigger a dynamic rebalance")
    parser.add_argument("--no-strict-cap-rebalance", action="store_true",
                        help="do not trigger micro-rebalances when drift exceeds max_position_fraction by < rebalance_band")
    parser.add_argument("--cash-sleeve-trade-bps", type=float, default=0.0,
                        help="paired cash-sleeve trading cost (bps) charged on each equity trade notional")
    parser.add_argument("--conservative-cash-timing", action="store_true",
                        help="prevent newly freed open-sale cash from earning prior-close-to-close sleeve return")
    parser.add_argument("--output", type=Path, default=Path("results/swing"))
    args = parser.parse_args(argv)
    from tradingagents.dataflows.symbols import safe_ticker_component

    try:
        ticker = safe_ticker_component(args.ticker.strip().upper())
        cfg = SwingConfig(capital=args.capital, position_fraction=args.position_fraction,
                          fee_bps=args.fee_bps, slippage_bps=args.slippage_bps,
                          strategy=args.strategy, trend_days=args.trend_days,
                          entry_days=args.entry_days, exit_days=args.exit_days,
                          max_holding_days=args.max_holding_days,
                          target_volatility=args.target_volatility,
                          volatility_days=args.volatility_days,
                          max_position_fraction=args.max_position_fraction,
                          trend_buffer=args.trend_buffer,
                          drawdown_brake=args.drawdown_brake,
                          signal_days=args.signal_days,
                          entry_slope_days=args.entry_slope_days,
                          dynamic_entry=args.dynamic_entry,
                          rebalance_band=args.rebalance_band,
                          strict_cap_rebalance=not args.no_strict_cap_rebalance,
                          cash_sleeve_trade_bps=args.cash_sleeve_trade_bps,
                          conservative_cash_timing=args.conservative_cash_timing)
        start, end = _date(args.start), _date(args.end)
        if start > end:
            raise ValueError("start must be on or before end")
        if args.prices_csv:
            prices = pd.read_csv(args.prices_csv)
        else:
            from tradingagents.dataflows.vendors.yahoo.ohlcv import load_daily_prices

            prices = load_daily_prices(ticker, (start - pd.Timedelta(days=cfg.warmup_bars * 3)).strftime("%Y-%m-%d"), args.end)
        result = run_swing_backtest(prices, args.start, args.end, cfg)
        # A new run directory keeps previous research results from being overwritten.
        args.output.mkdir(parents=True, exist_ok=True)
        output = args.output / f"{ticker}_{args.start}_{args.end}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
        output.mkdir()
        prices.to_csv(output / "prices.csv", index=False, date_format="%Y-%m-%d")
        result.daily.to_csv(output / "daily.csv", index=False, date_format="%Y-%m-%d")
        result.trades.to_csv(output / "trades.csv", index=False, date_format="%Y-%m-%d")
        report = {"ticker": ticker, "config": asdict(cfg), "summary": result.summary,
                  "assumptions": "Adjusted OHLC; synthetic fractional units; cash earns a CashReturn column if supplied, else zero; next-open fills; fees/slippage per side; final positions marked to market. Research only."}
        (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (ValueError, OSError, VendorError) as exc:
        parser.exit(2, f"Swing backtest failed: {exc}\n")
    print(json.dumps(result.summary, indent=2, allow_nan=False))
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
