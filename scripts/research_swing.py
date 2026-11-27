"""Compare fixed QQQ swing candidates; pre-2020 selection, labeled post-hoc checks; forward paper journal.

    python scripts/research_swing.py --prices-csv <adjusted-prices.csv> --end 2026-11-12
"""

from __future__ import annotations

import argparse
import contextlib
import csv as csv_mod
import fcntl
import hashlib
import json
import math
import shutil
import statistics
import tempfile
from dataclasses import asdict, replace
from datetime import UTC, datetime
from functools import lru_cache
from itertools import product
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tradingagents.swing import SwingConfig, add_signals, run_swing_backtest


def candidates() -> list[SwingConfig]:
    configs = [
        SwingConfig(trend_days=t, entry_days=e, exit_days=x, max_holding_days=20)
        for t, e, x in product((50, 100), (5, 20), (10, 20))
    ]
    configs += [
        SwingConfig(strategy="pullback", trend_days=t, entry_days=p, exit_days=p,
                    max_holding_days=h)
        for t, p, h in product((50, 100, 200), (3, 5), (10, 20))
    ]
    configs += [SwingConfig(strategy="trend", trend_days=t, max_holding_days=20) for t in (50, 100, 200)]
    return configs


def dynamic_candidates() -> list[SwingConfig]:
    return [SwingConfig(strategy="trend", trend_days=200, target_volatility=v,
                        volatility_days=d, max_position_fraction=0.5)
            for v, d in product((0.04, 0.06, 0.08), (20, 60))]


def full_history_candidates() -> list[SwingConfig]:
    return [SwingConfig(strategy="trend", trend_days=200, target_volatility=v,
                        volatility_days=d, max_position_fraction=0.5,
                        trend_buffer=b, drawdown_brake=r, signal_days=s)
            for v, d, b, r, s in product((0.06, 0.08, 0.10), (20, 60),
                                         (0.0, 0.01), (None, 0.06), (1, 5))]


def select_full_history(records: list[dict], max_drawdown_pct: float) -> dict | None:
    eligible = [r for r in records if r["full_history"]["max_drawdown_pct"] >= -max_drawdown_pct
                and r["full_history"]["return_pct"] > 0]
    return max(eligible, key=lambda r: (r["full_history"]["return_pct"],
                                      r["full_history"]["max_drawdown_pct"]), default=None)


def full_history_research(prices_csv: Path, end: str, output: Path,
                          max_drawdown_pct: float = 10) -> Path:
    """Historical optimization on one continuous account from 2000, including all costs."""
    if not math.isfinite(max_drawdown_pct) or not 0 < max_drawdown_pct < 100:
        raise ValueError("max_drawdown_pct must be between 0 and 100")
    end_date = pd.to_datetime(end, format="%Y-%m-%d")
    if pd.isna(end_date) or end_date < pd.Timestamp("2000-01-01") or end_date.strftime("%Y-%m-%d") != end:
        raise ValueError("end must use YYYY-MM-DD and be in 2000 or later")
    prices = pd.read_csv(prices_csv)
    configs = full_history_candidates()
    output.mkdir(parents=True, exist_ok=True)
    run = output / f"QQQ_full_history_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run.mkdir()

    def save(name, value):
        (run / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    save("manifest.json", {
        "ticker": "QQQ", "evaluation_window": ["2000-01-01", end],
        "prices_csv": str(prices_csv.resolve()),
        "prices_sha256": hashlib.sha256(prices_csv.read_bytes()).hexdigest(),
        "max_drawdown_pct": max_drawdown_pct, "candidate_count": len(configs),
        "candidates": [asdict(c) for c in configs],
        "selection_rule": "Maximize full-period net return subject to full-period drawdown limit and positive return. Cost stress is reported independently, never relabeled as validation.",
        "risk_rule": "Compare either the latest close or a 5-close mean with 200-day entry/exit bands of 0 or 1%. Optional 6% account-drawdown brake halves target weights and new entries until recovery to 3%. Account high-water mark is never reset. Initial entry is 25%, max target 50%, no leverage; next-open fills retain gaps.",
        "limitation": "Full-history retrospective optimization on already examined data. No untouched holdout or prospective evidence. No automatic promotion to default.",
    })
    baseline_config = SwingConfig(strategy="trend", trend_days=200,
                                  target_volatility=0.08, volatility_days=20)
    baseline = run_swing_backtest(prices, "2000-01-01", end, baseline_config)
    records = []
    for index, config in enumerate(configs):
        full = run_swing_backtest(prices, "2000-01-01", end, config)
        stress = run_swing_backtest(prices, "2000-01-01", end,
                                   replace(config, fee_bps=5, slippage_bps=15))
        records.append({"id": index, "config": asdict(config),
                        "full_history": full.summary, "cost_stress": stress.summary})
    save("candidates.json", records)
    pd.json_normalize(records, sep="_").to_csv(run / "candidates.csv", index=False)
    selected = select_full_history(records, max_drawdown_pct)
    save("selection.json", selected)

    def meets_goal(summary):
        return (summary["max_drawdown_pct"] >= -max_drawdown_pct
                and summary["return_pct"] > summary["matched_buy_hold_return_pct"])

    result = None
    if selected:
        config = SwingConfig(**selected["config"])
        chosen = run_swing_backtest(prices, "2000-01-01", end, config)
        stressed = run_swing_backtest(prices, "2000-01-01", end,
                                     replace(config, fee_bps=5, slippage_bps=15))
        for name, evaluation in (("selected", chosen), ("cost_stress", stressed)):
            evaluation.daily.to_csv(run / f"{name}_daily.csv", index=False, date_format="%Y-%m-%d")
            evaluation.trades.to_csv(run / f"{name}_trades.csv", index=False, date_format="%Y-%m-%d")
        result = chosen.summary
    baseline.daily.to_csv(run / "baseline_daily.csv", index=False, date_format="%Y-%m-%d")
    save("comparison.json", {
        "evaluation_window": [baseline.summary["start"], baseline.summary["end"]],
        "analysis_type": "full_history_retrospective_optimization",
        "baseline_config": asdict(baseline_config), "baseline": baseline.summary,
        "selected_config": selected["config"] if selected else None,
        "selected": result, "cost_stress": selected["cost_stress"] if selected else None,
        "meets_goal": bool(result and meets_goal(result)),
        "stress_meets_goal": bool(selected and meets_goal(selected["cost_stress"])),
        "qualified_count": sum(r["full_history"]["max_drawdown_pct"] >= -max_drawdown_pct for r in records),
        "beating_benchmark_count": sum(meets_goal(r["full_history"]) for r in records),
        "robust_goal_count": sum(meets_goal(r["full_history"]) and meets_goal(r["cost_stress"]) for r in records),
        "benchmark": "25% initial QQQ investment, 75% zero-interest cash, held continuously; passive exposure drifts. Same prices and per-side costs. Candidate first entry 25%, max 50% target, no leverage; braked re-entries are halved. Actual close exposure may drift above 50%.",
        "limitation": "Parameters selected on this same full history. This is an optimized historical fit, not independent validation or a future drawdown guarantee.",
    })
    return run


def save_dtb3(path: Path, end: str) -> Path:
    """Freeze FRED DTB3 (percent, discount basis) from 1985 through end as Date,DTB3."""
    from tradingagents.dataflows.vendors.fred import _request

    data = _request("series/observations", {"series_id": "DTB3", "observation_start": "1985-01-01",
                                            "observation_end": end})
    rows = [(o["date"], float(o["value"])) for o in data.get("observations", []) if o.get("value") not in (".", None)]
    if not rows:
        raise ValueError("FRED returned no DTB3 observations")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["Date", "DTB3"]).to_csv(path, index=False)
    return path


def _asof(dates: pd.Series, csv: Path, column: str) -> pd.Series:
    """Last value on or before each session; the file must cover the whole price range."""
    values = pd.read_csv(csv, parse_dates=["Date"])[["Date", column]].dropna().sort_values("Date")
    left_dates = pd.to_datetime(dates).astype("datetime64[ns]")
    values["Date"] = pd.to_datetime(values["Date"]).astype("datetime64[ns]")
    if (values.empty or values["Date"].min() > left_dates.min()
            or values["Date"].max() < left_dates.max() - pd.Timedelta(days=7)):
        raise ValueError(f"{csv.name} must cover every price date")
    return pd.merge_asof(pd.DataFrame({"Date": left_dates}), values, on="Date")[column]


@lru_cache(maxsize=1)
def _nyse_calendar():
    """NYSE trading calendar (holidays and early closes); fails loudly if unavailable."""
    import exchange_calendars as xcals

    return xcals.get_calendar("XNYS", start="1985-01-01", end="2030-12-31")


@lru_cache(maxsize=1)
def _nyse_month_end_sessions() -> pd.Series:
    """Actual last NYSE trading session for every calendar month in the calendar span."""
    sessions = pd.Series(_nyse_calendar().sessions)
    return sessions.groupby(sessions.dt.to_period("M")).last()


def _next_nyse_session(date_str: str) -> str:
    """Next actual NYSE trading session strictly after ``date_str`` (skips weekends and holidays)."""
    cal = _nyse_calendar()
    nxt = pd.Timestamp(date_str).normalize() + pd.Timedelta(days=1)
    return cal.date_to_session(nxt, direction="next").strftime("%Y-%m-%d")


def _latest_nyse_session_before(ny_date) -> str:
    """Most recent actual NYSE trading session strictly before ``ny_date``."""
    cal = _nyse_calendar()
    prev = pd.Timestamp(ny_date).normalize() - pd.Timedelta(days=1)
    return cal.date_to_session(prev, direction="previous").strftime("%Y-%m-%d")


def _nyse_session_open_ny(session_str: str) -> datetime:
    """Actual NYSE opening timestamp in America/New_York time."""
    return _nyse_calendar().session_open(pd.Timestamp(session_str)).tz_convert("America/New_York").to_pydatetime()


def _nyse_session_close_ny(session_str: str) -> datetime:
    """Actual NYSE closing timestamp in America/New_York time (reflects 13:00 ET early closes)."""
    return _nyse_calendar().session_close(pd.Timestamp(session_str)).tz_convert("America/New_York").to_pydatetime()


def _monthly_dual_momentum_flags(bond_csv: Path, cash_csv: Path, spread_bps: float,
                                 months: int, return_missing: bool = False):
    """Month-end dual-momentum decision verified against actual NYSE month-end trading sessions.

    For each completed calendar month ``m``, requires a bond close on the actual last NYSE trading
    session of ``m`` and ``m - months``. If a completed month-end NAV is missing, the prior month's
    decision is carried forward (never silently switching) and the gap is reported in ``missing_months``.
    """
    if type(months) is not int or months < 1:
        raise ValueError("bond_dual_momentum_months must be a positive integer")
    fund = pd.read_csv(bond_csv, parse_dates=["Date"])[["Date", "Close"]].copy()
    fund["Close"] = pd.to_numeric(fund["Close"], errors="coerce")
    fund = (fund.loc[fund["Date"].notna() & np.isfinite(fund["Close"]) & (fund["Close"] > 0)]
            .sort_values("Date").drop_duplicates("Date").reset_index(drop=True))
    if fund.empty:
        raise ValueError(f"{bond_csv.name} contains no price rows")
    fund["Date"] = fund["Date"].dt.normalize()
    f_days = fund["Date"].diff().dt.days
    f_tbill = (_asof(fund["Date"], cash_csv, "DTB3").shift() / 100 - spread_bps / 10_000) * f_days / 365
    fund["tbill_idx"] = (1 + f_tbill.fillna(0.0)).cumprod()
    by_date = fund.set_index("Date")[["Close", "tbill_idx"]]

    me_dates = _nyse_month_end_sessions()
    first_m, last_m = fund["Date"].min().to_period("M"), fund["Date"].max().to_period("M")
    all_months = pd.period_range(first_m, last_m, freq="M")
    max_obs_date = fund["Date"].max()

    me_close: dict[pd.Period, float] = {}
    me_tbill: dict[pd.Period, float] = {}
    missing_months: list[str] = []
    for m in all_months:
        expected = me_dates[m]
        if expected in by_date.index:
            me_close[m] = float(by_date.loc[expected, "Close"])
            me_tbill[m] = float(by_date.loc[expected, "tbill_idx"])
        elif expected <= max_obs_date:
            missing_months.append(f"{m}({expected.strftime('%Y-%m-%d')})")

    flags_dict: dict[pd.Period, bool] = {}
    prev_flag = False
    for m in all_months:
        base_m = m - months
        if m in me_close and base_m in me_close:
            bond_ret = me_close[m] / me_close[base_m] - 1.0
            tbill_ret = me_tbill[m] / me_tbill[base_m] - 1.0
            cur_flag = bool(bond_ret > tbill_ret and bond_ret > 0.0)
        elif (m not in me_close and me_dates[m] <= max_obs_date) or (
                m in me_close and base_m >= first_m and base_m not in me_close):
            # Missing actual NYSE month-end NAV: carry forward previous decision, never silently flip.
            cur_flag = prev_flag
        else:
            cur_flag = prev_flag if me_dates[m] > max_obs_date else False
        flags_dict[m] = cur_flag
        prev_flag = cur_flag

    flags = pd.Series(flags_dict, dtype=bool)
    return (flags, missing_months) if return_missing else flags


def with_cash_return(prices: pd.DataFrame, cash_csv: Path, spread_bps: float,
                     bond_csv: Path | None = None, bond_trend_days: int | None = None,
                     bond_dual_momentum_months: int | None = None,
                     sleeve_switch_bps: float = 0.0) -> pd.DataFrame:
    """Attach the close-to-close return of uninvested money: T-bills, or a Treasury fund.

    T-bills earn the prior session's DTB3 minus a fund-fee spread over calendar days. With a
    bond file, uninvested money holds that fund: always (neither filter set), while its prior
    close exceeds its ``bond_trend_days`` average, or when its prior completed month-end
    trailing ``bond_dual_momentum_months`` return exceeds both T-bills and zero. When
    ``sleeve_switch_bps`` is positive, each sleeve transition deducts that one-way cost.
    """
    if bond_trend_days is not None and bond_dual_momentum_months is not None:
        raise ValueError("specify at most one of bond_trend_days and bond_dual_momentum_months")
    if bond_dual_momentum_months is not None and bond_csv is None:
        raise ValueError("bond_dual_momentum_months requires bond_csv")
    if (isinstance(sleeve_switch_bps, bool) or not isinstance(sleeve_switch_bps, (int, float))
            or not math.isfinite(sleeve_switch_bps) or not 0 <= sleeve_switch_bps < 10_000):
        raise ValueError("sleeve_switch_bps must be finite and in [0, 10000)")
    dates = pd.to_datetime(prices["Date"], format="%Y-%m-%d")
    days = dates.diff().dt.days
    tbill_return = (_asof(dates, cash_csv, "DTB3").shift() / 100 - spread_bps / 10_000) * days / 365
    sleeve = tbill_return
    if bond_csv is not None:
        bond = _asof(dates, bond_csv, "Close")
        bond_return = bond.pct_change()
        up: pd.Series | None = None
        if bond_trend_days:
            fund = pd.read_csv(bond_csv, parse_dates=["Date"]).sort_values("Date")
            fund["Date"] = pd.to_datetime(fund["Date"]).astype("datetime64[ns]")
            fund["up"] = fund["Close"] > fund["Close"].rolling(bond_trend_days).mean()
            up = pd.merge_asof(
                pd.DataFrame({"Date": pd.to_datetime(dates).astype("datetime64[ns]")}),
                fund[["Date", "up"]],
                on="Date",
            )["up"]
            up = up.shift(fill_value=False).astype(bool)
        elif bond_dual_momentum_months:
            flags = _monthly_dual_momentum_flags(bond_csv, cash_csv, spread_bps, bond_dual_momentum_months)
            prior_months = dates.dt.to_period("M") - 1
            up = pd.Series(flags.reindex(prior_months, fill_value=False).to_numpy(dtype=bool), index=dates.index)
        if up is not None:
            bond_return = bond_return.where(up, sleeve)
            if sleeve_switch_bps:
                switched = up.ne(up.shift(1))
                switched.iloc[0] = False
                cost = sleeve_switch_bps / 10_000
                bond_return = bond_return.where(~switched, (1 + bond_return) * (1 - cost) - 1)
        sleeve = bond_return
    return prices.assign(CashReturn=sleeve.to_numpy(), RiskFreeReturn=tbill_return.to_numpy())


def neighborhood(entry_slope_days: int | None = None) -> list[SwingConfig]:
    # Trend lengths stop at 200: QQQ has 207 sessions before 2000, so longer averages cannot warm up.
    return [SwingConfig(strategy="trend", trend_days=t, target_volatility=v, volatility_days=20,
                        signal_days=s, max_position_fraction=0.5, entry_slope_days=entry_slope_days)
            for v, s, t in product((0.05, 0.055, 0.06, 0.065, 0.07), (1, 3, 5, 7, 10), (150, 175, 200))]


def robustness_decision(rows: list[dict], max_drawdown_pct: float = 10,
                        required_gain: float = 0.25) -> dict:
    """Pre-registered rule: adopt the filter only if it widens the drawdown plateau without losing goal hits."""
    def within(summary):
        return summary["max_drawdown_pct"] >= -max_drawdown_pct

    def meets_goal(summary):
        return within(summary) and summary["return_pct"] > summary["matched_buy_hold_return_pct"]

    arms = {}
    for arm in ("control", "slope_filter"):
        group = [r for r in rows if r["arm"] == arm]
        arms[arm] = {
            "points": len(group),
            "drawdown_within_limit_share": sum(within(r["zero_cash"]) for r in group) / len(group),
            "meets_goal_with_cash_share": sum(meets_goal(r["cash"]) for r in group) / len(group),
            "meets_goal_with_cash_stress_share": sum(meets_goal(r["cash_stress"]) for r in group) / len(group),
            "median_zero_cash_return_pct": statistics.median(r["zero_cash"]["return_pct"] for r in group),
            "median_cash_return_pct": statistics.median(r["cash"]["return_pct"] for r in group),
            "median_zero_cash_drawdown_pct": statistics.median(r["zero_cash"]["max_drawdown_pct"] for r in group),
        }
    control, treated = arms["control"], arms["slope_filter"]
    widened = (treated["drawdown_within_limit_share"]
               >= control["drawdown_within_limit_share"] + required_gain)
    kept = treated["meets_goal_with_cash_share"] >= control["meets_goal_with_cash_share"]
    return {"arms": arms, "plateau_widened": widened, "goal_hits_kept": kept,
            "adopt_slope_filter": widened and kept}


def robustness_research(prices_csv: Path, cash_csv: Path, end: str, output: Path,
                        spread_bps: float = 10, slope_days: int = 20) -> Path:
    """One pre-registered test of a rising-trend entry filter across a fixed parameter neighborhood."""
    end_date = pd.to_datetime(end, format="%Y-%m-%d")
    if pd.isna(end_date) or end_date < pd.Timestamp("2000-01-01") or end_date.strftime("%Y-%m-%d") != end:
        raise ValueError("end must use YYYY-MM-DD and be in 2000 or later")
    prices = pd.read_csv(prices_csv)
    cash_prices = with_cash_return(prices, cash_csv, spread_bps)
    output.mkdir(parents=True, exist_ok=True)
    run = output / f"QQQ_robustness_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run.mkdir()

    def save(name, value):
        (run / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Written before any backtest so the rule cannot follow the results.
    save("manifest.json", {
        "ticker": "QQQ", "evaluation_window": ["2000-01-01", end],
        "prices_csv": str(prices_csv.resolve()),
        "prices_sha256": hashlib.sha256(prices_csv.read_bytes()).hexdigest(),
        "cash_csv": str(cash_csv.resolve()),
        "cash_sha256": hashlib.sha256(cash_csv.read_bytes()).hexdigest(),
        "cash_rule": f"FRED DTB3 minus {spread_bps} bps on strategy and benchmark cash, last value on or before each session.",
        "hypothesis": "Binding drawdowns come from whipsaw re-entries while the trend average is flat or falling.",
        "treatment": f"New entries also require the trend average above its value {slope_days} sessions earlier.",
        "neighborhood": [asdict(c) for c in neighborhood()],
        "decision_rule": "Adopt only if the share of neighborhood points with zero-cash base-cost drawdown within 10% rises by at least 25 percentage points, and the share meeting the goal with cash at base cost does not fall.",
        "limitation": "Same QQQ history as earlier searches; this tests one fixed variant, not an independent holdout.",
    })
    rows = []
    for arm, slope in (("control", None), ("slope_filter", slope_days)):
        for config in neighborhood(slope):
            rows.append({
                "arm": arm, "config": asdict(config),
                "zero_cash": run_swing_backtest(prices, "2000-01-01", end, config).summary,
                "cash": run_swing_backtest(cash_prices, "2000-01-01", end, config).summary,
                "cash_stress": run_swing_backtest(cash_prices, "2000-01-01", end,
                                                  replace(config, fee_bps=5, slippage_bps=15)).summary,
            })
    save("neighborhood.json", rows)
    pd.json_normalize(rows, sep="_").to_csv(run / "neighborhood.csv", index=False)
    centre = {r["arm"]: r for r in rows if r["config"]["target_volatility"] == 0.06
              and r["config"]["signal_days"] == 5 and r["config"]["trend_days"] == 200}
    save("decision.json", {**robustness_decision(rows), "centre_point": centre})
    return run


TREASURY_ARMS = ("tbills", "treasuries", "treasuries_trend")


def treasury_decision(rows: list[dict], max_drawdown_pct: float = 10,
                      required_cagr_gain: float = 0.5) -> dict:
    """Pre-registered rule: a bond sleeve must keep the drawdown plateau and add median CAGR."""
    def within(summary):
        return summary["max_drawdown_pct"] >= -max_drawdown_pct

    def meets_goal(summary):
        return within(summary) and summary["return_pct"] > summary["matched_buy_hold_return_pct"]

    arms = {}
    for arm in TREASURY_ARMS:
        group = [r for r in rows if r["arm"] == arm]
        arms[arm] = {
            "points": len(group),
            "drawdown_within_limit_share": sum(within(r["base"]) for r in group) / len(group),
            "meets_goal_share": sum(meets_goal(r["base"]) for r in group) / len(group),
            "meets_goal_stress_share": sum(meets_goal(r["stress"]) for r in group) / len(group),
            "median_cagr_pct": statistics.median(r["base"]["annualized_return_pct"] for r in group),
            "median_return_pct": statistics.median(r["base"]["return_pct"] for r in group),
            "median_drawdown_pct": statistics.median(r["base"]["max_drawdown_pct"] for r in group),
        }
    control = arms["tbills"]
    passed = [arm for arm in TREASURY_ARMS[1:]
              if arms[arm]["drawdown_within_limit_share"] >= control["drawdown_within_limit_share"]
              and arms[arm]["median_cagr_pct"] >= control["median_cagr_pct"] + required_cagr_gain]
    adopted = max(passed, key=lambda a: (arms[a]["drawdown_within_limit_share"], arms[a]["median_cagr_pct"]),
                  default=None)
    return {"arms": arms, "passed": passed, "adopted": adopted}


def treasury_research(prices_csv: Path, cash_csv: Path, bond_csv: Path, end: str, output: Path,
                      spread_bps: float = 10, bond_trend_days: int = 200) -> Path:
    """One pre-registered comparison of T-bills against a Treasury fund for uninvested money."""
    end_date = pd.to_datetime(end, format="%Y-%m-%d")
    if pd.isna(end_date) or end_date < pd.Timestamp("2000-01-01") or end_date.strftime("%Y-%m-%d") != end:
        raise ValueError("end must use YYYY-MM-DD and be in 2000 or later")
    prices = pd.read_csv(prices_csv)
    sleeves = {
        "tbills": with_cash_return(prices, cash_csv, spread_bps),
        "treasuries": with_cash_return(prices, cash_csv, spread_bps, bond_csv),
        "treasuries_trend": with_cash_return(prices, cash_csv, spread_bps, bond_csv, bond_trend_days),
    }
    output.mkdir(parents=True, exist_ok=True)
    run = output / f"QQQ_treasury_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run.mkdir()

    def save(name, value):
        (run / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Written before any backtest so the rule cannot follow the results.
    save("manifest.json", {
        "ticker": "QQQ", "evaluation_window": ["2000-01-01", end],
        "files": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (prices_csv, cash_csv, bond_csv)},
        "arms": {
            "tbills": f"Uninvested money earns DTB3 minus {spread_bps} bps (control).",
            "treasuries": "Uninvested money always holds the Treasury fund (adjusted close, fund fees inside).",
            "treasuries_trend": f"Treasury fund while its prior close is above its {bond_trend_days}-session average, else T-bills.",
        },
        "benchmark": "Matched benchmark: 25% QQQ held, 75% in the same sleeve as the arm. 100% QQQ hold also reported.",
        "hypothesis": "Treasuries rally in equity crashes while the trend rule is out, adding return without adding drawdown; the 2022 bond loss is the main risk.",
        "neighborhood": [asdict(c) for c in neighborhood()],
        "decision_rule": "Versus T-bills over the neighborhood at base cost, adopt an arm only if its share with drawdown within 10% does not fall and its median CAGR rises by at least 0.5 percentage points. If both pass, prefer the higher drawdown share, then the higher median CAGR.",
        "informational": "Position cap 100% with 15% and 20% volatility targets; reported, not used for the decision.",
        "limitation": "Same QQQ history as earlier searches; sleeve trades are cost-free and settle at the close-to-close fund return.",
    })
    rows = []
    for arm, sleeve in sleeves.items():
        for config in neighborhood():
            rows.append({
                "arm": arm, "config": asdict(config),
                "base": run_swing_backtest(sleeve, "2000-01-01", end, config).summary,
                "stress": run_swing_backtest(sleeve, "2000-01-01", end,
                                             replace(config, fee_bps=5, slippage_bps=15)).summary,
            })
    save("neighborhood.json", rows)
    pd.json_normalize(rows, sep="_").to_csv(run / "neighborhood.csv", index=False)
    centre = {r["arm"]: r for r in rows if r["config"]["target_volatility"] == 0.06
              and r["config"]["signal_days"] == 5 and r["config"]["trend_days"] == 200}
    relaxed = {arm: {str(v): run_swing_backtest(sleeve, "2000-01-01", end, SwingConfig(
        strategy="trend", trend_days=200, signal_days=5, target_volatility=v,
        max_position_fraction=1.0)).summary for v in (0.15, 0.2)} for arm, sleeve in sleeves.items()}
    save("decision.json", {**treasury_decision(rows), "centre_point": centre, "informational_relaxed": relaxed})
    return run


def holdout_research(prices_csv: Path, cash_csv: Path, bond_csv: Path, start: str, end: str,
                     output: Path, spread_bps: float = 10, bond_trend_days: int = 200) -> Path:
    """One pre-registered run of the adopted rule on prices no earlier search evaluated."""
    config = SwingConfig(strategy="trend", trend_days=200, signal_days=5, target_volatility=0.06,
                         volatility_days=20, max_position_fraction=0.5)
    prices = pd.read_csv(prices_csv)
    # Old index rows mostly repeat the prior close as the open, so the primary run fills at the next close.
    next_close = prices.assign(Open=prices["Close"])
    runs = {
        "adopted_next_close": with_cash_return(next_close, cash_csv, spread_bps, bond_csv, bond_trend_days),
        "adopted_recorded_open": with_cash_return(prices, cash_csv, spread_bps, bond_csv, bond_trend_days),
        "tbills_next_close": with_cash_return(next_close, cash_csv, spread_bps),
    }
    output.mkdir(parents=True, exist_ok=True)
    run = output / f"holdout_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run.mkdir()

    def save(name, value):
        (run / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Written before any backtest so the verdict cannot follow the results.
    save("manifest.json", {
        "evaluation_window": [start, end],
        "files": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (prices_csv, cash_csv, bond_csv)},
        "config": asdict(config),
        "sleeve": f"Treasury fund while its prior close is above its {bond_trend_days}-session average, else DTB3 minus {spread_bps} bps.",
        "primary_run": "adopted_next_close: fills at the next session's close because recorded opens mostly repeat the prior close.",
        "references": "adopted_recorded_open (optimistic, nearly no overnight gap) and tbills_next_close (previous candidate); not used for the verdict.",
        "pass_rule": "Primary run drawdown within 10% at both base and stress costs. Beating the matched benchmark (25% index, 75% same sleeve) is reported separately at both costs.",
        "limitation": "Price index without dividends for strategy and benchmarks; base costs are optimistic for pre-ETF index exposure.",
    })
    results = {name: {"base": run_swing_backtest(sleeve, start, end, config).summary,
                      "stress": run_swing_backtest(sleeve, start, end,
                                                   replace(config, fee_bps=5, slippage_bps=15)).summary}
               for name, sleeve in runs.items()}
    primary = results["adopted_next_close"]
    save("decision.json", {
        "drawdown_within_limit": all(primary[c]["max_drawdown_pct"] >= -10 for c in primary),
        "beats_matched_benchmark": {c: primary[c]["return_pct"] > primary[c]["matched_buy_hold_return_pct"]
                                    for c in primary},
        "results": results,
    })
    return run


def rolling_windows(end: str, years: int, first: str = "2000-01-01", freq: str = "MS") -> list[tuple[str, str]]:
    """Fresh-account windows starting at every month (or quarter, "QS") start from first that end by end."""
    last = pd.Timestamp(end)
    starts = pd.date_range(first, last - pd.DateOffset(years=years), freq=freq)
    return [(s.strftime("%Y-%m-%d"), (s + pd.DateOffset(years=years) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
            for s in starts]


def risk_dial(caps=(0.5, 0.625, 0.75, 0.875, 1.0),
              targets=(0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2)) -> list[SwingConfig]:
    return [SwingConfig(strategy="trend", trend_days=200, signal_days=5, volatility_days=20,
                        target_volatility=v, max_position_fraction=c)
            for c, v in product(caps, targets)]


def select_risk_budget(points: list[dict], max_drawdown_pct: float = 20) -> dict | None:
    """Highest median 10-year CAGR among points whose grid neighbours also stay within the budget."""
    safe = {(p["cap"], p["tv"]) for p in points if p["worst_drawdown_pct"] >= -max_drawdown_pct}
    caps, tvs = sorted({p["cap"] for p in points}), sorted({p["tv"] for p in points})

    def robust(p):
        i, j = caps.index(p["cap"]), tvs.index(p["tv"])
        cells = [(i, j), (i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)]
        return all((caps[a], tvs[b]) in safe for a, b in cells if 0 <= a < len(caps) and 0 <= b < len(tvs))

    return max((p for p in points if robust(p)),
               key=lambda p: (p["median_10y_cagr_pct"], p["beat_matched_10y_share"]), default=None)


def risk_budget_research(prices_csv: Path, cash_csv: Path, bond_csv: Path, end: str, output: Path,
                         max_drawdown_pct: float = 20, spread_bps: float = 10,
                         bond_trend_days: int = 200) -> Path:
    """Pre-registered choice of position cap and volatility target for a drawdown budget."""
    end_date = pd.to_datetime(end, format="%Y-%m-%d")
    if pd.isna(end_date) or end_date < pd.Timestamp("2010-01-01") or end_date.strftime("%Y-%m-%d") != end:
        raise ValueError("end must use YYYY-MM-DD and be in 2010 or later")
    prices = with_cash_return(pd.read_csv(prices_csv), cash_csv, spread_bps, bond_csv, bond_trend_days)
    output.mkdir(parents=True, exist_ok=True)
    run = output / f"QQQ_risk_budget_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run.mkdir()

    def save(name, value):
        (run / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Written before any backtest so the choice cannot follow the results.
    save("manifest.json", {
        "evaluation_window": ["2000-01-01", end], "drawdown_budget_pct": max_drawdown_pct,
        "files": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in (prices_csv, cash_csv, bond_csv)},
        "frozen": "200-session trend, 5-close signal, 20-session volatility, 25% first entry, Treasury fund above its 200-session average else DTB3 minus 10 bps.",
        "grid": [asdict(c) for c in risk_dial()],
        "safe": "Worst drawdown within budget over the full history at base and stress costs, and in every rolling 5- and 10-year window (month starts, base cost).",
        "selection_rule": "Among points that are safe and whose adjacent grid points (one step in cap or target) are also safe, take the highest median 10-year CAGR; ties go to the higher share of 10-year windows beating the matched benchmark.",
        "limitation": "Same 2000-2026 QQQ history as earlier searches; windows overlap and share the same few crashes. The untouched holdout is already spent.",
    })
    windows = {years: rolling_windows(end, years) for years in (5, 10)}
    points = []
    for config in risk_dial():
        full = run_swing_backtest(prices, "2000-01-01", end, config).summary
        stress = run_swing_backtest(prices, "2000-01-01", end, replace(config, fee_bps=5, slippage_bps=15)).summary
        rolled = {years: [run_swing_backtest(prices, a, b, config).summary for a, b in spans]
                  for years, spans in windows.items()}
        ten = rolled[10]
        points.append({
            "cap": config.max_position_fraction, "tv": config.target_volatility, "config": asdict(config),
            "full": full, "full_stress": stress,
            "worst_drawdown_pct": min(s["max_drawdown_pct"] for s in [full, stress, *rolled[5], *ten]),
            "median_10y_cagr_pct": statistics.median(s["annualized_return_pct"] for s in ten),
            "p10_10y_cagr_pct": statistics.quantiles([s["annualized_return_pct"] for s in ten], n=10)[0],
            "beat_matched_10y_share": sum(s["return_pct"] > s["matched_buy_hold_return_pct"] for s in ten) / len(ten),
            "beat_qqq_10y_share": sum(s["return_pct"] > s["buy_hold_return_pct"] for s in ten) / len(ten),
            "median_5y_cagr_pct": statistics.median(s["annualized_return_pct"] for s in rolled[5]),
            "beat_matched_5y_share": sum(s["return_pct"] > s["matched_buy_hold_return_pct"] for s in rolled[5]) / len(rolled[5]),
            "mean_exposure_pct": full["mean_exposure_pct"],
        })
    save("points.json", points)
    pd.json_normalize(points, sep="_").to_csv(run / "points.csv", index=False)
    selected = select_risk_budget(points, max_drawdown_pct)
    save("selection.json", selected)
    if selected:
        chosen = run_swing_backtest(prices, "2000-01-01", end, SwingConfig(**selected["config"]))
        chosen.daily.to_csv(run / "selected_daily.csv", index=False, date_format="%Y-%m-%d")
        chosen.trades.to_csv(run / "selected_trades.csv", index=False, date_format="%Y-%m-%d")
    return run


def _next_close(frame: pd.DataFrame) -> pd.DataFrame:
    """Old index opens are fake for decades, so fills use the next close (all OHLC set to Close)."""
    close = frame[["Date", "Close"]]
    return close.assign(Open=close["Close"], High=close["Close"], Low=close["Close"])


def _first_month_after(prices: pd.DataFrame, rows: int) -> str:
    return (pd.Timestamp(prices["Date"].iloc[rows]) + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%d")


def _market_stats(prices: pd.DataFrame, first: str, end: str, config: SwingConfig,
                  freq: str = "MS", margin: int = 300):
    """Continuous account at base and stress costs plus fresh 10-year windows from first."""
    dates = pd.to_datetime(prices["Date"], format="%Y-%m-%d")
    full = run_swing_backtest(prices, first, end, config)
    stress = run_swing_backtest(prices, first, end, replace(config, fee_bps=5, slippage_bps=15)).summary

    def window(a, b):
        # Indicators only look back 200 sessions, so a 300-row warmup slice gives the same window result faster.
        return run_swing_backtest(prices.iloc[max(int(dates.searchsorted(pd.Timestamp(a))) - margin, 0):],
                                  a, b, config).summary

    windows = [(a, window(a, b)) for a, b in rolling_windows(end, 10, first, freq)]
    ten = [w for _, w in windows]
    worst_start, worst = min(windows, key=lambda w: w[1]["max_drawdown_pct"])
    return full, {
        "full": full.summary, "full_stress": stress, "windows": len(ten),
        "worst_window": {"start": worst_start, "max_drawdown_pct": worst["max_drawdown_pct"]},
        "worst_drawdown_pct": min(full.summary["max_drawdown_pct"], stress["max_drawdown_pct"],
                                  worst["max_drawdown_pct"]),
        "median_10y_cagr_pct": statistics.median(w["annualized_return_pct"] for w in ten),
        "median_index_10y_cagr_pct": statistics.median(
            ((1 + w["buy_hold_return_pct"] / 100) ** (252 / w["sessions"]) - 1) * 100 for w in ten),
        "beat_matched_10y_share": sum(w["return_pct"] > w["matched_buy_hold_return_pct"] for w in ten) / len(ten),
        "beat_index_10y_share": sum(w["return_pct"] > w["buy_hold_return_pct"] for w in ten) / len(ten),
    }


def cross_market_research(markets: dict[str, Path], config_json: Path, end: str, output: Path,
                          max_drawdown_pct: float = 20, warmup_rows: int = 260) -> Path:
    """One pre-registered test of the frozen candidate on other indexes, with zero-interest cash."""
    config = SwingConfig(**json.loads(config_json.read_text(encoding="utf-8"))["chosen_config"])
    output.mkdir(parents=True, exist_ok=True)
    run = output / f"cross_market_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run.mkdir()

    def save(name, value):
        (run / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Written before any backtest so the verdict cannot follow the results.
    save("manifest.json", {
        "end": end, "drawdown_budget_pct": max_drawdown_pct, "config": asdict(config),
        "files": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in [config_json, *markets.values()]},
        "fills": "Next close: recorded opens of old index data repeat the prior close for decades.",
        "cash": "Zero interest: no local-currency rate series; a US Treasury sleeve would add currency risk.",
        "evaluation": f"Continuous account from the first month start after {warmup_rows} rows, plus every monthly-start 10-year window.",
        "pass_rule": f"A market passes if the worst drawdown stays within {max_drawdown_pct}% for the continuous account at base and stress costs and in every 10-year window. The rule generalizes only if every market passes.",
        "limitation": "Price indexes except the DAX exclude dividends. Results must not be used to retune the candidate.",
    })
    results = {}
    for name, csv in markets.items():
        prices = _next_close(pd.read_csv(csv))
        first = _first_month_after(prices, warmup_rows)
        full, stats = _market_stats(prices, first, end, config)
        full.daily.to_csv(run / f"{name}_daily.csv", index=False, date_format="%Y-%m-%d")
        curve = pd.concat([pd.Series([config.capital]), full.daily["equity"]], ignore_index=True)
        trough = full.daily["date"].iloc[int((curve / curve.cummax()).iloc[1:].idxmin()) - 1]
        results[name] = {
            "evaluation_start": first, **stats,
            "full_trough_date": pd.Timestamp(trough).strftime("%Y-%m-%d"),
            "pre_2000": (run_swing_backtest(prices, first, "1999-12-31", config).summary
                         if first < "1999-01-01" else None),
            "passes": stats["worst_drawdown_pct"] >= -max_drawdown_pct,
        }
    save("results.json", {"generalizes": all(r["passes"] for r in results.values()), "markets": results})
    return run


def development_research(qqq_csv: Path, cash_csv: Path, bond_csv: Path, markets: dict[str, Path], end: str,
                         output: Path, max_drawdown_pct: float = 20, warmup_rows: int = 260) -> Path:
    """Pre-registered risk-dial choice that must fit the budget on QQQ and every development index."""
    qqq = with_cash_return(pd.read_csv(qqq_csv), cash_csv, 10, bond_csv, 200)
    others = {name: _next_close(pd.read_csv(csv)) for name, csv in markets.items()}
    firsts = {name: _first_month_after(p, warmup_rows) for name, p in others.items()}
    grid = risk_dial((0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0),
                     (0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2))
    output.mkdir(parents=True, exist_ok=True)
    run = output / f"development_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run.mkdir()

    def save(name, value):
        (run / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # Written before any backtest so the choice cannot follow the results.
    save("manifest.json", {
        "end": end, "drawdown_budget_pct": max_drawdown_pct, "grid": [asdict(c) for c in grid],
        "files": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in [qqq_csv, cash_csv, bond_csv, *markets.values()]},
        "qqq": "From 2000 with next-open fills; uninvested money in the Treasury fund above its 200-session average, else DTB3 minus 10 bps.",
        "development_indexes": f"{', '.join(markets)}: zero-interest cash, next-close fills, from the first month start after {warmup_rows} rows.",
        "safe": "Worst drawdown within budget in every development market: continuous account at base and stress costs and every quarterly-start 10-year window.",
        "selection_rule": "Among safe points whose adjacent grid points are also safe, take the highest median QQQ 10-year CAGR; ties go to the higher share of QQQ windows beating the matched benchmark.",
        "validation": "The choice is then tested once on indexes not used here; it is never retuned on them.",
    })
    points = []
    for config in grid:
        _, qqq_stats = _market_stats(qqq, "2000-01-01", end, config, freq="QS")
        stats = {name: _market_stats(p, firsts[name], end, config, freq="QS")[1] for name, p in others.items()}
        points.append({
            "cap": config.max_position_fraction, "tv": config.target_volatility, "config": asdict(config),
            "worst_drawdown_pct": min(qqq_stats["worst_drawdown_pct"], *(s["worst_drawdown_pct"] for s in stats.values())),
            "median_10y_cagr_pct": qqq_stats["median_10y_cagr_pct"],
            "beat_matched_10y_share": qqq_stats["beat_matched_10y_share"],
            "qqq": qqq_stats, "markets": stats,
        })
    save("points.json", points)
    selected = select_risk_budget(points, max_drawdown_pct)
    save("selection.json", {"chosen_config": selected["config"], "point": selected} if selected else None)
    return run


def _fetch_live(end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    from tradingagents.dataflows.vendors.yahoo.ohlcv import load_daily_prices

    return load_daily_prices("QQQ", "1999-01-01", end), load_daily_prices("VFITX", "1998-01-01", end)


def upgrade_research(prices_csv: Path, cash_csv: Path, bond_csv: Path, end: str, output: Path,
                     recent_start: str = "2021-11-22", max_drawdown_pct: float = 10,
                     spread_bps: float = 10, dm_months: int = 12,
                     base_switch_bps: float = 12.0, stress_switch_bps: float = 40.0,
                     base_paired_bps: float = 6.0, stress_paired_bps: float = 20.0,
                     oos_prices_csv: Path | None = None, oos_cash_csv: Path | None = None,
                     oos_bond_csv: Path | None = None) -> Path:
    """Evaluate the audited single-asset upgrade: dynamic entry, no micro-trim cap hair-trigger,
    conservative cash timing, paired cash-sleeve trade costs, and 2-way monthly dual-momentum costs."""
    end_date = pd.to_datetime(end, format="%Y-%m-%d")
    if pd.isna(end_date) or end_date < pd.Timestamp("2010-01-01") or end_date.strftime("%Y-%m-%d") != end:
        raise ValueError("end must use YYYY-MM-DD and be in 2010 or later")
    raw = pd.read_csv(prices_csv)
    sleeves = {
        "legacy_free": with_cash_return(raw, cash_csv, spread_bps, bond_csv, bond_trend_days=200),
        "legacy_base": with_cash_return(raw, cash_csv, spread_bps, bond_csv, bond_trend_days=200,
                                        sleeve_switch_bps=base_switch_bps),
        "legacy_stress": with_cash_return(raw, cash_csv, spread_bps, bond_csv, bond_trend_days=200,
                                          sleeve_switch_bps=stress_switch_bps),
        "dm_base": with_cash_return(raw, cash_csv, spread_bps, bond_csv,
                                    bond_dual_momentum_months=dm_months, sleeve_switch_bps=base_switch_bps),
        "dm_stress": with_cash_return(raw, cash_csv, spread_bps, bond_csv,
                                      bond_dual_momentum_months=dm_months, sleeve_switch_bps=stress_switch_bps),
        "tbills": with_cash_return(raw, cash_csv, spread_bps),
    }
    oos_args = (oos_prices_csv, oos_cash_csv, oos_bond_csv)
    if any(oos_args) and not all(oos_args):
        raise ValueError("specify all three of oos_prices_csv, oos_cash_csv and oos_bond_csv, or none")
    oos_sleeves = None
    if all(oos_args):
        oos_raw = _next_close(pd.read_csv(oos_prices_csv))
        oos_sleeves = {
            "legacy_free": with_cash_return(oos_raw, oos_cash_csv, spread_bps, oos_bond_csv, bond_trend_days=200),
            "legacy_base": with_cash_return(oos_raw, oos_cash_csv, spread_bps, oos_bond_csv, bond_trend_days=200,
                                            sleeve_switch_bps=base_switch_bps),
            "dm_base": with_cash_return(oos_raw, oos_cash_csv, spread_bps, oos_bond_csv,
                                        bond_dual_momentum_months=dm_months, sleeve_switch_bps=base_switch_bps),
            "tbills": with_cash_return(oos_raw, oos_cash_csv, spread_bps),
        }

    output.mkdir(parents=True, exist_ok=True)
    run = output / f"QQQ_upgrade_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run.mkdir()

    def save(name, value):
        (run / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    sleeve_spec = {"mode": "dual_momentum", "months": dm_months, "spread_bps": spread_bps,
                   "switch_bps": base_switch_bps}
    audited_kwargs = {"dynamic_entry": True, "strict_cap_rebalance": False,
                      "cash_sleeve_trade_bps": base_paired_bps, "conservative_cash_timing": True}
    candidates = [
        ("legacy_37.5_6_free", SwingConfig(strategy="trend", trend_days=200, signal_days=5,
                                           target_volatility=0.06, volatility_days=20,
                                           max_position_fraction=0.375, dynamic_entry=False),
         "legacy_free", "legacy_free"),
        ("legacy_37.5_6_audited", SwingConfig(strategy="trend", trend_days=200, signal_days=5,
                                              target_volatility=0.06, volatility_days=20,
                                              max_position_fraction=0.375, dynamic_entry=False,
                                              cash_sleeve_trade_bps=base_paired_bps,
                                              conservative_cash_timing=True),
         "legacy_base", "legacy_stress"),
        ("upgrade_37.5_6_dm12", SwingConfig(strategy="trend", trend_days=200, signal_days=5,
                                            target_volatility=0.06, volatility_days=20,
                                            max_position_fraction=0.375, **audited_kwargs),
         "dm_base", "dm_stress"),
        ("upgrade_50_8_dm12", SwingConfig(strategy="trend", trend_days=200, signal_days=5,
                                          target_volatility=0.08, volatility_days=20,
                                          max_position_fraction=0.5, **audited_kwargs),
         "dm_base", "dm_stress"),
        ("upgrade_50_10_dm12", SwingConfig(strategy="trend", trend_days=200, signal_days=5,
                                           target_volatility=0.10, volatility_days=20,
                                           max_position_fraction=0.5, **audited_kwargs),
         "dm_base", "dm_stress"),
        ("upgrade_50_10_tbills", SwingConfig(strategy="trend", trend_days=200, signal_days=5,
                                             target_volatility=0.10, volatility_days=20,
                                             max_position_fraction=0.5, **audited_kwargs),
         "tbills", "tbills"),
        ("boundary_62.5_10_dm12", SwingConfig(strategy="trend", trend_days=200, signal_days=5,
                                              target_volatility=0.10, volatility_days=20,
                                              max_position_fraction=0.625, **audited_kwargs),
         "dm_base", "dm_stress"),
    ]

    files = [prices_csv, cash_csv, bond_csv]
    if oos_prices_csv and oos_cash_csv and oos_bond_csv:
        files.extend([oos_prices_csv, oos_cash_csv, oos_bond_csv])
    save("manifest.json", {
        "ticker": "QQQ", "evaluation_window": ["2000-01-01", end],
        "recent_window": [recent_start, end], "max_drawdown_pct": max_drawdown_pct,
        "files": {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "changes": [
            "dynamic_entry=True: initial entries size directly to target_weight instead of fixed 25%.",
            "strict_cap_rebalance=False: remove 1e-12 cap hair-trigger micro-trims; 5% band governs all weight drift.",
            f"Paired cash-sleeve trade cost: {base_paired_bps}bps base / {stress_paired_bps}bps stress on every QQQ trade notional.",
            "conservative_cash_timing=True: newly freed cash from open QQQ sells earns T-bills only on trade day (no overnight bond free-ride).",
            f"Monthly {dm_months}m Dual Momentum sleeve: completed month-end {dm_months}m return > T-bills and > 0, deducting 2-way {base_switch_bps}bps base / {stress_switch_bps}bps stress per sleeve switch.",
            "Report true sharpe_excess_cash_rate (net of daily T-bill return) alongside sharpe_zero_cash_rate.",
        ],
        "limitation": "QQQ 2000-2026 history was previously examined; results verify structural fixes and audited real-world friction rather than an untouched holdout. Historical QQQ DD <= 10% does not guarantee future DD <= 10%.",
    })

    windows_5y = rolling_windows(end, 5, "2000-01-01", "QS")
    windows_10y = rolling_windows(end, 10, "2000-01-01", "QS")
    dates_s = pd.to_datetime(raw["Date"], format="%Y-%m-%d")

    def eval_window(df, a, b, cfg):
        start_idx = max(int(dates_s.searchsorted(pd.Timestamp(a))) - 300, 0)
        res = run_swing_backtest(df.iloc[start_idx:], a, b, cfg)
        eq = res.daily["equity"]
        peak = eq.cummax().clip(lower=cfg.capital)
        dd = (eq / peak - 1.0) * 100.0
        trough_pos = int(dd.idxmin())
        trough_date = pd.Timestamp(res.daily.loc[trough_pos, "date"]).strftime("%Y-%m-%d")
        pre = res.daily.loc[:trough_pos]
        peak_val = float(peak.loc[trough_pos])
        peak_hits = pre.loc[pre["equity"] >= peak_val - 1e-9, "date"]
        peak_date = pd.Timestamp(peak_hits.iloc[0]).strftime("%Y-%m-%d") if not peak_hits.empty else a
        return {**res.summary, "_window_start": a, "_window_end": b,
                "_peak_date": peak_date, "_trough_date": trough_date}

    def _worst_dd_detail(candidates_list):
        w = min(candidates_list, key=lambda x: x["max_drawdown_pct"])
        return {
            "window_start": w["_window_start"],
            "window_end": w["_window_end"],
            "peak_date": w["_peak_date"],
            "trough_date": w["_trough_date"],
            "max_drawdown_pct": w["max_drawdown_pct"],
        }

    records = []
    for name, cfg, b_key, s_key in candidates:
        full_w = eval_window(sleeves[b_key], "2000-01-01", end, cfg)
        full = {k: v for k, v in full_w.items() if not k.startswith("_")}
        stress_cfg = replace(cfg, fee_bps=5, slippage_bps=15,
                             cash_sleeve_trade_bps=stress_paired_bps if cfg.cash_sleeve_trade_bps > 0 else 0.0)
        stress_w = eval_window(sleeves[s_key], "2000-01-01", end, stress_cfg)
        stress = {k: v for k, v in stress_w.items() if not k.startswith("_")}
        recent = run_swing_backtest(sleeves[b_key], recent_start, end, cfg).summary
        r5 = [eval_window(sleeves[b_key], a, b, cfg) for a, b in windows_5y]
        r10 = [eval_window(sleeves[b_key], a, b, cfg) for a, b in windows_10y]
        r5_stress = [eval_window(sleeves[s_key], a, b, stress_cfg) for a, b in windows_5y]
        r10_stress = [eval_window(sleeves[s_key], a, b, stress_cfg) for a, b in windows_10y]
        oos = (run_swing_backtest(oos_sleeves[b_key], "1993-01-04", "1999-12-31", cfg).summary
               if oos_sleeves else None)
        worst_base_detail = _worst_dd_detail([full_w, *r5, *r10])
        worst_stress_detail = _worst_dd_detail([stress_w, *r5_stress, *r10_stress])
        worst_base_dd = worst_base_detail["max_drawdown_pct"]
        worst_stress_dd = worst_stress_detail["max_drawdown_pct"]
        worst_dd = min(worst_base_dd, worst_stress_dd)
        records.append({
            "name": name, "config": asdict(cfg), "sleeve": b_key,
            "full": full, "stress": stress, "recent": recent, "oos_1993_1999": oos,
            "worst_base_qqq_drawdown_pct": worst_base_dd,
            "worst_base_window": worst_base_detail,
            "worst_stress_qqq_drawdown_pct": worst_stress_dd,
            "worst_stress_window": worst_stress_detail,
            "worst_qqq_drawdown_pct": worst_dd,
            "within_budget_base": worst_base_dd >= -max_drawdown_pct,
            "within_budget": worst_dd >= -max_drawdown_pct,
            "median_5y_cagr_pct": statistics.median(w["annualized_return_pct"] for w in r5),
            "median_10y_cagr_pct": statistics.median(w["annualized_return_pct"] for w in r10),
            "beat_qqq_5y_share": sum(w["return_pct"] > w["buy_hold_return_pct"] for w in r5) / len(r5),
            "beat_qqq_10y_share": sum(w["return_pct"] > w["buy_hold_return_pct"] for w in r10) / len(r10),
        })

    plateau = []
    for td, sd, tv in product((175, 200), (3, 5, 7), (0.08, 0.10)):
        cfg = SwingConfig(strategy="trend", trend_days=td, signal_days=sd, target_volatility=tv,
                          volatility_days=20, max_position_fraction=0.5, **audited_kwargs)
        b_sum = run_swing_backtest(sleeves["dm_base"], "2000-01-01", end, cfg).summary
        s_sum = run_swing_backtest(sleeves["dm_stress"], "2000-01-01", end,
                                   replace(cfg, fee_bps=5, slippage_bps=15,
                                           cash_sleeve_trade_bps=stress_paired_bps)).summary
        plateau.append({
            "trend_days": td, "signal_days": sd, "target_volatility": tv,
            "base_cagr_pct": b_sum["annualized_return_pct"], "base_dd_pct": b_sum["max_drawdown_pct"],
            "base_sharpe_excess": b_sum["sharpe_excess_cash_rate"],
            "stress_cagr_pct": s_sum["annualized_return_pct"], "stress_dd_pct": s_sum["max_drawdown_pct"],
            "within_budget_base": b_sum["max_drawdown_pct"] >= -max_drawdown_pct,
            "within_budget": min(b_sum["max_drawdown_pct"], s_sum["max_drawdown_pct"]) >= -max_drawdown_pct,
        })

    save("evaluation.json", {
        "records": records, "plateau_cap50": plateau,
        "records_rolling_scope": "full_continuous_plus_5y_10y_fresh_account_rolling_base_and_stress",
        "plateau_scope": "full_continuous_account_2000_to_end_base_and_stress",
        "plateau_within_budget_base_share": sum(p["within_budget_base"] for p in plateau) / len(plateau),
        "plateau_within_budget_share": sum(p["within_budget"] for p in plateau) / len(plateau),
    })
    pd.json_normalize(records, sep="_").to_csv(run / "comparison.csv", index=False)

    for label, rec_name in (("cap37.5_tv6", "upgrade_37.5_6_dm12"),
                            ("cap50_tv8", "upgrade_50_8_dm12"),
                            ("cap50_tv10", "upgrade_50_10_dm12")):
        rec = next(r for r in records if r["name"] == rec_name)
        save(f"choice_{label}.json", {
            "chosen_config": rec["config"],
            "sleeve": sleeve_spec,
            "stop_drawdown_pct": max_drawdown_pct,
            "source_run": run.name,
            "summary_2000_end": rec["full"],
            "summary_stress": rec["stress"],
            "summary_recent": rec["recent"],
            "worst_base_qqq_drawdown_pct": rec["worst_base_qqq_drawdown_pct"],
            "worst_base_window": rec["worst_base_window"],
            "worst_stress_qqq_drawdown_pct": rec["worst_stress_qqq_drawdown_pct"],
            "worst_stress_window": rec["worst_stress_window"],
            "worst_qqq_drawdown_pct": rec["worst_qqq_drawdown_pct"],
        })
    return run


def _apply_approved_sleeves(prices: pd.DataFrame, bond_csv: Path, start: str, last: str,
                            approved_sleeves: dict[str, str], switch_bps: float,
                            ideal_sleeve_by_date: dict[str, str] | None = None) -> tuple[pd.DataFrame, int]:
    """Build executed CashReturn on [start, last] strictly from pre-open approved journal sleeves."""
    out = prices.copy()
    dates = pd.to_datetime(out["Date"], format="%Y-%m-%d")
    bond_ret = _asof(dates, bond_csv, "Close").pct_change()
    tbill_ret = out["RiskFreeReturn"]
    cost = switch_bps / 10_000
    active_sleeve = approved_sleeves.get(start, "tbills")
    missed_switches = 0
    last_missed_target: str | None = None
    for idx in out.index[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(last))]:
        d_str = dates.loc[idx].strftime("%Y-%m-%d")
        if d_str in approved_sleeves:
            desired = approved_sleeves[d_str]
            switched = desired != active_sleeve
            active_sleeve = desired
            last_missed_target = None
        else:
            switched = False
            ideal_slv = ideal_sleeve_by_date.get(d_str) if ideal_sleeve_by_date is not None else None
            if ideal_slv is not None and ideal_slv != active_sleeve:
                # Count each distinct missed switch transition once (never double-counting multi-day gaps or missing equal-return days).
                if ideal_slv != last_missed_target:
                    missed_switches += 1
                    last_missed_target = ideal_slv
            else:
                last_missed_target = None
        r_day = float(bond_ret.loc[idx]) if active_sleeve == "treasury" else float(tbill_ret.loc[idx])
        if switched and cost > 0:
            r_day = (1.0 + r_day) * (1.0 - cost) - 1.0
        out.at[idx, "CashReturn"] = r_day
    return out, missed_switches


def paper_update(config_json: Path, start: str, journal_dir: Path, now: datetime | None = None,
                 fetch=_fetch_live, fetch_dtb3=save_dtb3, max_drawdown_pct: float = 20) -> dict | None:
    """Append one forward paper-trading row for the newest complete NYSE session; earlier rows are never edited.

    Uses the real NYSE calendar (holidays & early closes), never retroactively executes trades or
    sleeve switches for missed/late sessions, verifies month-end NAV presence for DM12, and stamps
    ``logged_at_utc`` after fetching and snapshotting inputs.
    """
    payload = json.loads(config_json.read_text(encoding="utf-8"))
    config = SwingConfig(**payload["chosen_config"])
    sleeve_cfg = payload.get("sleeve") if isinstance(payload.get("sleeve"), dict) else None
    stop_dd = float(payload.get("stop_drawdown_pct", max_drawdown_pct))
    new_york = ZoneInfo("America/New_York")
    fixed_clock = now is not None
    run_now = (now or datetime.now(UTC)).astimezone(new_york)
    expected_last = _latest_nyse_session_before(run_now.date())
    qqq, fund = fetch(expected_last)
    last = pd.Timestamp(qqq["Date"].iloc[-1]).strftime("%Y-%m-%d")
    if last < expected_last:
        raise ValueError(f"stale QQQ data: latest {last}, expected completed NYSE session {expected_last}")
    qqq_dates = pd.to_datetime(qqq["Date"]).dt.normalize()
    if qqq_dates.isna().any() or not qqq_dates.is_monotonic_increasing or qqq_dates.duplicated().any():
        raise ValueError("QQQ dates must be ordered, unique, and non-null")
    # Validate complete NYSE session continuity across BOTH full indicator warmup and evaluation window.
    cal = _nyse_calendar()
    warmup_bars = config.trend_days + max(config.signal_days, config.volatility_days, config.entry_slope_days or 0) + 5
    anchor_date = min(pd.Timestamp(start), pd.Timestamp(last))
    all_before_anchor = cal.sessions_in_range(cal.first_session, anchor_date)
    warmup_start = all_before_anchor[-min(len(all_before_anchor), warmup_bars)]
    if qqq_dates.iloc[0] > warmup_start:
        raise ValueError(
            f"insufficient QQQ warmup history: starts {qqq_dates.iloc[0].strftime('%Y-%m-%d')}, "
            f"requires coverage from {warmup_start.strftime('%Y-%m-%d')} ({warmup_bars} sessions)"
        )
    expected_sessions = cal.sessions_in_range(warmup_start, last)
    qqq_date_set = set(qqq_dates)
    missing_qqq = [s.strftime("%Y-%m-%d") for s in expected_sessions if s not in qqq_date_set]
    if missing_qqq:
        raise ValueError(
            f"missing QQQ NYSE session(s) in [{warmup_start.strftime('%Y-%m-%d')}, {last}]: {', '.join(missing_qqq[:5])}"
        )
    qqq_eval = qqq.loc[qqq_dates >= warmup_start, ["Open", "High", "Low", "Close"]].apply(
        pd.to_numeric, errors="coerce"
    )
    if qqq_eval.isna().any().any() or not np.isfinite(qqq_eval.to_numpy()).all() or (qqq_eval <= 0).any().any():
        raise ValueError(f"invalid or non-positive QQQ OHLC in [{warmup_start.strftime('%Y-%m-%d')}, {last}]")

    next_session = _next_nyse_session(last)
    opens_ny = _nyse_session_open_ny(next_session)
    journal_dir.mkdir(parents=True, exist_ok=True)
    journal = journal_dir / "journal.csv"
    if next_session < start:
        return None

    # Serialize dedup, snapshot staging/publishing, and CSV append with an exclusive process lock.
    lock_path = journal_dir / ".paper.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            superseding_warned_row = False
            if journal.exists():
                prev_raw = pd.read_csv(journal, dtype=str)
                if not prev_raw.empty:
                    prev_last = str(prev_raw["data_through"].iloc[-1])
                    if prev_last > last:
                        return None
                    if prev_last == last:
                        prev_warn = ""
                        if "sleeve_data_warning" in prev_raw.columns:
                            raw_w = prev_raw["sleeve_data_warning"].iloc[-1]
                            prev_warn = "" if pd.isna(raw_w) else str(raw_w).strip()
                        check_now_ny = run_now if fixed_clock else datetime.now(UTC).astimezone(new_york)
                        # Only allow a pre-open superseding append when the earlier row for this session
                        # had a sleeve data warning (e.g. delayed month-end VFITX NAV) and market has not opened.
                        if prev_warn and check_now_ny < opens_ny:
                            superseding_warned_row = True
                        else:
                            return None

            with tempfile.TemporaryDirectory(dir=journal_dir, prefix=".stage_") as stage_tmp:
                stage_dir = Path(stage_tmp)
                qqq.to_csv(stage_dir / "qqq.csv", index=False, date_format="%Y-%m-%d")
                fund.to_csv(stage_dir / "vfitx.csv", index=False, date_format="%Y-%m-%d")
                fetch_dtb3(stage_dir / "dtb3.csv", expected_last)
                snapshot_sha256 = hashlib.sha256(b"".join(
                    (stage_dir / name).read_bytes() for name in ("qqq.csv", "vfitx.csv", "dtb3.csv")
                )).hexdigest()

                approved_orders: dict[str, tuple[str, float | None]] = {}
                approved_sleeves: dict[str, str] = {}
                last_active_sleeve = "tbills"
                prev_missed_actionable = 0
                prev_missed_sleeve_switches = 0
                if journal.exists():
                    prev_df = pd.read_csv(journal)
                    if not prev_df.empty and "missed_actionable_signals" in prev_df.columns:
                        last_ma = prev_df["missed_actionable_signals"].iloc[-1]
                        if pd.notna(last_ma):
                            prev_missed_actionable = int(last_ma)
                    if not prev_df.empty and "alert" in prev_df.columns:
                        for a_val in prev_df["alert"].dropna().astype(str):
                            for part in a_val.split(";"):
                                if part.startswith("missed_sleeve_switches:"):
                                    with contextlib.suppress(ValueError):
                                        prev_missed_sleeve_switches = max(
                                            prev_missed_sleeve_switches, int(part.split(":", 1)[1])
                                        )
                    for _, prow in prev_df.iterrows():
                        ns = str(prow["next_session"])
                        pre_flag = str(prow.get("logged_before_open", "")).strip().lower() == "true"
                        ts_ok = False
                        raw_ts = str(prow.get("logged_at_utc", "")).strip()
                        if pre_flag and raw_ts:
                            with contextlib.suppress(ValueError):
                                parsed_ts = datetime.fromisoformat(raw_ts)
                                if parsed_ts.tzinfo is None:
                                    parsed_ts = parsed_ts.replace(tzinfo=UTC)
                                ts_ok = parsed_ts.astimezone(new_york) < _nyse_session_open_ny(ns)
                        if pre_flag and ts_ok:
                            sig = str(prow["next_open_signal"])
                            tw_val = prow.get("next_open_target_weight")
                            tw = None if pd.isna(tw_val) or str(tw_val).strip() == "" else float(tw_val)
                            approved_orders[ns] = (sig, tw)
                            slv = prow.get("sleeve_next_session")
                            if pd.notna(slv) and str(slv).strip() in {"treasury", "tbills"}:
                                approved_sleeves[ns] = str(slv).strip()
                                last_active_sleeve = str(slv).strip()
                        elif not pre_flag and ns in approved_orders:
                            # Corrective post-open audit row revokes a prior row that crossed open during write.
                            approved_orders.pop(ns, None)
                            approved_sleeves.pop(ns, None)

                sleeve_data_warning = ""
                switch_bps = 0.0
                valid_fund = fund.copy()
                valid_fund["Date"] = pd.to_datetime(valid_fund["Date"]).dt.normalize()
                valid_fund["Close"] = pd.to_numeric(valid_fund["Close"], errors="coerce")
                valid_fund = valid_fund.loc[
                    valid_fund["Date"].notna() & np.isfinite(valid_fund["Close"]) & (valid_fund["Close"] > 0)
                ].sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
                if valid_fund.empty:
                    raise ValueError("bond fund data contains no valid positive Close rows")
                fund_last = valid_fund["Date"].iloc[-1].strftime("%Y-%m-%d")
                ideal_sleeve_by_date: dict[str, str] = {}
                if sleeve_cfg and sleeve_cfg.get("mode") == "dual_momentum":
                    dm_months = int(sleeve_cfg.get("months", 12))
                    spread_bps = float(sleeve_cfg.get("spread_bps", 10.0))
                    switch_bps = float(sleeve_cfg.get("switch_bps", 12.0))
                    prices = with_cash_return(pd.read_csv(stage_dir / "qqq.csv"), stage_dir / "dtb3.csv", spread_bps,
                                              stage_dir / "vfitx.csv", bond_dual_momentum_months=dm_months,
                                              sleeve_switch_bps=switch_bps)
                    flags, missing_months = _monthly_dual_momentum_flags(
                        stage_dir / "vfitx.csv", stage_dir / "dtb3.csv", spread_bps, dm_months, return_missing=True)
                    p_dates = pd.to_datetime(prices["Date"], format="%Y-%m-%d")
                    prior_m_series = p_dates.dt.to_period("M") - 1
                    ideal_flags = flags.reindex(prior_m_series, fill_value=False).to_numpy(dtype=bool)
                    ideal_sleeve_by_date = {
                        d.strftime("%Y-%m-%d"): ("treasury" if bool(f) else "tbills")
                        for d, f in zip(p_dates, ideal_flags, strict=False)
                    }
                    prior_month = pd.Timestamp(next_session).to_period("M") - 1
                    expected_me = _nyse_month_end_sessions()[prior_month]
                    base_month = prior_month - dm_months
                    fund_dates = set(valid_fund["Date"])
                    missing_keys = {m.split("(", 1)[0] for m in missing_months}
                    if expected_me not in fund_dates or str(prior_month) in missing_keys or str(base_month) in missing_keys:
                        sleeve_next = last_active_sleeve
                        sleeve_data_warning = f"missing_month_end:{prior_month}({expected_me.strftime('%Y-%m-%d')})"
                    else:
                        sleeve_next = "treasury" if bool(flags.get(prior_month, False)) else "tbills"
                        if fund_last < expected_last:
                            sleeve_data_warning = f"stale_bond_data:{fund_last}<{expected_last}"
                else:
                    prices = with_cash_return(pd.read_csv(stage_dir / "qqq.csv"), stage_dir / "dtb3.csv", 10,
                                              stage_dir / "vfitx.csv", 200)
                    f_up = valid_fund.assign(
                        Date=pd.to_datetime(valid_fund["Date"]).astype("datetime64[ns]"),
                        up=valid_fund["Close"] > valid_fund["Close"].rolling(200).mean(),
                    )
                    p_dates = pd.to_datetime(prices["Date"], format="%Y-%m-%d").astype("datetime64[ns]")
                    aligned_up = pd.merge_asof(pd.DataFrame({"Date": p_dates}), f_up[["Date", "up"]], on="Date")["up"]
                    aligned_up = aligned_up.shift(fill_value=False).astype(bool)
                    ideal_sleeve_by_date = {
                        d.strftime("%Y-%m-%d"): ("treasury" if bool(u) else "tbills")
                        for d, u in zip(p_dates, aligned_up, strict=False)
                    }
                    if fund_last < expected_last:
                        sleeve_next = last_active_sleeve
                        sleeve_data_warning = f"stale_bond_data:{fund_last}<{expected_last}"
                    else:
                        fund_close = valid_fund["Close"]
                        sleeve_next = "treasury" if fund_close.iloc[-1] > fund_close.rolling(200).mean().iloc[-1] else "tbills"

                if superseding_warned_row and sleeve_data_warning:
                    # Data warning still not resolved; exit cleanly WITHOUT creating an orphan _r2 snapshot!
                    return None

                missed_sessions = 0
                missed_actionable = 0
                missed_sleeve_switches = 0
                if last < start:
                    latest = add_signals(prices.copy(), config).iloc[-1]
                    enter = bool(latest["enter"])
                    opening_weight = float(latest["target_weight"]) if config.dynamic_entry else config.position_fraction
                    if enter and (not math.isfinite(opening_weight) or opening_weight <= 0):
                        enter = False
                    state = {"sessions": 0, "equity": config.capital, "return_pct": 0.0, "drawdown_pct": 0.0,
                             "max_drawdown_pct": 0.0, "weight": 0.0, "next_open_signal": "BUY" if enter else "HOLD",
                             "next_open_target_weight": opening_weight if enter else None}
                else:
                    exec_prices, missed_sleeve_switches = _apply_approved_sleeves(
                        prices, stage_dir / "vfitx.csv", start, last, approved_sleeves, switch_bps,
                        ideal_sleeve_by_date=ideal_sleeve_by_date)
                    result = run_swing_backtest(exec_prices, start, last, config, approved_orders=approved_orders)
                    missed_sessions = result.summary["missed_sessions"]
                    missed_actionable = result.summary["missed_actionable_signals"]
                    day = result.daily.iloc[-1]
                    peak = max(config.capital, result.daily["equity"].max())
                    state = {"sessions": len(result.daily), "equity": float(day["equity"]),
                             "return_pct": result.summary["return_pct"], "drawdown_pct": (day["equity"] / peak - 1) * 100,
                             "max_drawdown_pct": result.summary["max_drawdown_pct"],
                             "weight": float(day["position_value"] / day["equity"]), "next_open_signal": day["next_open_signal"],
                             "next_open_target_weight": None if pd.isna(day["next_open_target_weight"])
                             else float(day["next_open_target_weight"])}

                alert_state_path = journal_dir / ".paper_alert_state.json"
                if alert_state_path.exists():
                    with contextlib.suppress(ValueError, OSError):
                        st = json.loads(alert_state_path.read_text(encoding="utf-8"))
                        prev_missed_actionable = max(prev_missed_actionable, int(st.get("missed_actionable_signals", 0)))
                        prev_missed_sleeve_switches = max(prev_missed_sleeve_switches, int(st.get("missed_sleeve_switches", 0)))

                existing_cols = list(pd.read_csv(journal, nrows=0).columns) if journal.exists() else None
                # Publish snapshot directory only AFTER all validations succeed (under exclusive lock).
                snap_root = journal_dir / "snapshots"
                snap_root.mkdir(parents=True, exist_ok=True)
                snapshot = snap_root / last
                if snapshot.exists():
                    rev = 2
                    while (snap_root / f"{last}_r{rev}").exists():
                        rev += 1
                    snapshot = snap_root / f"{last}_r{rev}"
                # Check commit clock right before publishing snapshot and appending journal row.
                write_time_utc = run_now.astimezone(UTC) if fixed_clock else datetime.now(UTC)
                logged_before_open = write_time_utc.astimezone(new_york) < opens_ny
                if superseding_warned_row and not logged_before_open:
                    return None
                snapshot.mkdir(parents=True, exist_ok=False)
                try:
                    for name in ("qqq.csv", "vfitx.csv", "dtb3.csv"):
                        shutil.copy2(stage_dir / name, snapshot / name)

                    alert_reasons = []
                    if not logged_before_open:
                        alert_reasons.append("late_after_open")
                    if missed_actionable > prev_missed_actionable:
                        alert_reasons.append(f"missed_actionable_signals:{missed_actionable}")
                    if missed_sleeve_switches > prev_missed_sleeve_switches:
                        alert_reasons.append(f"missed_sleeve_switches:{missed_sleeve_switches}")
                    if sleeve_data_warning:
                        alert_reasons.append(sleeve_data_warning)

                    row = {"logged_at_utc": write_time_utc.isoformat(timespec="seconds"), "data_through": last,
                           "next_session": next_session, "logged_before_open": logged_before_open, **state,
                           "sleeve_next_session": sleeve_next,
                           "qqq_close": float(qqq["Close"].iloc[-1]),
                           "snapshot_sha256": snapshot_sha256,
                           "stop": state["max_drawdown_pct"] <= -stop_dd,
                           "missed_sessions": missed_sessions,
                           "missed_actionable_signals": missed_actionable,
                           "sleeve_data_warning": sleeve_data_warning,
                           "alert": ";".join(alert_reasons)}
                    cols = existing_cols if existing_cols is not None else list(row.keys())
                    write_header = existing_cols is None
                    with journal.open("a" if not write_header else "w", newline="", encoding="utf-8") as jfh:
                        writer = csv_mod.DictWriter(jfh, fieldnames=cols)
                        if write_header:
                            writer.writeheader()
                        writer.writerow({c: ("" if row.get(c) is None else row.get(c, "")) for c in cols})
                        jfh.flush()
                    # Re-check wall clock immediately after commit flush: if write straddled NYSE open,
                    # append a corrective late audit row so neither paper replay nor live planner accepts it.
                    if not fixed_clock and logged_before_open:
                        post_commit_utc = datetime.now(UTC)
                        if post_commit_utc.astimezone(new_york) >= opens_ny:
                            late_alerts = ["late_after_open", *alert_reasons]
                            late_row = {
                                **row,
                                "logged_at_utc": post_commit_utc.isoformat(timespec="seconds"),
                                "logged_before_open": False,
                                "alert": ";".join(dict.fromkeys(late_alerts)),
                            }
                            with journal.open("a", newline="", encoding="utf-8") as jfh2:
                                csv_mod.DictWriter(jfh2, fieldnames=cols).writerow(
                                    {c: ("" if late_row.get(c) is None else late_row.get(c, "")) for c in cols}
                                )
                                jfh2.flush()
                            row = late_row
                except Exception:
                    # Roll back unreferenced snapshot directory if CSV commit failed.
                    shutil.rmtree(snapshot, ignore_errors=True)
                    raise
                alert_state_path.write_text(
                    json.dumps({
                        "missed_actionable_signals": max(prev_missed_actionable, missed_actionable),
                        "missed_sleeve_switches": max(prev_missed_sleeve_switches, missed_sleeve_switches),
                    }, indent=2) + "\n",
                    encoding="utf-8",
                )
                return row
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def select_candidate(records: list[dict], max_drawdown_pct: float) -> dict | None:
    eligible = [r for r in records if (
        r["development"]["return_pct"] > 0
        and r["development"]["max_drawdown_pct"] >= -max_drawdown_pct
        and r["validation"]["max_drawdown_pct"] >= -max_drawdown_pct
    )]
    return max(eligible, key=lambda r: (r["validation"]["return_pct"],
                                      r["validation"]["max_drawdown_pct"]), default=None)


def research(prices_csv: Path, end: str, output: Path, max_drawdown_pct: float = 10,
             no_time_limit: bool = False, dynamic_sizing: bool = False) -> Path:
    if not math.isfinite(max_drawdown_pct) or not 0 < max_drawdown_pct < 100:
        raise ValueError("max_drawdown_pct must be between 0 and 100")
    end_date = pd.to_datetime(end, format="%Y-%m-%d")
    if end_date < pd.Timestamp("2020-01-01") or end_date.strftime("%Y-%m-%d") != end:
        raise ValueError("end must use YYYY-MM-DD and be in 2020 or later")
    prices = pd.read_csv(prices_csv)
    prices["Date"] = pd.to_datetime(prices["Date"], format="%Y-%m-%d")
    development_prices = prices.loc[prices["Date"] < pd.Timestamp("2020-01-01")].copy()
    configs = dynamic_candidates() if dynamic_sizing else candidates()
    if no_time_limit and not dynamic_sizing:
        configs = list(dict.fromkeys(replace(c, max_holding_days=None) for c in configs))
    output.mkdir(parents=True, exist_ok=True)
    run = output / f"QQQ_research_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    run.mkdir()

    def save(name, value):
        (run / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    save("manifest.json", {
        "ticker": "QQQ", "prices_csv": str(prices_csv.resolve()),
        "prices_sha256": hashlib.sha256(prices_csv.read_bytes()).hexdigest(),
        "development": ["2000-01-01", "2014-12-31"],
        "validation": ["2015-01-01", "2019-12-31"],
        "retrospective_check": ["2020-01-01", end],
        "max_drawdown_pct": max_drawdown_pct,
        "no_time_limit": no_time_limit or dynamic_sizing,
        "dynamic_sizing": dynamic_sizing,
        "sizing_rule": "25% initial entries; max 50% dynamic target. Above trend MA only; min(cap, annual volatility target / realized volatility), halved when 50-day MA <= trend MA. Next-open rebalancing at a 5 percentage point deviation or cap breach. Prices can drift beyond the cap between fills." if dynamic_sizing else None,
        "candidate_count": len(configs),
        "selection_rule": "Positive development return; development and validation drawdown within limit; maximize validation return, then minimize drawdown. Freeze before 2020+ evaluation.",
        "limitation": "2020+ baseline results were already viewed. Later-period results are retrospective checks, not untouched or prospective evidence. No reselection on them.",
        "posthoc_diagnostics": "After freezing selection, rank the same fixed candidates on 2020+. This exploratory ranking is reported separately and cannot change the selected candidate or default.",
        "candidates": [asdict(c) for c in configs],
    })
    records = []
    for index, config in enumerate(configs):
        development = run_swing_backtest(development_prices, "2000-01-01", "2014-12-31", config)
        validation = run_swing_backtest(development_prices, "2015-01-01", "2019-12-31", config)
        records.append({"id": index, "config": asdict(config),
                        "development": development.summary, "validation": validation.summary})
    save("candidates.json", records)
    selected = select_candidate(records, max_drawdown_pct)
    save("selection.json", selected)
    baseline_config = (SwingConfig(strategy="trend", trend_days=200) if dynamic_sizing
                       else SwingConfig(max_holding_days=20))
    baseline = run_swing_backtest(prices, "2020-01-01", end, baseline_config)
    evaluations = [("baseline", baseline)]
    unlimited = None
    if no_time_limit and not dynamic_sizing:
        unlimited = run_swing_backtest(prices, "2020-01-01", end, SwingConfig())
        evaluations.append(("same_rules_no_time_limit", unlimited))
    config = SwingConfig(**selected["config"]) if selected else None
    improved = stressed = full_history = None
    if config:
        improved = run_swing_backtest(prices, "2020-01-01", end, config)
        stressed = run_swing_backtest(prices, "2020-01-01", end,
                                     replace(config, fee_bps=5, slippage_bps=15))
        full_history = run_swing_backtest(prices, "2000-01-01", end, config)
        evaluations.extend((("selected", improved), ("cost_stress", stressed),
                            ("selected_full_history", full_history)))
    for name, evaluation in evaluations:
        evaluation.daily.to_csv(run / f"{name}_daily.csv", index=False, date_format="%Y-%m-%d")
        evaluation.trades.to_csv(run / f"{name}_trades.csv", index=False, date_format="%Y-%m-%d")
    result = improved.summary if improved else None
    diagnostics = []
    for index, candidate in enumerate(configs):
        checked = run_swing_backtest(prices, "2020-01-01", end, candidate)
        diagnostics.append({"id": index, "config": asdict(candidate), "summary": checked.summary})
    save("posthoc_diagnostics.json", {
        "warning": "Retrospective ranking after selection; not validation of a winning strategy.",
        "results": diagnostics,
    })
    within_limit = [r for r in diagnostics if r["summary"]["max_drawdown_pct"] >= -max_drawdown_pct]
    posthoc_best = max(within_limit, key=lambda r: r["summary"]["return_pct"], default=None)
    if posthoc_best:
        best_config = SwingConfig(**posthoc_best["config"])
        best_result = run_swing_backtest(prices, "2020-01-01", end, best_config)
        best_result.daily.to_csv(run / "posthoc_best_daily.csv", index=False, date_format="%Y-%m-%d")
        best_result.trades.to_csv(run / "posthoc_best_trades.csv", index=False, date_format="%Y-%m-%d")
        best_stress = run_swing_backtest(prices, "2020-01-01", end,
                                        replace(best_config, fee_bps=5, slippage_bps=15))
        best_full = run_swing_backtest(prices, "2000-01-01", end, best_config)
        posthoc_best["cost_stress"] = best_stress.summary
        posthoc_best["full_history"] = best_full.summary
        best_stress.daily.to_csv(run / "posthoc_best_cost_stress_daily.csv", index=False, date_format="%Y-%m-%d")
        best_full.daily.to_csv(run / "posthoc_best_full_history_daily.csv", index=False, date_format="%Y-%m-%d")
    save("comparison.json", {
        "selected_config": asdict(config) if config else None, "baseline": baseline.summary,
        "same_rules_no_time_limit": unlimited.summary if unlimited else None,
        "selected": result, "cost_stress": stressed.summary if stressed else None,
        "selected_full_history": full_history.summary if full_history else None,
        "meets_goal": bool(result and result["return_pct"] > result["matched_buy_hold_return_pct"]
                           and result["max_drawdown_pct"] >= -max_drawdown_pct),
        "beats_original": bool(result and result["return_pct"] > baseline.summary["return_pct"]),
        "reason": None if selected else "No candidate passed the development and validation drawdown filter.",
        "posthoc_best_within_limit": posthoc_best,
        "candidates_beating_benchmark_within_limit": sum(
            r["summary"]["return_pct"] > r["summary"]["matched_buy_hold_return_pct"]
            for r in within_limit
        ),
        "benchmark": "25% initially invested in QQQ and held, 75% zero-interest cash; weight drifts. Strategy initially allocates 25% per entry. Dynamic mode may subsequently rebalance up to a 50% target; other modes allow passive drift. No leverage. Different average exposure is reported and is not pure timing alpha.",
        "assumptions": "Same adjusted prices, next-open fills, fractional research units, zero cash interest, costs per side. Stress uses fee 5bps and slippage 15bps. Each period starts flat. Candidate not promoted to default.",
    })
    return run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prices-csv", type=Path)
    parser.add_argument("--end", required=True)
    parser.add_argument("--max-drawdown-pct", type=float, default=10)
    parser.add_argument("--no-time-limit", action="store_true",
                        help="remove holding caps from the original pool and deduplicate candidates")
    parser.add_argument("--dynamic-sizing", action="store_true",
                        help="six 200-day trend/volatility candidates, 25% entries and max 50% targets")
    parser.add_argument("--full-history", action="store_true",
                        help="optimize 48 fixed trend/volatility/risk-control candidates over 2000 onward")
    parser.add_argument("--robustness", action="store_true",
                        help="pre-registered rising-trend entry filter test over a fixed neighborhood")
    parser.add_argument("--treasury", action="store_true",
                        help="pre-registered T-bill versus Treasury-fund comparison for uninvested money")
    parser.add_argument("--risk-budget", type=float, metavar="DRAWDOWN_PCT",
                        help="pre-registered cap/volatility-target choice for this drawdown budget")
    parser.add_argument("--cross-market", nargs="+", metavar="NAME=CSV",
                        help="pre-registered test of the --config-json candidate on these index price files")
    parser.add_argument("--develop", nargs="+", metavar="NAME=CSV",
                        help="pre-registered risk-dial choice on QQQ (--prices-csv) plus these index files")
    parser.add_argument("--paper", metavar="START",
                        help="append today's forward paper-trading row for --config-json, account opening at START")
    parser.add_argument("--journal-dir", type=Path, help="journal and data snapshots for --paper")
    parser.add_argument("--config-json", type=Path, help="user_choice.json whose chosen_config --cross-market tests")
    parser.add_argument("--holdout", metavar="START",
                        help="one pre-registered run of the adopted rule from START through --end")
    parser.add_argument("--upgrade-eval", action="store_true",
                        help="evaluate dynamic-entry + monthly 12m dual-momentum sleeve with switching costs")
    parser.add_argument("--recent-start", default="2021-11-22",
                        help="start date of the recent 5y check for --upgrade-eval")
    parser.add_argument("--oos-prices-csv", type=Path, help="optional pre-2000 NDX prices for --upgrade-eval")
    parser.add_argument("--oos-cash-csv", type=Path, help="optional pre-2000 DTB3 CSV for --upgrade-eval")
    parser.add_argument("--oos-bond-csv", type=Path, help="optional pre-2000 Treasury CSV for --upgrade-eval")
    parser.add_argument("--cash-csv", type=Path, help="frozen Date,DTB3 file for --robustness, --treasury, --holdout")
    parser.add_argument("--bond-csv", type=Path, help="frozen adjusted Treasury-fund prices for --treasury, --holdout")
    parser.add_argument("--save-dtb3", type=Path, help="download FRED DTB3 through --end to this CSV and stop")
    parser.add_argument("--save-prices", nargs=2, metavar=("TICKER", "PATH"),
                        help="download adjusted daily prices from 1920 (or inception) through --end to PATH and stop")
    parser.add_argument("--output", type=Path, default=Path("results/swing_research"))
    args = parser.parse_args(argv)
    try:
        if args.save_dtb3:
            print(f"Saved: {save_dtb3(args.save_dtb3, args.end).resolve()}")
            return
        if args.save_prices:
            from tradingagents.dataflows.vendors.yahoo.ohlcv import load_daily_prices

            ticker, path = args.save_prices
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            load_daily_prices(ticker, "1920-01-01", args.end).to_csv(path, index=False, date_format="%Y-%m-%d")
            print(f"Saved: {path.resolve()}")
            return
        if args.paper:
            if args.config_json is None or args.journal_dir is None:
                raise ValueError("--paper needs --config-json and --journal-dir")
            args.journal_dir.mkdir(parents=True, exist_ok=True)
            row = paper_update(args.config_json, args.paper, args.journal_dir)
            if row is None:
                print("No new row: waiting for the session before START, or this session is already logged.")
            else:
                print(json.dumps(row, indent=2, default=str))
                if row.get("alert"):
                    print(f"ALERT: {row['alert']}")
                if row["stop"]:
                    print("STOP: paper drawdown breached the budget.")
            return
        if args.cross_market:
            if args.config_json is None or not all("=" in item for item in args.cross_market):
                raise ValueError("--cross-market needs NAME=CSV items and --config-json")
            markets = {name: Path(path) for name, path in (item.split("=", 1) for item in args.cross_market)}
            run = cross_market_research(markets, args.config_json, args.end, args.output)
            print((run / "results.json").read_text(encoding="utf-8"))
            print(f"Saved: {run.resolve()}")
            return
        if args.develop:
            if args.prices_csv is None or args.cash_csv is None or args.bond_csv is None \
                    or not all("=" in item for item in args.develop):
                raise ValueError("--develop needs NAME=CSV items plus --prices-csv, --cash-csv and --bond-csv")
            markets = {name: Path(path) for name, path in (item.split("=", 1) for item in args.develop)}
            run = development_research(args.prices_csv, args.cash_csv, args.bond_csv, markets, args.end,
                                       args.output, args.max_drawdown_pct)
            print((run / "selection.json").read_text(encoding="utf-8"))
            print(f"Saved: {run.resolve()}")
            return
        bonded = args.treasury or args.holdout or args.risk_budget or args.upgrade_eval
        if (args.prices_csv is None or ((args.robustness or bonded) and args.cash_csv is None)
                or (bonded and args.bond_csv is None)):
            raise ValueError("--prices-csv is required; --robustness needs --cash-csv; "
                             "--treasury, --holdout, --risk-budget and --upgrade-eval need --cash-csv and --bond-csv")
        if args.upgrade_eval:
            run = upgrade_research(args.prices_csv, args.cash_csv, args.bond_csv, args.end, args.output,
                                   recent_start=args.recent_start, max_drawdown_pct=args.max_drawdown_pct,
                                   oos_prices_csv=args.oos_prices_csv, oos_cash_csv=args.oos_cash_csv,
                                   oos_bond_csv=args.oos_bond_csv)
            print((run / "evaluation.json").read_text(encoding="utf-8"))
            print(f"Saved: {run.resolve()}")
            return
        if args.risk_budget:
            run = risk_budget_research(args.prices_csv, args.cash_csv, args.bond_csv, args.end, args.output,
                                       args.risk_budget)
            print((run / "selection.json").read_text(encoding="utf-8"))
            print(f"Saved: {run.resolve()}")
            return
        if args.holdout:
            run = holdout_research(args.prices_csv, args.cash_csv, args.bond_csv, args.holdout, args.end, args.output)
            print((run / "decision.json").read_text(encoding="utf-8"))
            print(f"Saved: {run.resolve()}")
            return
        if args.treasury:
            run = treasury_research(args.prices_csv, args.cash_csv, args.bond_csv, args.end, args.output)
            print((run / "decision.json").read_text(encoding="utf-8"))
            print(f"Saved: {run.resolve()}")
            return
        if args.robustness:
            run = robustness_research(args.prices_csv, args.cash_csv, args.end, args.output)
            print((run / "decision.json").read_text(encoding="utf-8"))
            print(f"Saved: {run.resolve()}")
            return
        if args.full_history:
            run = full_history_research(args.prices_csv, args.end, args.output, args.max_drawdown_pct)
        else:
            run = research(args.prices_csv, args.end, args.output, args.max_drawdown_pct,
                           args.no_time_limit, args.dynamic_sizing)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Swing research failed: {exc}\n")
    print((run / "comparison.json").read_text(encoding="utf-8"))
    print(f"Saved: {run.resolve()}")


if __name__ == "__main__":
    main()
