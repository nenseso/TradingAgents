"""A sourced benchmark estimate; never let decision agents invent this input."""

from __future__ import annotations

import math
from datetime import date, timedelta

from tradingagents.dataflows.vendors.yahoo.market import get_closes


def get_latest_etf_scenario_estimate(
    ticker: str, *, as_of_date: str | None = None, horizon_days: int | None = None, results_dir=None
) -> dict | None:
    """Retrieve the latest PM scenario expected return from compare mode reports or previous run logs for ticker."""
    import json
    import re
    from pathlib import Path

    ticker = ticker.upper()
    if as_of_date is not None:
        # A different start date would also change the scenario's end date.
        roots = [Path.home() / ".tradingagents" / "logs"]
        if results_dir:
            roots.insert(0, Path(results_dir))
        estimates = []
        for root in dict.fromkeys(roots):
            path = root / ticker / "TradingAgentsStrategy_logs" / f"full_states_log_{as_of_date}.json"
            try:
                run = json.loads(path.read_text(encoding="utf-8"))
                scenario = run["final_decision"]
                if (
                    run.get("company_of_interest") != ticker or run.get("trade_date") != as_of_date
                    or run.get("final_parse_error") or scenario.get("horizon_days") != horizon_days
                ):
                    continue
                from tradingagents.agents.scenario_math import compute_scenario_metrics
                metrics = compute_scenario_metrics(
                    scenario["scenarios"], scenario["reference_price"], run.get("benchmark_estimate"))
                if metrics:
                    estimates.append((path.stat().st_mtime, {
                        "ticker": ticker, "date": as_of_date, "horizon_days": horizon_days,
                        "expected_return": metrics["expected_return"],
                        "reference_price": metrics["reference_price"],
                        "weighted_target_price": metrics["weighted_price"],
                        "source": f"{ticker} PM scenario from completed {as_of_date} run ({horizon_days} sessions)",
                    }))
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                continue
        return max(estimates, key=lambda item: item[0])[1] if estimates else None

    # 1. Check compare mode output directories in workspace and global logs
    cand_dirs = [
        Path.cwd() / "results",
        Path.home() / ".tradingagents" / "logs",
        Path.cwd() / "reports",
    ]
    for base_dir in cand_dirs:
        if not base_dir.exists():
            continue
        compare_folders = sorted(base_dir.glob("COMPARE_*"), reverse=True)
        for cf in compare_folders:
            date_dirs = sorted([d for d in cf.iterdir() if d.is_dir()], reverse=True)
            for dd in date_dirs:
                cs_file = dd / "reports" / "common_scenarios.md"
                if cs_file.is_file():
                    try:
                        content = cs_file.read_text(encoding="utf-8")
                        for line in content.splitlines():
                            if f"**{ticker.upper()}**" in line or f"| {ticker.upper()} |" in line:
                                # Parse expected return from formula or cell e.g. `= +1.75%` or `+1.75%`
                                m = re.search(r"=\s*([+-]?\d+(?:\.\d+)?)\s*%", line)
                                if m:
                                    exp_ret = float(m.group(1)) / 100.0
                                    return {
                                        "ticker": ticker.upper(),
                                        "date": dd.name,
                                        "expected_return": float(exp_ret),
                                        "source": f"联合模式最新运行共同情景估计 ({dd.name})",
                                    }
                    except Exception:
                        pass

    # 2. Check single-ticker strategy logs
    log_dir = Path.home() / ".tradingagents" / "logs" / ticker.upper()
    strat_dir = log_dir / "TradingAgentsStrategy_logs"
    if strat_dir.exists():
        files = sorted(strat_dir.glob("full_states_log_*.json"), reverse=True)
        for f in files:
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                fd = data.get("final_decision") or {}
                scenarios = fd.get("scenarios")
                ref_p = fd.get("reference_price") or 0.0
                if scenarios and ref_p > 0:
                    from tradingagents.agents.scenario_math import compute_scenario_metrics
                    metrics = compute_scenario_metrics(scenarios, ref_p, data.get("benchmark_estimate"))
                    if not metrics:
                        continue
                    dt = f.stem.replace("full_states_log_", "")
                    return {
                        "ticker": ticker.upper(),
                        "date": dt,
                        "expected_return": metrics["expected_return"],
                        "reference_price": float(ref_p),
                        "weighted_target_price": metrics["weighted_price"],
                        "source": f"{ticker.upper()} 最近一次运行 PM 情景加权估计 ({dt})",
                    }
            except Exception:
                pass
    return None


def _get_dtb3_rate(as_of_date: str, horizon: int) -> dict:
    """Retrieve the FRED DTB3 rate as of date; yields are None when FRED cannot supply it."""
    try:
        import pandas as pd

        from tradingagents.dataflows.vendors.fred import _fred_today, _request
        cutoff = pd.Timestamp(as_of_date)
        pit = min(as_of_date, _fred_today())
        obs_data = _request("series/observations", {
            "series_id": "DTB3",
            "observation_start": (cutoff - pd.DateOffset(days=30)).strftime("%Y-%m-%d"),
            "observation_end": pit,
            "realtime_start": pit,
            "realtime_end": pit,
        })
        obs_list = [o for o in obs_data.get("observations", []) if o.get("value") not in (".", None)]
        if obs_list:
            rf_annual = float(obs_list[-1]["value"]) / 100.0
            rf_horizon = rf_annual * (horizon / 252.0)
            return {
                "ticker": "DTB3",
                "series": "FRED DTB3 (3-Month Treasury Bill rate / Cash proxy)",
                "annual_yield": rf_annual,
                "horizon_yield": rf_horizon,
                "as_of": obs_list[-1]["date"],
            }
        reason = "FRED DTB3 returned no observations"
    except Exception as exc:
        reason = f"FRED DTB3 request failed ({type(exc).__name__})"
    return {
        "ticker": "DTB3",
        "series": f"unavailable: {reason}",
        "annual_yield": None,
        "horizon_yield": None,
        "as_of": None,
    }


def historical_state_prior(closes, horizon: int, min_episodes: int = 20, gap: int = 20) -> dict | None:
    """Forward returns after past days in the same technical state as the last close.

    The state is close vs 200d and 50d SMA, MACD histogram sign and direction, and RSI band.
    Conditions are dropped from the end until at least ``min_episodes`` episodes remain.
    Signal days fewer than ``gap`` sessions apart count as one episode, and only windows
    that end by the last close are used, so nothing after the run date is read.
    """
    import numpy as np
    import pandas as pd

    c = pd.to_numeric(pd.Series(closes), errors="coerce").dropna()
    if len(c) < 200 + horizon + min_episodes:
        return None
    sma200, sma50 = c.rolling(200).mean(), c.rolling(50).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + gain / loss)
    features = [
        ("close vs 200d SMA", np.where(c >= sma200, "above", "below")),
        ("close vs 50d SMA", np.where(c >= sma50, "above", "below")),
        ("MACD histogram", np.char.add(np.where(hist < 0, "negative", "positive"),
                                       np.where(hist.diff() < 0, ", falling", ", rising"))),
        ("RSI(14)", pd.cut(rsi, [-1, 30, 40, 60, 70, 101], right=False,
                           labels=["<30", "30-40", "40-60", "60-70", ">=70"]).astype(str).to_numpy()),
    ]
    forward = (c.shift(-horizon) / c - 1).to_numpy()
    usable = sma200.notna().to_numpy() & np.isfinite(forward)
    for k in range(len(features), 0, -1):
        mask = usable.copy()
        for _, labels in features[:k]:
            mask &= labels == labels[-1]
        starts, last = [], None
        for i in np.flatnonzero(mask):
            if last is None or i - last > gap:
                starts.append(i)
            last = i
        if len(starts) >= min_episodes:
            returns = forward[starts]
            return {
                "conditions": [f"{name}: {labels[-1]}" for name, labels in features[:k]],
                "dropped": [name for name, _ in features[k:]],
                "episodes": len(starts),
                "since": pd.Timestamp(c.index[starts[0]]).date().isoformat(),
                "deciles": [float(np.percentile(returns, q)) for q in range(10, 100, 10)],
                "returns": [float(x) for x in returns],
                "episode_dates": [pd.Timestamp(c.index[i]).date().isoformat() for i in starts],
                "end_dates": [pd.Timestamp(c.index[i + horizon]).date().isoformat() for i in starts],
                "horizon_days": horizon,
            }
    return None


def _target_history(fetch, target_ticker, cutoff, start: str, end: str, horizon: int, benchmark_prices=None):
    """The target's own (10-year horizon-return percentiles, same-state prior); None for what fails."""
    import numpy as np
    import pandas as pd

    # Calculate target's own historical 60-day return percentiles (P10, P50, P90)
    target_percentiles = None
    state_prior = None
    comparison = {}
    if target_ticker:
        try:
            # Full history feeds the same-state prior; the percentiles keep the 10-year window.
            full_start = (cutoff - pd.DateOffset(years=40)).date().isoformat()
            t_all = fetch(target_ticker, full_start, end).copy()
            t_all.index = pd.to_datetime(t_all.index).tz_localize(None).normalize()
            t_all = t_all[~t_all.index.duplicated(keep="last")].sort_index()
            t_all = pd.to_numeric(t_all[t_all.index <= cutoff], errors="coerce")
            try:
                state_prior = historical_state_prior(t_all, horizon)
            except Exception:
                state_prior = None
            if benchmark_prices is not None:
                aligned = pd.concat([t_all, benchmark_prices], axis=1, join="inner").dropna()
                aligned.columns = ["target", "benchmark"]
                if len(aligned) >= 6 and aligned.index[-1] == t_all.dropna().index[-1]:
                    trailing = aligned.iloc[-1] / aligned.iloc[-6] - 1
                    comparison["relative_strength_5d"] = {
                        "as_of": aligned.index[-1].date().isoformat(),
                        "target_return": float(trailing["target"]),
                        "benchmark_return": float(trailing["benchmark"]),
                    }
                if state_prior:
                    # Use the target's actual end dates; an inner join can shorten a missing-data window.
                    starts = pd.to_datetime(state_prior["episode_dates"])
                    ends = pd.to_datetime(state_prior["end_dates"])
                    begin = benchmark_prices.reindex(starts).to_numpy(dtype=float)
                    finish = benchmark_prices.reindex(ends).to_numpy(dtype=float)
                    valid = np.isfinite(begin) & np.isfinite(finish) & (begin > 0) & (finish > 0)
                    if valid.any():
                        benchmark_returns = finish[valid] / begin[valid] - 1
                        target_returns = np.array(state_prior["returns"])[valid]
                        excess = target_returns - benchmark_returns
                        comparison["paired_benchmark"] = {
                            "ticker": benchmark_prices.name or "QQQ",
                            "horizon_days": horizon,
                            "episode_dates": [d for d, ok in zip(state_prior["episode_dates"], valid, strict=False) if ok],
                            "end_dates": [d for d, ok in zip(state_prior["end_dates"], valid, strict=False) if ok],
                            "target_returns": target_returns.tolist(),
                            "benchmark_returns": benchmark_returns.tolist(),
                            "episodes": len(excess), "mean_excess": float(excess.mean()),
                            "beat_rate": float((excess > 0).mean()),
                        }
            t_prices = t_all[t_all.index >= pd.Timestamp(start)]
            t_returns = (t_prices / t_prices.shift(horizon) - 1).dropna()
            t_returns = t_returns[t_returns.map(math.isfinite)]
            if not t_returns.empty:
                p10 = float(np.percentile(t_returns, 10))
                p50 = float(np.percentile(t_returns, 50))
                p90 = float(np.percentile(t_returns, 90))
                target_percentiles = {
                    "p10": p10,
                    "p50": p50,
                    "p90": p90,
                    "sample_count": len(t_returns),
                }
        except Exception:
            pass
    return target_percentiles, state_prior, comparison


def benchmark_estimate(
    as_of_date: str,
    config: dict,
    fetch_closes=None,
    target_ticker: str | None = None,
    current_position: float | None = None,
    completed_through: str | None = None,
) -> dict:
    horizon = config.get("evaluation_horizon_days", 60)
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("evaluation_horizon_days must be a positive integer (trading sessions)")
    supplied = config.get("benchmark_expected_return")

    from tradingagents.agents.context import is_etf_instrument
    target_is_etf = is_etf_instrument(target_ticker or "", config=config)

    bench_ticker = config.get("benchmark_ticker") or "QQQ"
    # When analyzed instrument is identical to benchmark, switch to etf_benchmark (default SPY)
    if target_ticker and target_ticker.strip().upper() == bench_ticker.strip().upper():
        bench_ticker = config.get("etf_benchmark") or "SPY"

    def scenario_for(ticker):
        return get_latest_etf_scenario_estimate(
            ticker, as_of_date=as_of_date, horizon_days=horizon, results_dir=config.get("results_dir")
        )

    is_us_stock = bool(target_ticker and not target_is_etf and bench_ticker == "QQQ")
    alt_etf_ticker = "SPY" if is_us_stock else None
    alt_etf_estimate = scenario_for(alt_etf_ticker) if alt_etf_ticker else None

    result = {
        "ticker": bench_ticker,
        "target_ticker": target_ticker,
        "horizon_days": horizon,
        "expected_return": None,
        "source": "unavailable",
        "as_of_date": as_of_date,
        "alt_etf_ticker": alt_etf_ticker,
        "alt_etf_estimate": alt_etf_estimate,
        "output_language": config.get("output_language", "zh-CN"),
    }
    if supplied is not None:
        if isinstance(supplied, bool) or not math.isfinite(float(supplied)) or float(supplied) < -1:
            raise ValueError("benchmark_expected_return must be a finite decimal return >= -1")
        return dict(
            result,
            expected_return=float(supplied),
            source="configuration: benchmark_expected_return",
        )

    years = int(config.get("benchmark_history_years", 10))
    if years <= 0:
        raise ValueError("benchmark_history_years must be positive")
    if years < 10 and "benchmark_history_years" not in config:
        years = 10
    import pandas as pd

    cutoff = pd.Timestamp(min(as_of_date, completed_through) if completed_through else as_of_date)
    start = (cutoff - pd.DateOffset(years=years)).date().isoformat()
    end = (min(cutoff.date(), date.today()) + timedelta(days=1)).isoformat()

    # RULE 2 (Requirement 9): When target is an already held individual stock (not an ETF, current_position > 0):
    # - Primary Benchmark: Cash (DTB3) representing the proceeds/opportunity cost of selling the position.
    # - Secondary Benchmark: Latest SPY scenario estimate from joint compare mode / latest runs.
    # - Forbidden: Never use QQQ 10-year historical mean as expected return!
    if not target_is_etf and current_position and float(current_position) > 0:
        risk_free = _get_dtb3_rate(as_of_date, horizon)
        spy_est = alt_etf_estimate if alt_etf_ticker else scenario_for("SPY")
        target_percentiles, state_prior, _ = _target_history(
            fetch_closes or get_closes, target_ticker, cutoff, start, end, horizon)
        return dict(
            result,
            primary_benchmark_type="cash",
            benchmark_type="cash",
            ticker="DTB3",
            expected_return=risk_free["horizon_yield"],
            source=(
                "FRED DTB3 (Cash Liquidation Opportunity Cost)"
                if risk_free["horizon_yield"] is not None
                else risk_free["series"]
            ),
            risk_free_rate=risk_free,
            alt_etf_ticker="SPY",
            alt_etf_estimate=spy_est,
            is_held_position=True,
            current_position=float(current_position),
            target_historical_percentiles=target_percentiles,
            state_prior=state_prior,
        )

    try:
        full_start = (cutoff - pd.DateOffset(years=40)).date().isoformat() if is_us_stock else start
        benchmark_prices = (fetch_closes or get_closes)(result["ticker"], full_start, end).copy()
        prices = benchmark_prices
        prices.index = pd.to_datetime(prices.index).tz_localize(None).normalize()
        prices = prices[~prices.index.duplicated(keep="last")].sort_index()
        benchmark_prices = pd.to_numeric(prices[prices.index <= cutoff], errors="coerce")
        benchmark_prices.name = result["ticker"]
        prices = prices[(prices.index <= cutoff) & (prices.index >= pd.Timestamp(start))]
        prices = pd.to_numeric(prices, errors="coerce")
        returns = (prices / prices.shift(horizon) - 1).dropna()
        returns = returns[returns.map(math.isfinite)]
        if returns.empty or (prices <= 0).any() or (cutoff - prices.index[-1]).days > 7:
            raise ValueError("insufficient valid benchmark history")

        mean_ret = float(returns.mean())
        median_ret = float(returns.median())
        window_count = len(returns)
        independent_count = int(len(prices) // horizon)
        overlap_ratio = f"{100.0 * (1.0 - 1.0 / horizon):.1f}%" if horizon > 1 else "0%"

        # Query FRED risk-free rate as of cutoff date (DTB3: 3-Month Treasury Bill secondary market rate)
        risk_free = None
        try:
            from tradingagents.dataflows.vendors.fred import _fred_today, _request
            pit = min(as_of_date, _fred_today())
            realtime = {"realtime_start": pit, "realtime_end": pit}
            obs_data = _request("series/observations", {
                "series_id": "DTB3",
                "observation_start": (cutoff - pd.DateOffset(days=30)).strftime("%Y-%m-%d"),
                "observation_end": pit,
                **realtime,
            })
            obs_list = [o for o in obs_data.get("observations", []) if o.get("value") not in (".", None)]
            if obs_list:
                rf_annual = float(obs_list[-1]["value"]) / 100.0
                rf_horizon = rf_annual * (horizon / 252.0)
                risk_free = {
                    "ticker": "DTB3",
                    "series": "FRED DTB3 (3-Month Treasury Bill rate / Cash proxy)",
                    "annual_yield": rf_annual,
                    "horizon_yield": rf_horizon,
                    "as_of": obs_list[-1]["date"],
                }
        except Exception:
            pass

        target_percentiles, state_prior, comparison = _target_history(
            fetch_closes or get_closes, target_ticker, cutoff, start, end, horizon, benchmark_prices)

        equity_ref = {
            "ticker": result["ticker"],
            "expected_return": mean_ret,
            "median_return": median_ret,
            "source": f"Yahoo Finance adjusted {result['ticker']} historical closes; arithmetic mean & median of completed overlapping horizon returns",
            "sample_start": prices.index[0].date().isoformat(),
            "sample_end": prices.index[-1].date().isoformat(),
            "window_count": window_count,
            "independent_samples": independent_count,
            "window_overlap": overlap_ratio,
            "history_years": years,
        }

        # RULE 1: When target is an ETF with zero holdings (current_position in (0, None)),
        # the primary excess benchmark MUST be Cash (DTB3)
        if target_is_etf and (current_position in (0, 0.0, None)) and risk_free:
            return dict(
                result,
                primary_benchmark_type="cash",
                ticker="DTB3",
                expected_return=risk_free["horizon_yield"],
                source=f"FRED DTB3 (3-Month Treasury Bill rate / Cash proxy as of {risk_free['as_of']})",
                risk_free_rate=risk_free,
                equity_index_reference=equity_ref,
                target_historical_percentiles=target_percentiles,
                state_prior=state_prior,
                position_unknown=current_position is None,
            )

        paired = comparison.get("paired_benchmark")
        paired_mean = float(sum(paired["benchmark_returns"]) / paired["episodes"]) if paired else None
        return dict(
            result,
            **comparison,
            primary_benchmark_type="equity_index",
            expected_return=paired_mean if target_ticker else mean_ret,
            median_return=float(pd.Series(paired["benchmark_returns"]).median()) if paired else median_ret,
            source=(f"Yahoo Finance adjusted {result['ticker']} returns on the target's same episode dates and end dates; "
                    "scenario probabilities are applied to both assets by scenario_math") if paired else "unavailable: no paired historical episodes",
            equity_scenario_estimate=None,
            sample_start=prices.index[0].date().isoformat(),
            sample_end=prices.index[-1].date().isoformat(),
            window_count=window_count,
            independent_samples=independent_count,
            window_overlap=overlap_ratio,
            history_years=years,
            risk_free_rate=risk_free,
            equity_index_reference=equity_ref,
            target_historical_percentiles=target_percentiles,
            state_prior=state_prior,
        )
    except Exception as exc:
        return dict(result, reason=f"benchmark estimate unavailable ({type(exc).__name__})")


def render_benchmark(result: dict) -> str:
    lang = result.get("output_language", "zh-CN")
    is_en = str(lang).lower().startswith("en")
    target_name = result.get("target_ticker") or "Target"
    horizon = result.get("horizon_days", 60)
    rf = result.get("risk_free_rate")
    alt_ticker = result.get("alt_etf_ticker")
    alt_est = result.get("alt_etf_estimate")
    tp = result.get("target_historical_percentiles")
    primary_type = result.get("primary_benchmark_type", "equity_index")
    is_held = result.get("is_held_position", False)
    curr_pos = result.get("current_position", 0.0)

    lines = []
    if primary_type == "cash":
        rf_yield = result.get("expected_return")
        rf_str = f"{rf_yield:.2%}" if rf_yield is not None else ""
        if rf_yield is None:
            lines.append(
                f"Cash benchmark (DTB3) unavailable: {result.get('source')}. Do not compute excess return versus cash."
                if is_en
                else f"现金基准 (DTB3) 不可用：{result.get('source')}。不得计算相对现金的超额收益。"
            )
        elif is_held:
            if is_en:
                lines.append(
                    f"Primary Benchmark (Cash - DTB3): horizon={horizon} trading sessions; "
                    f"expected cash return={rf_str}; source={result.get('source')}."
                )
                lines.append(
                    f"Mandate: Portfolio currently holds {target_name} ({curr_pos:g} shares). "
                    f"The direct hurdle and opportunity cost of holding (vs liquidating to cash) is Cash (DTB3 {rf_str}). "
                    f"All scenario excess returns and numeric calibrations MUST use this Cash benchmark as primary."
                )
            else:
                lines.append(
                    f"核心主基准 (现金 - DTB3): 期限={horizon} 交易日; 预期现金收益率={rf_str}; 来源={result.get('source')}。"
                )
                lines.append(
                    f"【已持仓个股基准指令】：当前组合已持有标的 {target_name}（{curr_pos:g} 股）。"
                    f"继续持有的直接机会成本是卖出变现后的现金收益（DTB3 收益率 {rf_str}）。"
                    f"所有情景分析与代码数值校准的超额收益必须统一以此现金主基准计算。"
                )
        else:
            if is_en:
                lines.append(
                    f"Primary Excess Benchmark (Cash - DTB3): horizon={horizon} trading sessions; "
                    f"expected cash return={rf_str}; source={result.get('source')}."
                )
                lines.append(
                    f"Mandate: The position in {target_name} was not supplied; do not assume it is 0. "
                    f"The hurdle rate for holding exposure is beating Cash (DTB3 {rf_str}). "
                    f"All scenario excess returns and numeric calibrations MUST use this Cash benchmark."
                    if result.get("position_unknown") else
                    f"Mandate: Current position of {target_name} is 0. The hurdle rate for initiating exposure is beating Cash (DTB3 {rf_str}). "
                    f"All scenario excess returns and numeric calibrations MUST use this Cash benchmark."
                )
            else:
                lines.append(
                    f"核心主基准 (现金 - DTB3): 期限={horizon} 交易日; 预期现金收益率={rf_str}; 来源={result.get('source')}。"
                )
                lines.append(
                    f"【基准指令】：本次运行未提供 {target_name} 的持仓，不得假设为 0。是否配置该标的的首要门槛是跑赢现金（DTB3 收益率 {rf_str}）。"
                    f"所有情景分析与代码数值校准的超额收益必须统一以此现金基准为基准计算。"
                    if result.get("position_unknown") else
                    f"【基准指令】：当前持有标的 {target_name} 仓位为 0，建仓的首要门槛是跑赢现金（DTB3 收益率 {rf_str}）。"
                    f"所有情景分析与代码数值校准的超额收益必须统一以此现金基准为基准计算。"
                )
    else:
        mean_val = result.get("expected_return")
        median_val = result.get("median_return")
        mean_str = f"{mean_val:.2%}" if mean_val is not None else "unavailable"
        median_str = f"{median_val:.2%}" if median_val is not None else "unavailable"
        historical_median = "" if result.get("equity_scenario_estimate") else (
            f" median return={median_str};" if is_en else f" 中位数={median_str};"
        )
        if result.get("paired_benchmark"):
            lines.append(
                f"Paired benchmark ({result['ticker']}): horizon={horizon} sessions; equal-weight sample mean={mean_str}. "
                "For expected excess return, code regroups these same-date samples by the target scenarios and applies "
                "the same probabilities to both assets. The benchmark return therefore depends on the scenario weights."
                if is_en else
                f"配对基准 ({result['ticker']})：期限={horizon} 交易日，配对样本等权均值={mean_str}。"
                "预期超额由代码按标的情景对同起止日期样本分组，对两种资产应用相同概率；基准收益随情景权重变化。"
            )
        elif is_en:
            lines.append(
                f"Primary Benchmark ({result['ticker']}): horizon={horizon} trading sessions; "
                f"expected return={mean_str};{historical_median} source={result['source']}."
            )
        else:
            lines.append(
                f"核心主基准 ({result['ticker']}): 期限={horizon} 交易日; 预期期望收益率={mean_str};"
                f"{historical_median} 来源={result['source']}。"
            )

        if rf is not None and rf.get("horizon_yield") is not None:
            if is_en:
                lines.append(
                    f"Cash benchmark (DTB3): horizon={horizon} trading sessions; "
                    f"expected cash return={rf['horizon_yield']:.2%} "
                    f"(annualized {rf['annual_yield']:.2%}, as of {rf['as_of']}); source={rf['series']}."
                )
            else:
                lines.append(
                    f"现金基准 (DTB3): 期限={horizon} 交易日; 预期现金收益率={rf['horizon_yield']:.2%}"
                    f"（年化 {rf['annual_yield']:.2%}，数据日期 {rf['as_of']}）; 来源={rf['series']}。"
                )
        else:
            lines.append(
                "Cash benchmark (DTB3) unavailable. Do not compute excess return versus cash."
                if is_en
                else "现金基准 (DTB3) 不可用。不得计算相对现金的超额收益。"
            )

    if alt_ticker:
        if alt_est and alt_est.get("expected_return") is not None:
            a_exp = alt_est["expected_return"]
            if is_en:
                lines.append(
                    f"Alternative ETF Benchmark ({alt_ticker}): Latest completed PM scenario expected return = {a_exp:+.2%} "
                    f"(source: {alt_est.get('source')}). "
                    f"Mandate: When comparing with {alt_ticker}, you MUST use this latest scenario estimate ({a_exp:+.2%}); do NOT use historical mean."
                )
            else:
                lines.append(
                    f"横向对照 ETF 基准 ({alt_ticker}): 最近一次实际运行 PM 情景加权预期收益率 = {a_exp:+.2%} "
                    f"（来源：{alt_est.get('source')}）。"
                    f"【跨 ETF 比较指令】：在与 {alt_ticker} 比较时，必须使用其实际情景预期估计值 ({a_exp:+.2%})，严禁使用其静态历史均值。"
                )
        else:
            if is_en:
                lines.append(
                    f"Alternative ETF Benchmark ({alt_ticker}): Latest scenario estimate unavailable. State this limitation explicitly rather than substituting a historical mean."
                )
            else:
                lines.append(
                    f"横向对照 ETF 基准 ({alt_ticker}): 暂缺最近一次运行的情景估计值。请明确说明该限制，严禁使用历史均值替代。"
                )

    if (result.get("equity_scenario_estimate") or result.get("paired_benchmark")) and (historical := result.get("equity_index_reference")):
        lines.append(
            f"Historical {historical['ticker']} mean {historical['expected_return']:.2%}, "
            f"median {historical['median_return']:.2%} (context only)."
            if is_en else f"{historical['ticker']} 历史均值 {historical['expected_return']:.2%}、"
            f"中位数 {historical['median_return']:.2%}，仅作背景参考。"
        )
    if recent := result.get("relative_strength_5d"):
        excess = recent["target_return"] - recent["benchmark_return"]
        lines.append(
            f"Five-session price performance through {recent['as_of']}: {target_name} {recent['target_return']:+.2%}, "
            f"{result['ticker']} {recent['benchmark_return']:+.2%}, difference {excess * 100:+.2f} pp."
            if is_en else f"截至 {recent['as_of']} 的近五个交易日：{target_name} {recent['target_return']:+.2%}、"
            f"{result['ticker']} {recent['benchmark_return']:+.2%}，相差 {excess * 100:+.2f} 个百分点。"
        )

    if tp:
        p10 = tp["p10"]
        p50 = tp["p50"]
        p90 = tp["p90"]
        if is_en:
            lines.append(
                f"Target {target_name} Historical {horizon}-Day Return Distribution (past 10 years): "
                f"P10={p10:.2%}, P50={p50:.2%}, P90={p90:.2%}. "
                f"(Historical reference only, not a forecast)."
            )
        else:
            lines.append(
                f"标的 {target_name} 近 10 年历史 {horizon} 交易日收益率分布参考: "
                f"10%分位 (P10)={p10:.2%}, 50%分位/中位数 (P50)={p50:.2%}, 90%分位 (P90)={p90:.2%} "
                f"(仅供历史情景锚定参考，非未来预测)。"
            )

    sp = result.get("state_prior")
    if sp:
        deciles = ", ".join(f"P{10 * (i + 1)}={v:+.2%}" for i, v in enumerate(sp["deciles"]))
        conditions = "; ".join(sp["conditions"])
        cash = (rf or {}).get("horizon_yield") if isinstance(rf, dict) else None
        beat = sum(r > cash for r in sp["returns"]) / len(sp["returns"]) if cash is not None else None
        if is_en:
            beat_text = f"; beat cash in {beat:.0%} of episodes" if beat is not None else ""
            lines.append(
                f"Historical same-state prior for {target_name}: {sp['episodes']} episodes since {sp['since']} "
                f"with the same technical state as now ({conditions}); nearby signals count once and return windows can overlap. "
                f"Following {horizon}-session returns: {deciles}{beat_text}."
            )
            lines.append(
                "Scenario probability mandate: start each scenario's probability from the share of these episodes whose "
                "return falls inside that scenario's price range. Make the three ranges contiguous (bear high = base low, "
                "base high = bull low). Every bound must be a finite price: put the bear low near the P10 price and the "
                "bull high near the P90 price, never 0 or infinity; the bear probability still counts outcomes below its "
                "low and the bull probability outcomes above its high. Any scenario more than 10 "
                "percentage points away from its historical share needs a specific reason beyond the technical state "
                "(macro, events, fundamentals) in the rationale. The prior matches only the technical state, not the "
                "macro backdrop, and the sample is small."
            )
        else:
            beat_text = f"；其中 {beat:.0%} 跑赢现金" if beat is not None else ""
            lines.append(
                f"标的 {target_name} 历史同类技术状态先验：{sp['since']} 起与当前技术状态相同（{conditions}）的 "
                f"{sp['episodes']} 次信号（相邻信号合并，远期收益窗口可能重叠），之后 {horizon} 个交易日收益：{deciles}{beat_text}。"
            )
            lines.append(
                "【情景概率先验指令】：每个情景的概率必须从「这些历史情形中收益落在该情景价格区间内的比例」出发。"
                "三个价格区间须首尾相连（熊市上沿=基准下沿，基准上沿=牛市下沿）。每个区间边界都必须是有限价格："
                "熊市下沿取 P10 附近对应的价格、牛市上沿取 P90 附近对应的价格，不得写 0 或无穷大；"
                "但熊市概率要计入低于下沿的结果，牛市概率计入高于上沿的结果。"
                "任一情景与历史比例相差超过 10 个百分点，须在 Rationale 中写明技术状态之外的具体理由（宏观、事件、基本面等）。"
                "该先验只匹配技术状态，没有匹配宏观环境，样本也较小。"
            )

        lines.append(
            "Expected returns use each scenario's actual historical mean, including tails, weighted by its probability. "
            "Benchmark returns use the same grouping, dates, horizon and probabilities. Never use range midpoints; "
            "missing group samples or incomplete pairs make the corresponding calculation unavailable."
            if is_en else
            "期望收益采用各情景历史样本的实际平均收益（含尾部），按情景概率加权；基准采用相同分组、起止日期、期限与概率。"
            "禁止区间中点替代，缺组内样本或完整配对时，对应测算不可用。"
        )

        returns = ", ".join(f"{value:+.2%}" for value in sp["returns"])
        lines.append(f"Episode returns: {returns}." if is_en else f"逐次收益：{returns}。")
        if pair := result.get("paired_benchmark"):
            lines.append(
                f"Same dates vs {result['ticker']}: {pair['episodes']} matched returns, "
                f"mean difference {pair['mean_excess'] * 100:+.2f} pp, beat rate {pair['beat_rate']:.0%}."
                if is_en else f"与 {result['ticker']} 同日期配对 {pair['episodes']} 次，平均超额 "
                f"{pair['mean_excess'] * 100:+.2f} 个百分点，跑赢比例 {pair['beat_rate']:.0%}。"
            )
            if pair.get("benchmark_returns"):
                lines.extend(["| Start | End | Target return | Benchmark return |", "|---|---|---:|---:|"])
                lines.extend(
                    f"| {start} | {end} | {target:+.4%} | {bench:+.4%} |"
                    for start, end, target, bench in zip(
                        pair["episode_dates"], pair["end_dates"], pair["target_returns"], pair["benchmark_returns"], strict=False)
                )
    return "\n".join(lines)


def compute_historical_betas(
    target_tickers: list[str],
    as_of_date: str,
    benchmark_ticker: str = "SPY",
    fetch_closes=None,
) -> dict[str, dict]:
    """Compute 1-to-2 year daily return regression beta and 60-day short-term beta relative to benchmark_ticker (SPY).

    Formula:
      Beta = Cov(R_i, R_m) / Var(R_m)
    Returns:
      {
         "QQQ": {
             "beta_long": float | None,     # 1-2 year regression beta (None if unavailable)
             "beta_60d": float | None,      # 60-day regression beta (None if unavailable)
             "sample_days_long": int,       # trading days used
             "sample_days_60d": int,
             "status": "ok" | "unavailable",
         },
         ...
      }
    """
    from datetime import date, timedelta

    import numpy as np
    import pandas as pd

    from tradingagents.dataflows.vendors.yahoo.market import get_closes

    cutoff = pd.Timestamp(as_of_date)
    start_date = (cutoff - pd.DateOffset(years=2)).date().isoformat()
    end_date = (min(cutoff.date(), date.today()) + timedelta(days=1)).isoformat()

    def _fetch_series(symbol_name: str) -> pd.Series:
        if fetch_closes:
            return fetch_closes(symbol_name, start_date, end_date)
        try:
            from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv
            df = load_ohlcv(symbol_name, as_of_date)
            if df is not None and not df.empty and "Close" in df.columns and "Date" in df.columns:
                df_c = df.copy()
                df_c["Date"] = pd.to_datetime(df_c["Date"]).dt.tz_localize(None).dt.normalize()
                df_c = df_c.set_index("Date").sort_index()
                sub = df_c.loc[(df_c.index >= pd.Timestamp(start_date)) & (df_c.index <= cutoff), "Close"]
                if not sub.empty:
                    return sub
        except Exception:
            pass
        return get_closes(symbol_name, start_date, end_date)

    bench = benchmark_ticker.upper()
    try:
        bench_prices = _fetch_series(bench).copy()
        bench_prices.index = pd.to_datetime(bench_prices.index).tz_localize(None).normalize()
        bench_prices = bench_prices[~bench_prices.index.duplicated(keep="last")].sort_index()
        bench_prices = bench_prices[(bench_prices.index <= cutoff) & (bench_prices.index >= pd.Timestamp(start_date))]
        bench_prices = pd.to_numeric(bench_prices, errors="coerce").dropna()
        bench_returns = (bench_prices / bench_prices.shift(1) - 1.0).dropna()
        if len(bench_returns) < 30:
            raise ValueError("insufficient benchmark return history")
    except Exception:
        return {
            t.upper(): {
                "beta_long": None,
                "beta_60d": None,
                "sample_days_long": 0,
                "sample_days_60d": 0,
                "status": "unavailable",
            }
            for t in target_tickers
        }

    results = {}
    for tkr in target_tickers:
        u_tkr = tkr.upper()
        if u_tkr == bench:
            results[u_tkr] = {
                "beta_long": 1.0,
                "beta_60d": 1.0,
                "sample_days_long": len(bench_returns),
                "sample_days_60d": min(60, len(bench_returns)),
                "status": "ok",
            }
            continue

        try:
            t_prices = _fetch_series(u_tkr).copy()
            t_prices.index = pd.to_datetime(t_prices.index).tz_localize(None).normalize()
            t_prices = t_prices[~t_prices.index.duplicated(keep="last")].sort_index()
            t_prices = t_prices[(t_prices.index <= cutoff) & (t_prices.index >= pd.Timestamp(start_date))]
            t_prices = pd.to_numeric(t_prices, errors="coerce").dropna()
            t_returns = (t_prices / t_prices.shift(1) - 1.0).dropna()

            # Align on common index
            common_idx = bench_returns.index.intersection(t_returns.index)
            if len(common_idx) < 30:
                results[u_tkr] = {
                    "beta_long": None,
                    "beta_60d": None,
                    "sample_days_long": len(common_idx),
                    "sample_days_60d": min(60, len(common_idx)),
                    "status": "unavailable",
                }
                continue

            b_ret = bench_returns.loc[common_idx]
            a_ret = t_returns.loc[common_idx]

            # Long-term beta: up to 504 trading days (2 years), minimum 252 (1 year)
            var_m = np.var(b_ret, ddof=1)
            cov_im = np.cov(a_ret, b_ret)[0, 1]
            beta_long = float(cov_im / var_m) if var_m > 1e-08 else None

            # 60-day beta
            if len(common_idx) >= 60:
                b_60 = b_ret.iloc[-60:]
                a_60 = a_ret.iloc[-60:]
                var_60 = np.var(b_60, ddof=1)
                cov_60 = np.cov(a_60, b_60)[0, 1]
                beta_60d = float(cov_60 / var_60) if var_60 > 1e-8 else beta_long
            else:
                beta_60d = beta_long

            results[u_tkr] = {
                "beta_long": round(beta_long, 4) if beta_long is not None else None,
                "beta_60d": round(beta_60d, 4) if beta_60d is not None else None,
                "sample_days_long": len(common_idx),
                "sample_days_60d": min(60, len(common_idx)),
                "status": "ok" if beta_long is not None else "unavailable",
            }
        except Exception:
            results[u_tkr] = {
                "beta_long": None,
                "beta_60d": None,
                "sample_days_long": 0,
                "sample_days_60d": 0,
                "status": "unavailable",
            }

    return results


def calculate_scenario_beta_anchors(
    betas: dict[str, dict],
    scenarios: list[dict],
    cash_yield: float | None,
    benchmark_ticker: str = "SPY",
) -> dict[str, dict[str, dict]]:
    """Calculate anchor expected returns for each target in bull, base, bear scenarios using Beta:
    Anchor = R_cash + Beta * (R_benchmark - R_cash)
    If Beta or the cash yield is unavailable, anchor returns are set to None / unavailable.
    """
    anchors = {}
    bench_returns = {}
    for sc in scenarios:
        sc_name = sc.get("name", "").lower()
        r_mid = sc.get("expected_return")
        if r_mid is None and sc.get("price_low") and sc.get("price_high") and sc.get("reference_price"):
            ref = sc["reference_price"]
            r_mid = ((sc["price_low"] + sc["price_high"]) / 2.0 - ref) / ref
        bench_returns[sc_name] = r_mid if r_mid is not None else 0.0

    for tkr, b_info in betas.items():
        b_long = b_info.get("beta_long")
        b_60 = b_info.get("beta_60d")
        anchors[tkr] = {}
        if b_long is None or cash_yield is None:
            for sc_name, r_bench in bench_returns.items():
                anchors[tkr][sc_name] = {
                    "anchor_return": None,
                    "anchor_return_60d": None,
                    "bench_return": float(r_bench),
                    "beta_long": None,
                    "beta_60d": None,
                    "status": "unavailable",
                }
        else:
            b_60_val = b_60 if b_60 is not None else b_long
            for sc_name, r_bench in bench_returns.items():
                r_anchor = cash_yield + b_long * (r_bench - cash_yield)
                r_anchor_60d = cash_yield + b_60_val * (r_bench - cash_yield)
                anchors[tkr][sc_name] = {
                    "anchor_return": float(r_anchor),
                    "anchor_return_60d": float(r_anchor_60d),
                    "bench_return": float(r_bench),
                    "beta_long": float(b_long),
                    "beta_60d": float(b_60_val),
                    "status": "ok",
                }
    return anchors


