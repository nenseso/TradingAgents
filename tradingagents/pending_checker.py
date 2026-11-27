"""Pending orders evaluation and execution checking engine.

Allows checking whether conditional/pending orders meet quantitative data thresholds
using the latest market data, without re-running the heavy LLM analysis flow.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from tradingagents.dataflows.date_window import get_current_date
from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv

logger = logging.getLogger(__name__)


def compute_indicator_value(df: pd.DataFrame, indicator: str) -> float | None:
    """Compute indicator value from daily OHLCV dataframe.

    Supported indicators:
    - Close / Price
    - SMA10, SMA20, SMA50, SMA200
    - EMA10, EMA20, EMA50
    - Close_vs_SMA50 (Close - SMA50)
    - Close_vs_SMA200 (Close - SMA200)
    - RSI / RSI14
    - MACD_hist / MACD
    - Return_5d, Return_20d
    """
    if df is None or df.empty or "Close" not in df.columns:
        return None

    closes = pd.to_numeric(df["Close"], errors="coerce").dropna()
    if closes.empty:
        return None

    ind_lower = indicator.strip().lower()
    last_close = float(closes.iloc[-1])

    if ind_lower in ("close", "price", "收盘价", "当前价"):
        return last_close

    if ind_lower in ("sma10", "ma10"):
        return float(closes.rolling(10).mean().iloc[-1]) if len(closes) >= 10 else None
    if ind_lower in ("sma20", "ma20"):
        return float(closes.rolling(20).mean().iloc[-1]) if len(closes) >= 20 else None
    if ind_lower in ("sma50", "ma50", "50sma", "50日均线"):
        return float(closes.rolling(50).mean().iloc[-1]) if len(closes) >= 50 else None
    if ind_lower in ("sma200", "ma200", "200sma", "200日均线"):
        return float(closes.rolling(200).mean().iloc[-1]) if len(closes) >= 200 else None

    if ind_lower in ("ema10", "10ema", "10日ema"):
        return float(closes.ewm(span=10, adjust=False).mean().iloc[-1]) if len(closes) >= 10 else None
    if ind_lower in ("ema20", "20ema"):
        return float(closes.ewm(span=20, adjust=False).mean().iloc[-1]) if len(closes) >= 20 else None

    if ind_lower in ("close_vs_sma50", "price_above_sma50"):
        if len(closes) >= 50:
            sma50 = float(closes.rolling(50).mean().iloc[-1])
            return last_close - sma50
        return None

    if ind_lower in ("close_vs_sma200", "price_above_sma200"):
        if len(closes) >= 200:
            sma200 = float(closes.rolling(200).mean().iloc[-1])
            return last_close - sma200
        return None

    if ind_lower in ("rsi", "rsi14", "14rsi"):
        if len(closes) < 15:
            return None
        delta = closes.diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / (loss + 1e-9)
        rsi = 100 - (100 / (1 + rs))
        return float(rsi.iloc[-1])

    if ind_lower in ("macd_hist", "macd_histogram", "macd柱", "macd"):
        if len(closes) < 35:
            return None
        ema12 = closes.ewm(span=12, adjust=False).mean()
        ema26 = closes.ewm(span=26, adjust=False).mean()
        macd_line = ema12 - ema26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        hist = macd_line - signal_line
        return float(hist.iloc[-1])

    if ind_lower in ("return_5d", "pct_change_5d"):
        return float((last_close / closes.iloc[-5] - 1.0) * 100.0) if len(closes) >= 6 else None
    if ind_lower in ("return_20d", "pct_change_20d"):
        return float((last_close / closes.iloc[-20] - 1.0) * 100.0) if len(closes) >= 21 else None

    # Fallback to general substring match
    if "sma50" in ind_lower or "50" in ind_lower:
        return float(closes.rolling(50).mean().iloc[-1]) if len(closes) >= 50 else None
    if "sma200" in ind_lower or "200" in ind_lower:
        return float(closes.rolling(200).mean().iloc[-1]) if len(closes) >= 200 else None

    return last_close


def evaluate_single_condition(actual_val: float | None, op: str, threshold: float) -> bool:
    """Evaluate whether actual value meets comparison operator threshold."""
    if actual_val is None:
        return False
    op_clean = op.strip()
    if op_clean in (">=", "=>"):
        return actual_val >= threshold - 1e-6
    if op_clean in ("<=", "=<"):
        return actual_val <= threshold + 1e-6
    if op_clean == ">":
        return actual_val > threshold
    if op_clean == "<":
        return actual_val < threshold
    if op_clean in ("==", "="):
        return abs(actual_val - threshold) < 1e-4
    return False


def find_latest_pending_orders_file(base_dir: Path | None = None, as_of_date: str | None = None) -> Path | None:
    """Search for the most recent pending_orders.json file."""
    candidates = []
    roots = [
        base_dir if base_dir else Path.cwd(),
        Path.cwd() / "results",
        Path.home() / ".tradingagents" / "logs",
    ]

    for root in roots:
        if not root.exists():
            continue
        for p in root.glob("**/pending_orders.json"):
            if as_of_date and as_of_date in str(p):
                candidates.append((p.stat().st_mtime + 1000000, p))
            else:
                candidates.append((p.stat().st_mtime, p))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def check_pending_orders(
    as_of_date: str | None = None,
    orders_file: Path | None = None,
    output_language: str = "zh-CN",
    print_output: bool = True,
) -> dict[str, Any]:
    """Check whether pending orders in latest comparison run meet execution conditions.

    Returns structured verification results dictionary without running LLMs.
    """
    is_en = str(output_language).lower().startswith("en")
    trade_date = as_of_date or get_current_date()

    target_file = orders_file
    if not target_file:
        target_file = find_latest_pending_orders_file(as_of_date=trade_date)

    if not target_file or not target_file.is_file():
        msg = f"No pending orders file found for date {trade_date}." if is_en else f"未找到针对日期 {trade_date} 的条件单文件 (pending_orders.json)。"
        if print_output:
            print(f"[Warning] {msg}")
        return {"status": "error", "message": msg, "orders": []}

    try:
        data = json.loads(target_file.read_text(encoding="utf-8"))
    except Exception as exc:
        msg = f"Failed to parse {target_file}: {exc}"
        if print_output:
            print(f"[Error] {msg}")
        return {"status": "error", "message": msg, "orders": []}

    orders = data.get("orders", [])
    if not orders and isinstance(data, list):
        orders = data

    results = []
    # Track executed orders for mutex evaluation
    executed_tickers = set()

    # Sort by priority ascending (1 is highest priority)
    orders = sorted(orders, key=lambda o: int(o.get("priority", 999)))

    for ord_obj in orders:
        tkr = ord_obj.get("ticker", "").upper()
        action = ord_obj.get("action", "PENDING BUY").upper()
        shares = float(ord_obj.get("shares", 1.0))
        priority = int(ord_obj.get("priority", 1))
        earliest_date = ord_obj.get("earliest_execution_date") or ord_obj.get("earliest_date")
        mutex_rule = ord_obj.get("mutex_rule") or ord_obj.get("mutex_condition") or "无"
        conditions = ord_obj.get("conditions", [])

        # 1. Mutex Check: If an earlier higher-priority order in mutex relationship was satisfied
        mutex_cancelled = False
        if executed_tickers:
            for ex_tkr in executed_tickers:
                if ex_tkr in mutex_rule or "成交" in mutex_rule or "filled" in mutex_rule.lower():
                    mutex_cancelled = True
                    break

        # 2. Date Check
        date_met = True
        date_msg = "已达最早执行日" if not is_en else "Earliest execution date reached"
        if earliest_date and earliest_date not in ("待定", "none", "null"):
            try:
                curr_dt = datetime.strptime(trade_date, "%Y-%m-%d").date()
                earliest_dt = datetime.strptime(earliest_date, "%Y-%m-%d").date()
                if curr_dt < earliest_dt:
                    date_met = False
                    days_left = (earliest_dt - curr_dt).days
                    date_msg = (
                        f"未满足：当前日期 {trade_date} 尚未到达最早执行日 {earliest_date} (还剩 {days_left} 天)"
                        if not is_en
                        else f"Not met: Current date {trade_date} has not reached earliest date {earliest_date} ({days_left} days left)"
                    )
                else:
                    date_msg = f"满足：已到达最早执行日 ({earliest_date})" if not is_en else f"Met: Reached earliest date ({earliest_date})"
            except Exception:
                date_msg = f"日期校验跳过 ({earliest_date})"

        # 3. Indicator Conditions Check
        cond_results = []
        all_indicators_met = True

        # Fetch market data
        df = None
        try:
            df = load_ohlcv(tkr, trade_date)
            if df is not None and not df.empty and "Date" in df.columns:
                df = df[df["Date"].astype(str).str[:10] <= trade_date]
        except Exception as exc:
            logger.warning("Could not load market data for %s: %s", tkr, exc)

        for cond in conditions:
            ind_name = cond.get("indicator", "Close")
            op = cond.get("operator", ">=")
            thresh = float(cond.get("threshold", 0.0))
            desc = cond.get("description") or f"{ind_name} {op} {thresh}"

            actual = compute_indicator_value(df, ind_name) if df is not None else None
            is_met = evaluate_single_condition(actual, op, thresh) if actual is not None else False
            if not is_met:
                all_indicators_met = False

            act_str = f"{actual:.2f}" if actual is not None else "数据缺失"
            cond_results.append({
                "indicator": ind_name,
                "operator": op,
                "threshold": thresh,
                "actual_value": actual,
                "description": desc,
                "is_met": is_met,
                "status_str": "满足" if is_met else "不满足",
                "detail": f"当前值: {act_str} vs 目标: {op} {thresh:.2f}",
            })

        # Overall Status
        can_execute = (not mutex_cancelled) and date_met and all_indicators_met and len(conditions) > 0
        if can_execute and "BUY" in action:
            executed_tickers.add(tkr)

        if mutex_cancelled:
            verdict = "已失效 (互斥规则生效)" if not is_en else "Cancelled (Mutex Rule Triggered)"
        elif not date_met:
            verdict = "未满足 (未到执行日)" if not is_en else "Not Met (Earliest Date Not Reached)"
        elif all_indicators_met and len(conditions) > 0:
            verdict = "全部满足 (建议触发执行)" if not is_en else "Fully Satisfied (Trigger Buy)"
        else:
            verdict = "不满足 (维持观望等待)" if not is_en else "Not Met (Continue Waiting)"

        results.append({
            "ticker": tkr,
            "action": action,
            "shares": shares,
            "priority": priority,
            "earliest_execution_date": earliest_date,
            "date_check": {"met": date_met, "message": date_msg},
            "mutex_rule": mutex_rule,
            "mutex_cancelled": mutex_cancelled,
            "conditions": cond_results,
            "all_indicators_met": all_indicators_met,
            "can_execute": can_execute,
            "verdict": verdict,
        })

    report_data = {
        "status": "success",
        "as_of_date": trade_date,
        "source_file": str(target_file),
        "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "orders": results,
    }

    if print_output:
        _print_verification_report(report_data, output_language=output_language)

    return report_data


def _print_verification_report(data: dict[str, Any], output_language: str = "zh-CN"):
    """Format and print verification report to console."""
    is_en = str(output_language).lower().startswith("en")
    print("\n" + "=" * 80)
    if is_en:
        print(f"  PENDING CONDITIONAL ORDERS VERIFICATION REPORT (As of {data['as_of_date']})")
        print(f"  Source: {data['source_file']}")
        print(f"  Checked at: {data['checked_at']}")
    else:
        print(f"  条件单触发检验报告 (校验基准日期: {data['as_of_date']})")
        print(f"  数据源: {data['source_file']}")
        print(f"  检验时间: {data['checked_at']}")
    print("=" * 80 + "\n")

    for ord_res in data["orders"]:
        tkr = ord_res["ticker"]
        act = ord_res["action"]
        sh = ord_res["shares"]
        prio = ord_res["priority"]
        verdict = ord_res["verdict"]

        title = f"标的: {tkr} | 动作: {act} {sh:g} 股 | 优先级: {prio} | 判定: {verdict}"
        print("-" * len(title))
        print(title)
        print("-" * len(title))
        print(f"  • 最早执行日期: {ord_res['earliest_execution_date']} -> {ord_res['date_check']['message']}")
        print(f"  • 互斥与失效规则: {ord_res['mutex_rule']}")

        if ord_res.get("mutex_cancelled"):
            print("  ⚠️  该条件单已因高优先级标的触发而互斥失效！")

        print("  • 具体量化指标检验:")
        for idx, c in enumerate(ord_res["conditions"], 1):
            flag = "✓ [满足]" if c["is_met"] else "✗ [不满足]"
            print(f"    [{idx}] {flag} {c['description']} | ({c['detail']})")

        print(f"  • 最终结论: {verdict}\n")
    print("=" * 80 + "\n")
