"""Scoreable earnings forecast preview for company reporting within decision horizon."""
from __future__ import annotations

from datetime import date, datetime, timedelta

from tradingagents.dataflows.date_window import is_historical
from tradingagents.dataflows.event_calendar import _earnings


def generate_scoreable_earnings_forecast(
    ticker: str,
    as_of_date: str,
    horizon_days: int = 60,
    output_language: str = "zh-CN",
) -> str | None:
    """Generate a quantifiable and scoreable earnings forecast section if the company
    has an earnings release scheduled within the evaluation horizon.
    """
    # Yahoo Finance only exposes live current-quarter (0q) consensus estimates, not
    # point-in-time historical snapshots. Omit on historical runs to prevent lookahead.
    if is_historical(as_of_date):
        return None

    ticker_u = ticker.upper()
    earnings_event = _earnings(ticker_u, as_of_date)
    if not earnings_event or not earnings_event.get("date"):
        return None

    event_date_str = earnings_event["date"]
    try:
        as_of_dt = date.fromisoformat(as_of_date)
        event_dt = date.fromisoformat(event_date_str)
    except (ValueError, TypeError):
        return None

    # Roughly 1 trading day = 1.4 calendar days
    calendar_limit = int(horizon_days * 1.5) + 5
    if not (as_of_dt < event_dt <= as_of_dt + timedelta(days=calendar_limit)):
        return None

    is_en = str(output_language or "").lower().startswith("en")
    status_str = earnings_event.get("status") or "unknown"
    fetch_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Generic ticker fallback using yfinance estimates
    try:
        import yfinance as yf

        from tradingagents.dataflows.vendors.yahoo.common import yf_retry
        canonical = ticker_u
        ee = yf_retry(lambda: yf.Ticker(canonical).earnings_estimate)
        re_est = yf_retry(lambda: yf.Ticker(canonical).revenue_estimate)

        eps_0q = ee.loc["0q", "avg"] if ee is not None and "0q" in ee.index else None
        eps_low = ee.loc["0q", "low"] if ee is not None and "0q" in ee.index else None
        eps_high = ee.loc["0q", "high"] if ee is not None and "0q" in ee.index else None

        rev_0q = re_est.loc["0q", "avg"] if re_est is not None and "0q" in re_est.index else None
        rev_low = re_est.loc["0q", "low"] if re_est is not None and "0q" in re_est.index else None
        rev_high = re_est.loc["0q", "high"] if re_est is not None and "0q" in re_est.index else None

        if eps_0q is not None and rev_0q is not None:
            if is_en:
                return f"""
### Quantifiable Earnings Preview & Scoreable Forecasts
- **Upcoming Earnings Release Date**: {event_date_str} (Status: {status_str})
- **Reporting Period**: 0q (Current Quarter)
- **Consensus and Analyst Estimate Range**:

| Metric | Street Consensus (0q) | Analyst estimate range (low–high, Yahoo) |
|:---|:---|:---|
| **Total Revenue** | ${rev_0q:,.0f} | **${rev_low:,.0f} – ${rev_high:,.0f}** |
| **Diluted EPS** | ${eps_0q:.2f} | **${eps_low:.2f} – ${eps_high:.2f}** |

_Source: Yahoo Finance analyst estimates (low/high), fetched {fetch_time}._
Post-release scoring is not automated yet; compare manually after the filing.
"""
            else:
                return f"""
### 财报前瞻与可量化预测 (Quantifiable Earnings Preview & Scoreable Forecasts)
- **下期财报公布日期**：{event_date_str} (状态：{status_str})
- **对应报告季度**：0q (当前即将公布季度)
- **一致预期与分析师预测区间**：

| 关键财务指标 | 市场一致预期 (0q) | 分析师预测区间（最低–最高，Yahoo） |
|:---|:---|:---|
| **营业总收入 (Total Revenue)** | ${rev_0q:,.0f} | **${rev_low:,.0f} – ${rev_high:,.0f}** |
| **稀释每股收益 (Diluted EPS)** | ${eps_0q:.2f} | **${eps_low:.2f} – ${eps_high:.2f}** |

_数据来源：Yahoo Finance 分析师预测（最低/最高值），获取时间 {fetch_time}。_
财报发布后的打分尚未自动化；请在文件发布后人工核对。
"""
    except Exception:
        pass

    return None
