"""Market breadth (equal-weight vs cap-weight) with a dated, deterministic cache.

The breadth figure is only meaningful if the close it uses is named. The cache key
therefore combines the analysis date with the last completed session in the series,
and the rendered block always states that data date. Two runs for the same analysis
date read the same key and return the same numbers.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.files import replace_file

BREADTH_CACHE_VERSION = 1


def _previous_session(as_of_date: str) -> str:
    """The last completed exchange session strictly before ``as_of_date``."""
    try:
        import exchange_calendars as xcals
        import pandas as pd

        calendar = xcals.get_calendar("XNYS")
        stamp = pd.Timestamp(as_of_date)
        if calendar.is_session(stamp):
            return calendar.previous_session(stamp).strftime("%Y-%m-%d")
        return calendar.date_to_session(stamp, direction="previous").strftime("%Y-%m-%d")
    except Exception:
        current = date.fromisoformat(as_of_date) - timedelta(days=1)
        while current.weekday() >= 5:
            current -= timedelta(days=1)
        return current.isoformat()


def _cache_path(eq_ticker: str, cap_ticker: str, as_of_date: str, data_date: str) -> Path:
    cfg = get_config()
    folder = Path(cfg.get("data_cache_dir") or (Path.home() / ".tradingagents" / "cache")) / "breadth"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{eq_ticker}_{cap_ticker}_{as_of_date}_{data_date}.json"


def _closes(symbol: str, data_date: str):
    from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv

    frame = load_ohlcv(symbol, data_date)
    if frame is None or frame.empty or "Close" not in frame.columns:
        return {}
    closes = {}
    for row in frame.itertuples(index=False):
        stamp = getattr(row, "Date", None)
        if stamp is None:
            continue
        key = stamp.strftime("%Y-%m-%d") if hasattr(stamp, "strftime") else str(stamp)[:10]
        value = getattr(row, "Close", None)
        if key <= data_date and value is not None and value == value and value > 0:
            closes[key] = float(value)
    return closes


def get_market_breadth(ticker: str, as_of_date: str) -> dict | None:
    """Breadth snapshot for ``ticker`` as of the last completed session before as_of."""
    ticker_upper = ticker.upper()
    eq_ticker = "QQEW" if ticker_upper == "QQQ" else ("RSP" if ticker_upper == "SPY" else "QQEW")
    cap_ticker = ticker_upper if ticker_upper in ("QQQ", "SPY") else "QQQ"
    data_date = _previous_session(as_of_date)

    try:
        path = _cache_path(eq_ticker, cap_ticker, as_of_date, data_date)
    except (PermissionError, OSError):
        path = Path.cwd() / ".cache" / "breadth" / f"{eq_ticker}_{cap_ticker}_{as_of_date}_{data_date}.json"

    if path.is_file():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if cached.get("version") == BREADTH_CACHE_VERSION:
                return cached
        except Exception:
            pass

    eq_closes = _closes(eq_ticker, data_date)
    cap_closes = _closes(cap_ticker, data_date)
    dates = sorted(set(eq_closes) & set(cap_closes))
    if len(dates) < 20:
        return None
    dates = dates[-150:]
    eq_values = [eq_closes[day] for day in dates]
    cap_values = [cap_closes[day] for day in dates]
    ratios = [eq / cap for eq, cap in zip(eq_values, cap_values, strict=False) if cap]
    if len(ratios) < 20:
        return None
    sma20 = sum(ratios[-20:]) / 20.0
    window = min(60, len(ratios))
    eq_ret = eq_values[-1] / eq_values[-window] - 1.0
    cap_ret = cap_values[-1] / cap_values[-window] - 1.0

    result = {
        "version": BREADTH_CACHE_VERSION,
        "as_of_date": as_of_date,
        "data_date": data_date,
        "eq_ticker": eq_ticker,
        "cap_ticker": cap_ticker,
        "ratio": ratios[-1],
        "ratio_sma20": sma20,
        "eq_return_60d": eq_ret,
        "cap_return_60d": cap_ret,
        "divergence": eq_ret - cap_ret,
        "window_sessions": window,
        "source": "Yahoo Finance adjusted daily close via load_ohlcv",
        "cache_key": path.stem,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        replace_file(path, lambda temp: Path(temp).write_text(json.dumps(result), encoding="utf-8"))
    except Exception:
        pass
    return result


def render_market_breadth(data: dict) -> str:
    eq, cap = data["eq_ticker"], data["cap_ticker"]
    trend = (
        "Outperforming cap-weighted (Broad-based participation / 普涨行情)"
        if data["ratio"] >= data["ratio_sma20"]
        else "Underperforming cap-weighted (Mega-cap concentration / 少数权重股拉动)"
    )
    return (
        f"### Market Breadth Indicator: {eq} (Equal Weight) vs {cap} (Cap Weight)\n"
        f"- **Data as of**: {data['data_date']} (last completed session before {data['as_of_date']}; "
        f"cache key {data['cache_key']})\n"
        f"- **Current Relative Strength ({eq}/{cap})**: {data['ratio']:.4f}\n"
        f"- **20-Day Ratio SMA**: {data['ratio_sma20']:.4f}\n"
        f"- **Breadth Status**: {trend}\n"
        f"- **Trailing {data['window_sessions']}-Session Return**: {eq} {data['eq_return_60d']:+.2%}, "
        f"{cap} {data['cap_return_60d']:+.2%}\n"
        f"- **Divergence**: {data['divergence']:+.2%} "
        f"({'Equal-weight lagging (narrow rally)' if data['divergence'] < 0 else 'Equal-weight leading (broad rally)'})"
    )
