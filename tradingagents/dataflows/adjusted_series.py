"""A Yahoo-only, split- and dividend-adjusted daily series for diagnostics."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.files import replace_file
from tradingagents.dataflows.session_cutoff import (
    CutoffDecision,
    is_same_day_bar_acceptable,
    is_supported_xnys_instrument,
    resolve_xnys_cutoff,
    utc_now,
    xnys_calendar,
)
from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.dataflows.vendors.yahoo.ohlcv import (
    _normalize_dates,
    completed_daily_rows,
    download_daily_bars,
    has_complete_daily_close,
)

PRICE_BASIS = "split_dividend_adjusted"
_SCHEMA_VERSION = 1
_WINDOW_DAYS = 365
_VINTAGE_NOTE = (
    "Yahoo prices include split and dividend adjustments as of retrieval. Subsequent revisions "
    "are possible, including retroactive revisions to historical bars."
)


@dataclass(frozen=True, slots=True)
class AdjustedCloseSeries:
    ticker: str
    dates: tuple[str, ...]
    closes: tuple[float, ...]
    expected_sessions: tuple[str, ...]
    price_basis: str
    request_started_utc: str
    fetched_at_utc: str
    cutoff_date: str
    coverage_from: str
    coverage_through: str
    missing_sessions: int
    revision: tuple[str, ...]
    notes: tuple[str, ...]
    degraded: bool


def _timestamps(payload: dict) -> tuple[datetime, datetime]:
    started = datetime.fromisoformat(payload["request_started_utc"])
    fetched = datetime.fromisoformat(payload["fetched_at_utc"])
    if started.utcoffset() != timedelta(0) or fetched.utcoffset() != timedelta(0) or fetched < started:
        raise ValueError("Invalid retrieval timestamps")
    return started, fetched


def _series_from_payload(payload: dict, sessions: tuple[str, ...]) -> AdjustedCloseSeries:
    _timestamps(payload)
    rows = payload["bars"]
    if not isinstance(rows, list) or not rows:
        raise ValueError("No valid adjusted closing prices")
    dates = tuple(row["date"] for row in rows)
    closes = tuple(float(row["close"]) for row in rows)
    if any(previous >= current for previous, current in zip(dates[:-1], dates[1:], strict=True)):
        raise ValueError("Adjusted bars contain duplicate or out-of-order dates")
    if set(dates).difference(sessions):
        raise ValueError("Adjusted bars outside the expected XNYS sessions")
    if any(not math.isfinite(close) or close <= 0 for close in closes):
        raise ValueError("Adjusted close must be finite and positive")
    cutoff_date = sessions[-1]
    missing = len(sessions) - len(dates)
    degraded = dates[-1] < cutoff_date
    notes = [_VINTAGE_NOTE]
    if degraded:
        notes.append(f"No verified close for {cutoff_date}. Using bars through {dates[-1]}.")
    return AdjustedCloseSeries(
        ticker=payload["ticker"], dates=dates, closes=closes, expected_sessions=sessions,
        price_basis=PRICE_BASIS, request_started_utc=payload["request_started_utc"],
        fetched_at_utc=payload["fetched_at_utc"], cutoff_date=cutoff_date,
        coverage_from=dates[0], coverage_through=dates[-1], missing_sessions=missing,
        revision=("final",) * (len(dates) - 1) + ("provisional",), notes=tuple(notes),
        degraded=degraded,
    )


def _read_cache(path: Path, ticker: str, sessions: tuple[str, ...], cutoff: CutoffDecision) -> AdjustedCloseSeries | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload["schema_version"] != _SCHEMA_VERSION or payload["ticker"] != ticker
            or payload["price_basis"] != PRICE_BASIS or payload["vendor"] != "yahoo"
            or payload["cutoff_date"] != sessions[-1] or payload.get("source_ok") is not True
        ):
            return None
        series = _series_from_payload(payload, sessions)
        if series.degraded:
            return None
        if cutoff.expected_completed_session == cutoff.ny_date and not is_same_day_bar_acceptable(
            cutoff, request_started_utc=datetime.fromisoformat(series.request_started_utc),
        ):
            return None
        return series
    except (OSError, AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None


def load_adjusted_series(
    ticker: str, as_of_date: str, *, now_utc: datetime | None = None, asset_type: str = "stock",
) -> AdjustedCloseSeries:
    supported, reason = is_supported_xnys_instrument(ticker, asset_type)
    if not supported:
        raise ValueError(reason)
    canonical = normalize_symbol(ticker)
    cutoff = resolve_xnys_cutoff(as_of_date, now_utc)
    if not cutoff.calendar_available:
        raise ValueError(cutoff.degradation_reason)
    expected = date.fromisoformat(cutoff.expected_completed_session)
    start = (expected - timedelta(days=_WINDOW_DAYS)).isoformat()
    sessions = tuple(day.date().isoformat() for day in xnys_calendar().sessions_in_range(start, expected))
    path = Path(get_config()["data_cache_dir"]) / f"{canonical}-YFin-adj-v{_SCHEMA_VERSION}.json"
    cached = _read_cache(path, canonical, sessions, cutoff)
    if cached is not None:
        return cached

    frame, started = download_daily_bars(
        yf.Ticker(canonical), start, (expected + timedelta(days=1)).isoformat(), auto_adjust=True,
    )
    fetched = utc_now()
    if frame is None or frame.empty or not {"Date", "Close"} <= set(frame):
        raise NoMarketDataError(ticker, canonical, "no adjusted daily price rows")
    frame["Date"] = _normalize_dates(frame["Date"])
    if frame["Date"].isna().any() or not frame["Date"].is_monotonic_increasing or frame["Date"].duplicated().any():
        raise ValueError("Adjusted bars contain invalid, duplicate or out-of-order dates")

    frame = completed_daily_rows(frame, cutoff, started)
    frame = frame.loc[frame["Date"] >= pd.Timestamp(start)].dropna(subset=["Close"])
    if frame.empty:
        raise NoMarketDataError(ticker, canonical, "no verified adjusted closing prices before the cutoff")
    payload = {
        "schema_version": _SCHEMA_VERSION, "ticker": canonical, "price_basis": PRICE_BASIS,
        "vendor": "yahoo", "request_started_utc": started.isoformat(), "fetched_at_utc": fetched.isoformat(),
        "cutoff_date": expected.isoformat(), "source_ok": has_complete_daily_close(frame, expected.isoformat()),
        "bars": [{"date": day.date().isoformat(), "close": float(close)}
                 for day, close in frame[["Date", "Close"]].itertuples(index=False, name=None)],
    }
    series = _series_from_payload(payload, sessions)
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_file(path, lambda temp: Path(temp).write_text(json.dumps(payload, allow_nan=False), encoding="utf-8"))
    return series
