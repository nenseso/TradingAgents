"""Deterministic diagnostics for one US equity or US-listed ETF."""

from collections.abc import Sequence
from datetime import date
from math import isclose, sqrt
from statistics import stdev
from typing import TYPE_CHECKING

from tradingagents.compute.series import adjacent_session_returns

if TYPE_CHECKING:
    from tradingagents.dataflows.adjusted_series import AdjustedCloseSeries

_MIN_ANNUALIZED_RETURN_DAYS = 90
_MIN_VOLATILITY_RETURNS = 20
_CALENDAR_DAYS_PER_YEAR = 365
_TRADING_DAYS_PER_YEAR = 252
_SUSPECTED_SPLIT_DROP = -0.45


def _max_drawdown(dates: Sequence[str], closes: Sequence[float]) -> dict:
    peak = 0
    best_peak = trough = None
    depth = 0.0
    for index, close in enumerate(closes):
        if close > closes[peak]:
            peak = index
        decline = 1 - close / closes[peak]
        if decline > depth:
            depth = decline
            best_peak, trough = peak, index
    recovery = None
    if trough is not None:
        recovery = next(
            (day for day, close in zip(dates[trough + 1:], closes[trough + 1:], strict=True)
             if close >= closes[best_peak]),
            None,
        )
    return {
        "depth_pct": depth * 100,
        "peak_date": dates[best_peak] if best_peak is not None else None,
        "trough_date": dates[trough] if trough is not None else None,
        "recovered": recovery is not None,
        "recovery_date": recovery,
    }


def compute_single_asset_diagnostics(series: "AdjustedCloseSeries", expected_sessions: Sequence[str]) -> dict:
    dates, closes = series.dates, series.closes
    daily = adjacent_session_returns(dates, closes, expected_sessions)
    if len(dates) < 2:
        return {"status": "unavailable", "reason": "At least two verified adjusted closes are required."}
    notes = list(series.notes)
    ratio = closes[-1] / closes[0]
    span = (date.fromisoformat(dates[-1]) - date.fromisoformat(dates[0])).days
    annualized = volatility = None
    if span >= _MIN_ANNUALIZED_RETURN_DAYS:
        annualized = (ratio ** (_CALENDAR_DAYS_PER_YEAR / span) - 1) * 100
    else:
        notes.append(f"Annualized return requires at least {_MIN_ANNUALIZED_RETURN_DAYS} calendar days.")
    if daily["valid_adjacent_returns"] >= _MIN_VOLATILITY_RETURNS:
        volatility = stdev(daily["returns"]) * sqrt(_TRADING_DAYS_PER_YEAR) * 100
    else:
        notes.append(f"Annualized volatility requires at least {_MIN_VOLATILITY_RETURNS} adjacent-session returns.")
    for day, change in zip(daily["return_dates"], daily["returns"], strict=True):
        if change <= _SUSPECTED_SPLIT_DROP or isclose(change, _SUSPECTED_SPLIT_DROP):
            notes.append(f"{day}: {change:.2%} daily return; possible unadjusted stock split.")
    return {
        "status": "degraded" if series.degraded else "ok",
        "ticker": series.ticker,
        "price_basis": series.price_basis,
        "request_started_utc": series.request_started_utc,
        "fetched_at_utc": series.fetched_at_utc,
        "cutoff_date": series.cutoff_date,
        "coverage_from": series.coverage_from,
        "coverage_through": series.coverage_through,
        "observations": len(closes),
        "valid_adjacent_returns": daily["valid_adjacent_returns"],
        "missing_sessions": daily["missing_sessions"],
        "skipped_cross_gap_returns": daily["skipped_cross_gap_returns"],
        "latest_bar_revision": series.revision[-1],
        "total_return_pct": (ratio - 1) * 100,
        "annualized_return_pct": annualized,
        "annualized_volatility_pct": volatility,
        "max_drawdown": _max_drawdown(dates, closes),
        "notes": notes,
    }
