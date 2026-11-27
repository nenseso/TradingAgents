"""Date and price validation for daily returns."""

from collections.abc import Sequence
from datetime import date
from math import isfinite


def _validate_dates(dates: Sequence[str]) -> None:
    if any(date.fromisoformat(day).isoformat() != day for day in dates):
        raise ValueError("Dates must use YYYY-MM-DD")
    if any(previous >= current for previous, current in zip(dates[:-1], dates[1:], strict=True)):
        raise ValueError("Dates must be strictly increasing")


def adjacent_session_returns(
    dates: Sequence[str], closes: Sequence[float], expected_sessions: Sequence[str],
) -> dict:
    """Measure returns only between consecutive expected sessions with prices."""
    _validate_dates(dates)
    _validate_dates(expected_sessions)
    if len(dates) != len(closes) or any(not isfinite(close) or close <= 0 for close in closes):
        raise ValueError("Each date requires one finite, positive price")
    prices = dict(zip(dates, closes, strict=True))
    if prices.keys() - set(expected_sessions):
        raise ValueError("Observed dates must belong to the expected sessions")
    pairs = [
        (current, prices[current] / prices[previous] - 1)
        for previous, current in zip(expected_sessions[:-1], expected_sessions[1:], strict=True)
        if previous in prices and current in prices
    ]
    return {
        "returns": tuple(value for _, value in pairs),
        "return_dates": tuple(day for day, _ in pairs),
        "missing_sessions": len(expected_sessions) - len(prices),
        "skipped_cross_gap_returns": max(0, len(prices) - 1) - len(pairs),
        "valid_adjacent_returns": len(pairs),
    }
