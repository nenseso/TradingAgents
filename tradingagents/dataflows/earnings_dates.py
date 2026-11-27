"""Sanity checks against exchange holidays and same-quarter announcement history."""

from __future__ import annotations

import statistics
from datetime import date, timedelta


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(weekday - first.weekday()) % 7 + (n - 1) * 7)


def _observed(day: date) -> date:
    return (
        day - timedelta(days=1)
        if day.weekday() == 5
        else day + timedelta(days=1)
        if day.weekday() == 6
        else day
    )


def _easter(year: int) -> date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    _, g = (b + 8) // 25, (b - (b + 8) // 25 + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    offset = (32 + 2 * e + 2 * i - h - k) % 7
    month_adjustment = (a + 11 * h + 22 * offset) // 451
    return date(
        year,
        (h + offset - 7 * month_adjustment + 114) // 31,
        (h + offset - 7 * month_adjustment + 114) % 31 + 1,
    )


def us_exchange_holidays(year: int) -> set[date]:
    # Scheduled full-day NYSE/Nasdaq holidays. Exceptional closures may be supplied in config.
    memorial = date(year, 5, 31)
    while memorial.weekday() != 0:
        memorial -= timedelta(days=1)
    days = {
        _observed(date(year, 1, 1)),
        _nth_weekday(year, 1, 0, 3),
        _nth_weekday(year, 2, 0, 3),
        _easter(year) - timedelta(days=2),
        memorial,
        _observed(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 11, 3, 4),
        _observed(date(year, 12, 25)),
    }
    if year >= 2022:
        days.add(_observed(date(year, 6, 19)))
    return days


def check_earnings_date(
    candidate: str, same_quarter_history: list[str], extra_holidays: list[str] | None = None
) -> dict:
    stamp = date.fromisoformat(candidate)
    reasons = []
    if stamp.weekday() >= 5:
        reasons.append("estimated earnings date falls on a weekend")
    holidays = us_exchange_holidays(stamp.year) | us_exchange_holidays(stamp.year + 1)
    holidays |= {date.fromisoformat(day) for day in extra_holidays or []}
    if stamp in holidays:
        reasons.append("estimated earnings date falls on an exchange holiday")
    if stamp.month == 12 and stamp.day == 24:
        reasons.append("estimated earnings date falls on Christmas Eve (half-day session / holiday eve)")
    elif stamp.month == 12 and stamp.day == 25:
        reasons.append("estimated earnings date falls on Christmas Day")
    dates = []
    for value in sorted(set(same_quarter_history)):
        try:
            past = date.fromisoformat(value)
        except (ValueError, TypeError):
            continue
        if past < stamp:
            # Preserve seasonal month/day, including announcements straddling a year boundary.
            aligned = date(
                stamp.year, past.month, min(past.day, 28) if past.month == 2 else past.day
            )
            options = [
                aligned,
                aligned.replace(year=stamp.year - 1),
                aligned.replace(year=stamp.year + 1),
            ]
            dates.append(min(options, key=lambda item: abs((item - stamp).days)))
    expected = None
    if len(dates) >= 4:
        aligned = dates[-4:]
        expected = date.fromordinal(round(statistics.median(day.toordinal() for day in aligned)))
        deviation = abs((stamp - expected).days)
        if deviation >= 5:
            reasons.append(
                f"deviates by {deviation} days from four same-quarter releases (seasonal center {expected})"
            )
    return {
        "status": "suspicious" if reasons else "estimated",
        "reasons": reasons,
        "seasonal_expected_date": expected.isoformat() if expected else None,
        "history_count": len(dates),
    }
