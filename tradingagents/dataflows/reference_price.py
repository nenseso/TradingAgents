"""One reference price per run: the last fully completed session's close.

Every module that needs a price (technicals, portfolio valuation, research, trader,
risk, PM) resolves it here. An in-progress session's price is retained only as a
labelled reference and never enters a calculation. When the last completed session
is missing from the primary series, a second vendor is asked before falling back to
an older close; the fallback is recorded so the report can flag it.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta

import pandas as pd

from tradingagents.dataflows.date_window import get_current_date
from tradingagents.dataflows.session_cutoff import (
    NEW_YORK,
    CutoffDecision,
    as_utc,
    is_same_day_bar_acceptable,
    is_supported_xnys_instrument,
    resolve_xnys_cutoff,
    utc_now,
)
from tradingagents.dataflows.symbols import normalize_symbol

_CACHE: dict[tuple[str, str, str, str], ReferencePrice] = {}


@dataclass
class ReferencePrice:
    ticker: str
    price: float | None
    price_date: str | None
    session_status: str
    source: str
    expected_session: str | None = None
    intraday_price: float | None = None
    intraday_date: str | None = None
    degraded: bool = False
    degradation_note: str | None = None
    cross_check: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


def clear_reference_cache() -> None:
    _CACHE.clear()


def market_session_state(now: datetime | None = None) -> dict:
    """US equity session state in New York time (regular/pre/post/closed)."""
    moment = as_utc(now) if now is not None else utc_now()
    ny_time = moment.astimezone(NEW_YORK)
    cutoff = resolve_xnys_cutoff(ny_time.date().isoformat(), moment)
    return {
        "state": cutoff.session_state,
        "is_open": cutoff.session_state == "regular",
        "is_session_day": cutoff.is_session_day,
        "et_time": ny_time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "session_date": cutoff.ny_date,
    }


def _exchange_sessions(as_of_date: str) -> list[str]:
    try:
        import exchange_calendars as xcals

        calendar = xcals.get_calendar("XNYS")
        end = pd.Timestamp(as_of_date)
        start = end - pd.Timedelta(days=14)
        sessions = calendar.sessions_in_range(start.normalize(), end.normalize())
        return [stamp.strftime("%Y-%m-%d") for stamp in sessions]
    except Exception:
        days, current = [], date.fromisoformat(as_of_date)
        while len(days) < 12:
            if current.weekday() < 5:
                days.append(current.isoformat())
            current -= timedelta(days=1)
        return list(reversed(days))


def _series(ticker: str, as_of_date: str, *, cutoff: CutoffDecision | None = None) -> pd.DataFrame:
    from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv

    options = {"cutoff": cutoff} if cutoff is not None else {}
    frame = load_ohlcv(ticker, as_of_date, fill_gaps=False, **options)
    if frame is None or frame.empty or "Close" not in frame.columns:
        return pd.DataFrame(columns=["Date", "Close", "Volume"])
    frame = frame.copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["Date"])
    frame = frame[frame["Date"] <= pd.to_datetime(as_of_date)].sort_values("Date")
    return frame


def _close_on(frame: pd.DataFrame, day: str) -> float | None:
    if frame.empty:
        return None
    match = frame[frame["Date"] == pd.to_datetime(day)]
    if match.empty:
        return None
    value = match.iloc[-1].get("Close")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _alpha_vantage_close(ticker: str, day: str) -> tuple[float | None, str | None]:
    """Second-vendor daily close, preferring the adjusted field if provided."""
    try:
        import io

        from tradingagents.dataflows.vendors.alpha_vantage.stock import get_stock

        csv_text = get_stock(
            normalize_symbol(ticker),
            (date.fromisoformat(day) - timedelta(days=6)).isoformat(),
            (date.fromisoformat(day) + timedelta(days=1)).isoformat(),
        )
        if not csv_text or "timestamp" not in csv_text.lower():
            return None, "alpha_vantage returned no rows"
        frame = pd.read_csv(io.StringIO(csv_text))
        frame.columns = [str(column).strip().lower() for column in frame.columns]
        if "timestamp" not in frame.columns:
            return None, "alpha_vantage schema unexpected"
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce").dt.strftime("%Y-%m-%d")
        from tradingagents.dataflows.vendors.yahoo.ohlcv import has_complete_daily_close

        frame["Date"] = pd.to_datetime(frame["timestamp"], errors="coerce")
        if not has_complete_daily_close(frame.rename(columns={"close": "Close"}), day):
            return None, f"alpha_vantage has no bar for {day}"
        column = "adjusted_close" if "adjusted_close" in frame.columns else "close"
        value = float(frame.loc[frame["timestamp"] == day, column].iloc[0])
        if not math.isfinite(value) or value <= 0:
            return None, "alpha_vantage close invalid"
        source = "Alpha Vantage adjusted daily close" if column == "adjusted_close" else "Alpha Vantage raw daily close"
        return value, source
    except Exception as exc:
        return None, f"alpha_vantage unavailable ({type(exc).__name__})"


def _fresh_yahoo_close(ticker: str, day: str) -> tuple[float | None, str | None]:
    """Bypass the on-disk cache once, in case it kept an earlier NaN bar."""
    try:
        import yfinance as yf

        frame = yf.Ticker(normalize_symbol(ticker)).history(
            start=(date.fromisoformat(day) - timedelta(days=6)).isoformat(),
            end=(date.fromisoformat(day) + timedelta(days=1)).isoformat(),
            auto_adjust=False,
            actions=False,
        )
        if frame is None or frame.empty or "Close" not in frame:
            return None, "fresh yahoo fetch empty"
        frame = frame.reset_index()
        frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce").dt.tz_localize(None).dt.normalize()
        frame = frame[frame["Date"] == pd.to_datetime(day)]
        if frame.empty:
            return None, f"fresh yahoo has no bar for {day}"
        from tradingagents.dataflows.vendors.yahoo.ohlcv import has_complete_daily_close

        if not has_complete_daily_close(frame, day):
            return None, "fresh yahoo close incomplete or invalid"
        return _close_on(frame, day), None
    except Exception as exc:
        return None, f"fresh yahoo unavailable ({type(exc).__name__})"


def _legacy_session(as_of_date: str, now_utc: datetime | None) -> tuple[str, str, str]:
    """Keep the pre-existing reference policy outside the US-equity rollout."""
    status = market_session_state(now_utc) if now_utc is not None else market_session_state()
    sessions = _exchange_sessions(as_of_date)
    expected = sessions[-1] if sessions else as_of_date
    if as_of_date < get_current_date() or (
        status["state"] == "regular" and expected == as_of_date == status["session_date"]
    ):
        earlier = [session for session in sessions if session < as_of_date]
        expected = earlier[-1] if earlier else expected
    return expected, status["state"], status["session_date"]


def _dated_source(frame: pd.DataFrame, day: str) -> str:
    source = frame.attrs.get("close_sources", {}).get(day)
    return source if isinstance(source, str) else "Daily close (source and price basis unrecorded)"


def get_reference_price(
    ticker: str, as_of_date: str, *, now_utc: datetime | None = None,
) -> ReferencePrice:
    """Resolve a completed close and the provenance of the actual selected bar."""
    from tradingagents.dataflows.vendors.yahoo.ohlcv import YAHOO_UNADJUSTED_CLOSE

    supported, _ = is_supported_xnys_instrument(ticker)
    cutoff = resolve_xnys_cutoff(as_of_date, now_utc) if supported else None
    if cutoff is not None:
        expected, session, ny_date = cutoff.expected_completed_session, cutoff.session_state, cutoff.ny_date
    else:
        expected, session, ny_date = _legacy_session(as_of_date, now_utc)
    key = (ticker.upper(), str(as_of_date), expected, session)
    if key in _CACHE:
        return _CACHE[key]

    check_today = cutoff is not None and expected == ny_date
    try:
        frame = _series(ticker, expected, cutoff=cutoff) if check_today else _series(ticker, as_of_date)
    except Exception:
        frame = pd.DataFrame(columns=["Date", "Close"])
    intraday = _close_on(frame, ny_date) if session == "regular" and as_of_date == ny_date else None

    price = _close_on(frame, expected)
    price_date = expected if price is not None else None
    source = _dated_source(frame, expected) if price is not None else "Unavailable"
    note = cutoff.degradation_reason if cutoff is not None else None
    cross_check = None

    if price is None:
        valid = frame[frame["Date"] < pd.Timestamp(expected)]
        closes = pd.to_numeric(valid["Close"], errors="coerce")
        valid = valid[(closes > 0) & closes.map(math.isfinite)]
        earlier = valid.iloc[-1] if not valid.empty else None
        for fetch, vendor_source in (
            (_alpha_vantage_close, "Alpha Vantage daily close"),
            (_fresh_yahoo_close, f"{YAHOO_UNADJUSTED_CLOSE} (fresh request)"),
        ):
            started = utc_now()
            candidate, detail = fetch(ticker, expected)
            if candidate is None or not math.isfinite(candidate) or candidate <= 0:
                continue
            if check_today and not is_same_day_bar_acceptable(cutoff, request_started_utc=started):
                continue
            if earlier is not None and abs(candidate / float(earlier["Close"]) - 1) > 0.25:
                continue
            price, price_date, source = candidate, expected, detail or vendor_source
            method = "cross-vendor" if fetch is _alpha_vantage_close else "fresh Yahoo"
            cross_check = f"{expected} close recovered via {method} ({candidate:.2f})"
            break
        if price is None and earlier is not None:
            price, price_date = float(earlier["Close"]), earlier["Date"].date().isoformat()
            source = f"Fallback earlier completed close — {_dated_source(frame, price_date)}"
            fallback_note = f"数据降级：参考价为 {price_date} 收盘价（{expected} 无有效收盘价，已尝试补价）"
            note = f"{fallback_note} {note}" if note else fallback_note

    result = ReferencePrice(
        ticker=ticker.upper(), price=price, price_date=price_date,
        session_status=session, source=source, expected_session=expected,
        intraday_price=intraday, intraday_date=ny_date if intraday is not None else None,
        degraded=note is not None, degradation_note=note, cross_check=cross_check,
    )
    # Let a subsequent live run retry after an unpublished close. Historical
    # reference prices and today's accepted close can be reused within a process.
    if price is not None and (not check_today or price_date == expected):
        _CACHE[key] = result
    return result


def render_reference_block(ref: ReferencePrice) -> str:
    lines = [
        f"- Reference price (unified, last completed close): "
        f"{'$' + format(ref.price, ',.2f') if ref.price is not None else 'unavailable'}"
        f" on {ref.price_date or 'n/a'}",
        f"- Session status at run time: {ref.session_status}",
        f"- Price source: {ref.source}",
    ]
    if ref.intraday_price is not None:
        lines.append(
            f"- Intraday price (reference only, NOT used in calculations): "
            f"${ref.intraday_price:,.2f} on {ref.intraday_date}"
        )
    if ref.degraded and ref.degradation_note:
        lines.append(f"- **{ref.degradation_note}**")
    return "\n".join(lines)
