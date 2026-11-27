import logging
import math
import os
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import yfinance as yf

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.files import replace_file
from tradingagents.dataflows.session_cutoff import (
    NEW_YORK,
    CutoffDecision,
    is_same_day_bar_acceptable,
    utc_now,
)
from tradingagents.dataflows.symbols import normalize_symbol, safe_ticker_component
from tradingagents.dataflows.vendors.yahoo.common import raise_for_empty, yf_retry

logger = logging.getLogger(__name__)

# A vendor's latest OHLCV row this many calendar days before the requested date
# is treated as stale. Generous enough to span long holiday weekends, tight
# enough to catch the year-old frames yfinance occasionally returns (#1021).
MAX_OHLCV_STALE_DAYS = 10

# How long a same-day cache that does not yet reach the requested day may be
# reused before it is refetched (#1150). Short enough that an intraday run picks
# up today's close soon after it publishes, long enough that a day with no bar
# at all (weekend, holiday) cannot trigger a download on every call.
OHLCV_CACHE_TTL_SECONDS = 900
_REQUEST_STARTED = "_request_started_utc"
_CLOSE_SOURCE = "_close_source"
YAHOO_ADJUSTED_CLOSE = "Yahoo Finance split- and dividend-adjusted daily close"
YAHOO_UNADJUSTED_CLOSE = "Yahoo Finance daily close (auto_adjust=False; splits only)"
_AV_RAW_CLOSE = "Alpha Vantage raw daily close (OHLCV patch)"


def _ensure_date_column(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize the date column to ``Date``.

    Some yfinance builds leave the index unnamed (so ``reset_index()`` yields
    ``index``) or use ``Datetime`` for intraday data. Rename the first
    date-like column so indicators don't silently drop when it isn't ``Date``.
    """
    if "Date" in data.columns:
        return data
    for candidate in ("index", "Datetime", "date"):
        if candidate in data.columns:
            return data.rename(columns={candidate: "Date"})
    return data


def _local_midnight(value) -> pd.Timestamp:
    """A single timestamp as its naive, midnight-normalized local date (or NaT)."""
    if pd.isna(value):
        return pd.NaT
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        return pd.NaT
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)  # drop tz, keep the local wall-clock date
    return ts.normalize()


def _normalize_dates(dates) -> pd.Series:
    """Parse to naive, midnight-normalized dates so tz-aware or intraday
    timestamps compare correctly against the naive ``as_of_date`` cutoff (#1201).

    Normalized per element: 5 years of yfinance bars span daylight-saving
    changes (and cache CSVs round-trip the offsets as strings), so the series can
    carry mixed UTC offsets that ``pd.to_datetime`` cannot unify without
    ``utc=True`` — which would shift non-US (positive-offset) markets to the
    previous day. Keeping each bar's own local date avoids both.
    """
    return pd.to_datetime(pd.Series(dates).map(_local_midnight))


def _clean_dataframe(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize a stock DataFrame for stockstats: parse/normalize dates and
    coerce prices to numeric (NaN where invalid). Dropping incomplete rows and
    filling gaps is left to ``_fill_price_gaps`` so the caller can first inspect
    the latest in-range bar (#1201)."""
    data = _ensure_date_column(data)
    data["Date"] = _normalize_dates(data["Date"])
    data = data.dropna(subset=["Date"]).copy()

    price_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in data.columns]
    data[price_cols] = data[price_cols].apply(pd.to_numeric, errors="coerce")
    return data


def _fill_price_gaps(data: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with no close and forward/back-fill remaining price gaps so
    indicators compute on a continuous series."""
    price_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in data.columns]
    # copy() so a filtered (sliced) input is written to safely, not via a view.
    data = data.dropna(subset=["Close"]).copy()
    data[price_cols] = data[price_cols].ffill().bfill()
    return data


def _coerce_ohlcv_dates(data: pd.DataFrame) -> pd.Series:
    """Return parsed dates from an OHLCV frame, whether Date is a column or the index."""
    if "Date" in data.columns:
        return pd.to_datetime(data["Date"], errors="coerce").dropna()
    # yfinance keeps the dates in the index (a DatetimeIndex, sometimes unnamed).
    if isinstance(data.index, pd.DatetimeIndex):
        return pd.Series(pd.to_datetime(data.index, errors="coerce")).dropna()
    # Fallback: expose the index and look for any date-like column.
    df = data.reset_index()
    for col in ("Date", "Datetime", "date", "index"):
        if col in df.columns:
            parsed = pd.to_datetime(df[col], errors="coerce").dropna()
            if not parsed.empty:
                return parsed
    return pd.Series(dtype="datetime64[ns]")


def _assert_ohlcv_not_stale(
    data: pd.DataFrame,
    as_of_date: str,
    symbol: str,
    canonical: str | None = None,
    *,
    max_stale_days: int = MAX_OHLCV_STALE_DAYS,
) -> None:
    """Reject OHLCV whose latest row is far older than as_of_date.

    Raises NoMarketDataError (with a stale-specific detail) so the router treats
    it like any other "no usable data from this vendor" — try the next vendor,
    then emit one clear unavailable signal. Empty frames are left to the
    caller's existing no-data handling; this guards only the dangerous case of
    present-but-stale rows (a vendor returning a year-old frame that would
    otherwise feed wrong prices to the agent, #1021).
    """
    if data is None or data.empty:
        return
    requested = pd.to_datetime(as_of_date, errors="coerce")
    if pd.isna(requested):
        return
    requested = requested.normalize()
    dates = _coerce_ohlcv_dates(data)
    if dates.empty:
        return
    latest = dates.max().normalize()
    stale_days = (requested - latest).days
    if stale_days > max_stale_days:
        raise NoMarketDataError(
            symbol,
            canonical,
            f"latest row is {latest.date()}, {stale_days} days before the "
            f"requested {requested.date()} (stale) — refusing to use it",
        )


def _cache_is_fresh(
    data_file, as_of_dt, now, *, now_utc: datetime | None = None,
    session_close_utc: datetime | None = None,
) -> bool:
    """Whether the symbol's cached download can serve this request.

    The file holds the download made on the day it was written, so it serves
    only that day. A current-day request also refetches once the file is older
    than the TTL: Yahoo publishes a partial daily candle during market hours,
    whose ``Close`` is not the closing price, and row inspection cannot tell it
    from a final one (#1150).
    """
    mtime = os.path.getmtime(data_file)
    if session_close_utc is not None and now_utc is not None:
        written_utc = datetime.fromtimestamp(mtime, UTC)
        return (
            now_utc >= session_close_utc
            and written_utc >= session_close_utc
            and written_utc.astimezone(NEW_YORK).date() == as_of_dt.date()
        )
    written = pd.Timestamp.fromtimestamp(mtime)
    if written.date() != now.date():
        return False
    return as_of_dt.date() < now.date() or (now - written).total_seconds() <= OHLCV_CACHE_TTL_SECONDS


def download_daily_bars(company, start: str, end: str, *, auto_adjust: bool):
    """Return daily OHLCV and the start time of the successful Yahoo request."""
    def fetch():
        started = utc_now()
        return company.history(start=start, end=end, auto_adjust=auto_adjust, actions=False), started

    result = yf_retry(fetch)
    if result is None:
        return None, None
    frame, started = result
    if frame is not None:
        frame = _ensure_date_column(frame.reset_index())
    return frame, started


def has_complete_daily_close(frame: pd.DataFrame, day: str) -> bool:
    """Check the requested bar, including any explicit unfinished marker."""
    if frame.empty:
        return False
    rows = frame[frame["Date"] == pd.Timestamp(day)]
    if len(rows) != 1:
        return False
    row = rows.iloc[0]
    try:
        close = float(row["Close"])
    except (KeyError, ValueError, TypeError):
        return False
    markers = {"partial", "incomplete", "unsettled", "intraday", "open"}
    return (
        math.isfinite(close) and close > 0
        and all(str(row.get(field, "")).strip().lower() not in markers
                for field in ("status", "revision"))
        and str(row.get("complete", "")).strip().lower() not in {"false", "0", "0.0"}
    )


def completed_daily_rows(
    data: pd.DataFrame, cutoff: CutoffDecision, started: datetime | None,
) -> pd.DataFrame:
    """Hard-truncate a vendor's frame and drop an unproven current-session bar."""
    day = cutoff.expected_completed_session
    frame = data[data["Date"] <= pd.Timestamp(day)]
    if day == cutoff.ny_date and not is_same_day_bar_acceptable(
        cutoff, request_started_utc=started, source_complete=has_complete_daily_close(frame, day),
    ):
        frame = frame[frame["Date"] < pd.Timestamp(day)]
    return frame


def _patch_unsettled_bar_from_alpha_vantage(
    data: pd.DataFrame,
    symbol: str,
    data_file: str | None = None,
) -> None:
    """Attempt to fill in a trailing unsettled bar (NaN close) using Alpha Vantage."""
    if data.empty or not pd.isna(data["Close"].iloc[-1]):
        return

    config = get_config()
    vendor_cfg = config.get("data_vendors", {})
    tool_cfg = config.get("tool_vendors", {})
    av_configured = any(
        "alpha_vantage" in vendor_cfg.get(cat, "")
        for cat in ("core_stock_apis", "technical_indicators")
    ) or any(
        "alpha_vantage" in tool_cfg.get(tool, "")
        for tool in ("get_stock_data", "get_indicators")
    )
    if not av_configured:
        return

    try:
        from tradingagents.dataflows.vendors.alpha_vantage.common import (
            _make_api_request,
            get_api_keys,
        )
        get_api_keys()
    except Exception:
        return

    try:
        from io import StringIO
        started = utc_now()
        response = _make_api_request(
            "TIME_SERIES_DAILY",
            {"symbol": symbol, "outputsize": "compact", "datatype": "csv"},
        )
        if not response or not isinstance(response, str) or not response.strip():
            return
        av_df = pd.read_csv(StringIO(response))
        if av_df.empty or "timestamp" not in av_df.columns:
            return

        date_col = av_df.columns[0]
        av_df[date_col] = pd.to_datetime(av_df[date_col]).dt.normalize()
        target_date = data["Date"].iloc[-1]
        matched = av_df[av_df[date_col] == target_date]
        if not matched.empty:
            row = matched.iloc[0]
            close_val = pd.to_numeric(row.get("close"), errors="coerce")
            if pd.notna(close_val) and math.isfinite(close_val) and close_val > 0:
                idx = data.index[-1]
                data.loc[idx, "Close"] = close_val
                data.loc[idx, _CLOSE_SOURCE] = _AV_RAW_CLOSE
                data.loc[idx, _REQUEST_STARTED] = started.isoformat()
                if "Open" in data.columns and "open" in row:
                    data.loc[idx, "Open"] = pd.to_numeric(row["open"], errors="coerce")
                if "High" in data.columns and "high" in row:
                    data.loc[idx, "High"] = pd.to_numeric(row["high"], errors="coerce")
                if "Low" in data.columns and "low" in row:
                    data.loc[idx, "Low"] = pd.to_numeric(row["low"], errors="coerce")
                if "Volume" in data.columns and "volume" in row:
                    data.loc[idx, "Volume"] = pd.to_numeric(row["volume"], errors="coerce")
                logger.info(
                    "Patched unsettled bar for %s on %s from Alpha Vantage (Close: %s)",
                    symbol, target_date.date(), close_val,
                )
                if data_file and os.path.exists(data_file):
                    try:
                        cached = pd.read_csv(data_file, on_bad_lines="skip", encoding="utf-8")
                        cached_cleaned = _clean_dataframe(cached)
                        match_idx = cached_cleaned[cached_cleaned["Date"] == target_date].index
                        if len(match_idx) > 0:
                            for col in ["Open", "High", "Low", "Close", "Volume"]:
                                if col in data.columns and col in cached.columns:
                                    cached.loc[match_idx[0], col] = data.loc[idx, col]
                            cached.loc[match_idx[0], _CLOSE_SOURCE] = _AV_RAW_CLOSE
                            cached.loc[match_idx[0], _REQUEST_STARTED] = started.isoformat()
                            replace_file(data_file, lambda temp: cached.to_csv(temp, index=False, encoding="utf-8"))
                    except Exception as err:
                        logger.debug("Failed to write patched bar to cache file: %s", err)
    except Exception as exc:
        logger.debug("Failed to patch unsettled bar for %s from Alpha Vantage: %s", symbol, exc)


def load_daily_prices(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Adjusted daily OHLC for an explicit, inclusive historical range; no gap filling."""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    start = pd.to_datetime(start_date, format="%Y-%m-%d")
    end = pd.to_datetime(end_date, format="%Y-%m-%d")
    if start > end or end.date() >= datetime.now(ZoneInfo("America/New_York")).date():
        raise ValueError("price range must end before today in New York and start <= end")
    canonical = normalize_symbol(symbol)
    safe_ticker_component(canonical)
    data = yf_retry(lambda: yf.Ticker(canonical).history(
        start=start.strftime("%Y-%m-%d"),
        end=(end + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=True,
        actions=False,
    ))
    if data is None or data.empty:
        raise_for_empty(symbol, canonical, "daily price rows")
    data = data.copy()
    data.index = data.index.tz_localize(None)
    data = _ensure_date_column(data.reset_index())
    data = data.loc[(data["Date"] >= start) & (data["Date"] <= end)].copy()
    if data.empty:
        raise_for_empty(symbol, canonical, "daily price rows in the requested range")
    _assert_ohlcv_not_stale(data, end_date, symbol, canonical)
    return data


def unadjust_yahoo_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Undo Yahoo's retroactive split adjustment on ``auto_adjust=False`` OHLC bars."""
    out = df.copy()
    if "Stock Splits" not in out.columns or out.empty:
        return out
    splits = pd.to_numeric(out["Stock Splits"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    factors = np.where(splits > 0.0, splits, 1.0)
    future_mult = np.ones(len(factors), dtype=float)
    running = 1.0
    for i in range(len(factors) - 1, -1, -1):
        future_mult[i] = running
        running *= factors[i]
    for col in ("Open", "High", "Low", "Close"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce") * future_mult
    return out


def fetch_raw_daily_prices(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch truly UNADJUSTED (neither dividend- nor split-adjusted) daily OHLC from Yahoo Finance."""
    start = pd.to_datetime(start_date, format="%Y-%m-%d")
    end = pd.to_datetime(end_date, format="%Y-%m-%d")
    if start > end:
        raise ValueError("start_date must be <= end_date")
    canonical = normalize_symbol(symbol)
    safe_ticker_component(canonical)
    data = yf_retry(lambda: yf.Ticker(canonical).history(
        start=(start - pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
        auto_adjust=False,
        actions=True,
    ))
    if data is None or data.empty:
        raise_for_empty(symbol, canonical, "raw daily price rows")
    data = data.copy()
    if data.index.tz is not None:
        data.index = data.index.tz_localize(None)
    data = data.reset_index()
    date_col = "Date" if "Date" in data.columns else data.columns[0]
    data = data.rename(columns={date_col: "Date"})
    data["Date"] = pd.to_datetime(data["Date"]).dt.normalize()
    keep = ["Date", "Open", "High", "Low", "Close"]
    for extra in ("Dividends", "Stock Splits"):
        if extra in data.columns:
            keep.append(extra)
    out = data[keep].dropna(subset=["Close"]).sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    out = unadjust_yahoo_splits(out)
    out = out.loc[out["Date"] <= end].reset_index(drop=True)
    if out.empty:
        raise_for_empty(symbol, canonical, "raw daily price rows through end_date")
    return out


def load_ohlcv(
    symbol: str, as_of_date: str, fill_gaps: bool = True, *, cutoff: CutoffDecision | None = None,
) -> pd.DataFrame:
    """Fetch OHLCV data with caching, filtered to prevent look-ahead bias.

    Downloads 5 years of data up to today and caches per symbol. On
    subsequent calls the cache is reused. Rows after as_of_date are
    filtered out so backtests never see future prices.

    ``fill_gaps`` carries prices forward over gaps so indicators compute on a
    continuous series. Pass ``False`` to read the values as the vendor reported
    them, leaving a cell that was never reported empty.
    """
    # Resolve broker/forex symbols (XAUUSD+ -> GC=F) to Yahoo's convention,
    # then reject values that would escape the cache directory when
    # interpolated into the cache filename (e.g. ``../../tmp/x``).
    canonical = normalize_symbol(symbol)
    safe_symbol = safe_ticker_component(canonical)

    config = get_config()
    as_of_dt = pd.to_datetime(as_of_date).normalize()

    # One cache file per symbol, holding the latest 5y-to-today download.
    now = pd.Timestamp.today()
    check_today = cutoff is not None and cutoff.expected_completed_session == cutoff.ny_date
    if cutoff is not None:
        now = pd.Timestamp(cutoff.now_utc.astimezone(NEW_YORK).replace(tzinfo=None))
    start_date = now - pd.DateOffset(years=5)
    start_str = start_date.strftime("%Y-%m-%d")
    # yfinance ``end`` is EXCLUSIVE; request tomorrow so today's row is included
    # when as_of_date is the current day (#986). Look-ahead is still prevented by
    # the as_of_date filter below.
    end_str = (now + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    os.makedirs(config["data_cache_dir"], exist_ok=True)
    data_file = os.path.join(
        config["data_cache_dir"],
        f"{safe_symbol}-YFin-data.csv",
    )

    # A cached file may be empty if a prior fetch failed (unknown symbol,
    # transient rate limit). Treat an empty/columnless cache as a miss and
    # re-fetch rather than serving the poisoned file forever.
    data = None
    started = None
    if os.path.exists(data_file):
        cached = pd.read_csv(data_file, on_bad_lines="skip", encoding="utf-8")
        if (
            not cached.empty
            and "Close" in cached.columns
            and _cache_is_fresh(
                data_file, as_of_dt, now,
                now_utc=cutoff.now_utc if check_today else None,
                session_close_utc=cutoff.session_close_utc if check_today else None,
            )
        ):
            if check_today:
                cached = _clean_dataframe(cached)
                stamps = (
                    cached.loc[cached["Date"] == pd.Timestamp(cutoff.ny_date), _REQUEST_STARTED]
                    if _REQUEST_STARTED in cached else pd.Series(dtype=str)
                )
                stamp = pd.to_datetime(stamps.iloc[0], utc=True, errors="coerce") if len(stamps) == 1 else pd.NaT
                if is_same_day_bar_acceptable(
                    cutoff, request_started_utc=stamp.to_pydatetime() if pd.notna(stamp) else None,
                    source_complete=has_complete_daily_close(cached, cutoff.ny_date),
                ):
                    data, started = cached, stamp.to_pydatetime()
            else:
                data = cached

    if data is None:
        # yf.download catches every error, a rate limit included, and returns
        # an empty frame. Ticker.history raises the rate limit, so it is retried.
        downloaded, started = download_daily_bars(yf.Ticker(canonical), start_str, end_str, auto_adjust=True)
        if downloaded is None:
            raise_for_empty(symbol, canonical, "price rows")
        # Only cache real data — never persist an empty frame.
        if downloaded.empty or "Close" not in downloaded.columns:
            raise_for_empty(symbol, canonical, "price rows")
        downloaded[_REQUEST_STARTED] = started.isoformat()
        downloaded[_CLOSE_SOURCE] = YAHOO_ADJUSTED_CLOSE
        replace_file(data_file, lambda temp: downloaded.to_csv(temp, index=False, encoding="utf-8"))
        data = downloaded

    data = _clean_dataframe(data)

    # Filter to as_of_date to prevent look-ahead bias in backtesting.
    data = data[data["Date"] <= as_of_dt]
    if cutoff is not None:
        data = completed_daily_rows(data, cutoff, started)

    # If the newest bar has no close (unsettled), try patching it from Alpha Vantage
    if not check_today and not data.empty and pd.isna(data["Close"].iloc[-1]):
        _patch_unsettled_bar_from_alpha_vantage(data, symbol, data_file)

    # A closeless newest bar is an unsettled session, not a symbol without data.
    # _fill_price_gaps below drops it, here and mid-series alike, so the frame
    # ends at the last settled bar; only a range with no close anywhere is no
    # data (#1201, #1289).
    if not data.empty and pd.isna(data["Close"].iloc[-1]):
        settled = data["Close"].notna().to_numpy().nonzero()[0]
        if settled.size == 0:
            raise NoMarketDataError(
                symbol, canonical, "no bar in range has a closing price"
            )
        logger.warning(
            "%s: %d trailing bar(s) through %s have no closing price; using %s "
            "as the latest close.", canonical, len(data) - settled[-1] - 1,
            data["Date"].iloc[-1].date(), data["Date"].iloc[settled[-1]].date(),
        )

    # Indicators need a continuous series, so gaps are carried forward. A caller
    # that reports the numbers themselves asks for the frame as it was reported:
    # a filled cell is the previous session's price under this session's date.
    data = _fill_price_gaps(data) if fill_gaps else data.dropna(subset=["Close"]).copy()

    # Reject a stale frame (latest row far older than as_of_date) rather than
    # feeding year-old prices into indicators (#1021).
    _assert_ohlcv_not_stale(data, as_of_date, symbol, canonical)

    if _CLOSE_SOURCE in data.columns:
        data.attrs["close_sources"] = dict(zip(
            data["Date"].dt.strftime("%Y-%m-%d"), data[_CLOSE_SOURCE], strict=True,
        ))
    return data.drop(columns=[_REQUEST_STARTED, _CLOSE_SOURCE], errors="ignore")


