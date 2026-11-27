"""Deterministic market-data verification snapshot.

The market analyst is an LLM that can confabulate exact numbers — citing a
Bollinger band or a "historically validated bounce" that the underlying data
doesn't support (#830). This module computes a ground-truth snapshot (latest
OHLCV row on or before the analysis date, common indicators, recent closes)
the analyst is told to treat as the source of truth for any exact numeric
claim. Deterministic, no LLM involved.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime

import pandas as pd
from stockstats import wrap

from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.session_cutoff import (
    CutoffDecision,
    is_supported_xnys_instrument,
    resolve_xnys_cutoff,
)
from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.dataflows.vendors.yahoo.common import price_text
from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv

# A fixed, common indicator set so the snapshot is the same shape every run.
DEFAULT_SNAPSHOT_INDICATORS: tuple[str, ...] = (
    "close_10_ema", "close_50_sma", "close_200_sma",
    "rsi", "boll", "boll_ub", "boll_lb",
    "macd", "macds", "macdh", "atr",
)


def _verified_rows(symbol: str, as_of_date: str, *, cutoff: CutoffDecision | None = None) -> pd.DataFrame:
    """OHLCV on or before as_of_date, date-sorted. Raises NoMarketDataError if nothing usable.

    ``load_ohlcv`` already normalizes the Date column and filters out
    look-ahead rows, but we re-apply the cutoff defensively — this is a
    verification path, so it must not trust its input to be pre-filtered.
    """
    # As reported: this snapshot is quoted by the agents as exact prices, so a
    # gap-filled cell would put the previous session's number under this date.
    options = {"cutoff": cutoff} if cutoff is not None else {}
    data = load_ohlcv(symbol, as_of_date, fill_gaps=False, **options)
    if data is None or data.empty:
        raise NoMarketDataError(symbol, normalize_symbol(symbol), "no price rows")

    df = data.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df[df["Date"] <= pd.to_datetime(as_of_date)].sort_values("Date")
    if df.empty:
        raise NoMarketDataError(symbol, normalize_symbol(symbol), f"no price rows on or before {as_of_date}")
    return df


def _fmt(value) -> str:
    if value is None or pd.isna(value):
        return "N/A"
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int,)):
        return str(value)
    if isinstance(value, float):
        return price_text(value)
    return str(value)


def is_intraday_session(df: pd.DataFrame, as_of_date: str) -> bool:
    """Check if the latest row represents an ongoing, uncompleted intraday session."""
    if df.empty:
        return False
    import zoneinfo
    from datetime import datetime

    from tradingagents.dataflows.date_window import get_current_date
    latest_date_str = pd.to_datetime(df.iloc[-1]["Date"]).strftime("%Y-%m-%d")
    today_str = get_current_date()
    if latest_date_str != today_str or str(as_of_date) < today_str:
        return False
    try:
        now_et = datetime.now(zoneinfo.ZoneInfo("America/New_York"))
        # US regular markets close at 16:00 ET, settlement ~16:30 ET
        if now_et.strftime("%Y-%m-%d") == latest_date_str and (
            now_et.hour < 16 or (now_et.hour == 16 and now_et.minute < 30)
        ):
            return True
    except Exception:
        pass
    if len(df) >= 5:
        recent_vol = pd.to_numeric(df["Volume"].iloc[-21:-1], errors="coerce").mean()
        latest_vol = pd.to_numeric(df.iloc[-1]["Volume"], errors="coerce")
        if pd.notna(recent_vol) and recent_vol > 0 and pd.notna(latest_vol) and latest_vol < 0.25 * recent_vol:
            return True
    return False


def build_verified_market_snapshot(
    symbol: str,
    as_of_date: str,
    look_back_days: int = 30,
    indicators: Iterable[str] | None = None,
    *, now_utc: datetime | None = None,
) -> str:
    """Render a ground-truth snapshot anchored to the run's unified reference price."""
    from tradingagents.dataflows.reference_price import get_reference_price

    options = {"now_utc": now_utc} if now_utc is not None else {}
    reference = get_reference_price(symbol, as_of_date, **options)
    supported, _ = is_supported_xnys_instrument(symbol)
    decision = resolve_xnys_cutoff(as_of_date, now_utc) if supported else None
    last_completed = reference.price_date or (decision.expected_completed_session if decision else None)
    cutoff = decision if decision and last_completed == decision.ny_date == decision.expected_completed_session else None
    df = _verified_rows(symbol, as_of_date, cutoff=cutoff) if cutoff else _verified_rows(symbol, as_of_date)
    is_intraday = reference.intraday_price is not None

    # Calculations only ever see rows up to the last completed session.
    if last_completed:
        completed = df[df["Date"] <= pd.Timestamp(last_completed)]
        if completed.empty and supported:
            raise NoMarketDataError(symbol, normalize_symbol(symbol), f"no completed rows through {last_completed}")
        if not completed.empty:
            df = completed
    stock_df = wrap(df.copy())

    selected = tuple(indicators or DEFAULT_SNAPSHOT_INDICATORS)
    indicator_values: dict[str, str] = {}
    for name in selected:
        try:
            stock_df[name]  # triggers stockstats calculation
            indicator_values[name] = _fmt(stock_df.iloc[-1][name])
        except Exception as exc:  # noqa: BLE001
            indicator_values[name] = f"N/A ({type(exc).__name__})"

    latest = df.iloc[-1]
    latest_date = _fmt(latest["Date"])
    window = max(1, min(int(look_back_days), 30))
    recent = df.tail(window)

    lines = [
        f"## Verified market data snapshot for {symbol.upper()}",
        "",
        f"- Requested analysis date: {as_of_date}",
        f"- Latest completed trading row used: {latest_date}",
        f"- Reference price (unified, last completed close): "
        f"{'$' + format(reference.price, ',.2f') if reference.price is not None else 'N/A'} on {reference.price_date}",
        f"- Session status: {'INTRADAY (regular session in progress; the intraday print is excluded from every calculation)' if is_intraday else 'COMPLETED (last session closed)'}",
        "- Rows after the requested analysis date are excluded before verification.",
        "",
    ]

    if reference.degraded and reference.degradation_note:
        lines += [
            "> [!WARNING]",
            f"> **{reference.degradation_note}**",
            "",
        ]

    if is_intraday:
        lines += [
            "> [!IMPORTANT]",
            f"> **INTRADAY NOTICE**: the {reference.intraday_date} print (${reference.intraday_price:,.2f}) is a "
            f"reference only, NOT a close, and is excluded from indicators and scenario math.",
            f"> Technical indicators and the scenario baseline use the last completed close: "
            f"**${reference.price:,.2f} on {reference.price_date}**.",
            "",
            "### Intraday print (reference only, not used in calculations)",
            "",
            "| Date | Last price (not close) |",
            "|:---|---:|",
            f"| {reference.intraday_date} | ${reference.intraday_price:,.2f} |",
            "",
        ]

    lines += [
        "### Latest completed OHLCV row",
        "",
        "| Field | Value |",
        "|---|---:|",
    ]
    for field in ("Open", "High", "Low", "Close", "Volume"):
        lines.append(f"| {field} | {_fmt(latest.get(field))} |")

    lines += ["", f"### Verified technical indicators (last completed row {latest_date})", "",
              "| Indicator | Value |", "|---|---:|"]
    for name, value in indicator_values.items():
        lines.append(f"| {name} | {value} |")

    lines += ["", f"### Recent verified closes (last {len(recent)} completed rows)", "",
              "| Date | Close |", "|---|---:|"]
    for _, row in recent.iterrows():
        lines.append(f"| {_fmt(row['Date'])} | {_fmt(row.get('Close'))} |")

    lines += [
        "",
        "Use this snapshot as the source of truth for exact OHLCV, price-level, "
        "and indicator-value claims. If another tool output conflicts with it, "
        "flag the discrepancy rather than inventing a reconciled number. Do not "
        "claim historical validation, support/resistance bounces, or exact "
        "percentage moves unless directly supported by tool output with concrete "
        "dates and prices.",
    ]
    return "\n".join(lines)


def calculate_atr_stop_loss(
    symbol: str,
    as_of_date: str,
    entry_price: float | None = None,
    is_short: bool = False,
    atr_multiple: float = 2.0,
) -> dict:
    """Deterministically compute ATR-based stop-loss level.

    The 200 SMA is returned strictly as a trend reference, never as a stop-loss level.
    """
    try:
        df = _verified_rows(symbol, as_of_date)
        is_intraday = is_intraday_session(df, as_of_date)
        eval_df = df.iloc[:-1].copy() if (is_intraday and len(df) >= 2) else df.copy()
        stock_df = wrap(eval_df)

        atr = float(stock_df["atr"].iloc[-1])
        latest_close = float(eval_df.iloc[-1]["Close"])
        try:
            sma_200 = float(stock_df["close_200_sma"].iloc[-1])
        except Exception:
            sma_200 = None
    except Exception:
        atr = 0.0
        latest_close = float(entry_price or 0.0)
        sma_200 = None

    base_price = float(entry_price) if (entry_price and entry_price > 0) else latest_close
    mult = float(atr_multiple if atr_multiple is not None else 2.0)

    if is_short:
        stop_loss = round(base_price + mult * atr, 2) if atr > 0 else round(base_price * 1.05, 2)
    else:
        stop_loss = round(base_price - mult * atr, 2) if atr > 0 else round(base_price * 0.95, 2)

    sma_str = f"${sma_200:.2f}" if sma_200 else "N/A"
    return {
        "atr": round(atr, 2),
        "atr_multiple": mult,
        "base_price": round(base_price, 2),
        "stop_loss": stop_loss,
        "sma_200": round(sma_200, 2) if sma_200 else None,
        "note": f"{mult:g}x ATR stop (${stop_loss:.2f}); 200 SMA ({sma_str}) is trend reference only, not stop loss",
    }
