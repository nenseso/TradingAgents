"""Support/resistance confluence zones and Gann time windows from daily bars.

Collects swing highs/lows, unfilled gap edges, Fibonacci and Gann 1/8 retracements,
Gann Square-of-9 steps, daily moving averages, weekly classic pivots and round
numbers, merges levels closer than a quarter ATR into zones, and ranks each zone by
how many independent methods agree. Fibonacci and Gann retracements of the same move
count as one method: Gann 4/8 is the Fibonacci 50%, and 3/8 and 5/8 sit within the
merge tolerance of 38.2% and 61.8%, so scoring them apart counted one ratio twice.
The report ends with the Chan stroke structure from chan.py, which scores nothing.
"""
from __future__ import annotations

import math
from datetime import date, timedelta

import pandas as pd

from tradingagents.dataflows.chan import render_chan
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.reference_price import get_reference_price
from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv

FIB = (0.382, 0.5, 0.618)
GANN = tuple(k / 8 for k in range(1, 8)) + (1 / 3, 2 / 3)
GANN_DAY_COUNTS = (30, 45, 60, 90, 120, 180)
# Equinoxes, solstices and the cross-quarter days between them, each +-2 days.
GANN_SEASONAL = ((2, 4), (3, 21), (5, 5), (6, 21), (8, 8), (9, 23), (11, 8), (12, 21))


def atr(df: pd.DataFrame, n: int = 14) -> float:
    prev = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - prev).abs(), (df["Low"] - prev).abs()], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1 / n, adjust=False).mean().iloc[-1])


def swing_points(df: pd.DataFrame, k: int = 3) -> list[tuple[pd.Timestamp, float, str]]:
    """Fractal pivots: a high/low that is the extreme of k bars on each side, oldest first.
    The last k bars cannot be confirmed yet, so they never appear."""
    w = 2 * k + 1
    hi = df["High"] == df["High"].rolling(w, center=True).max()
    lo = df["Low"] == df["Low"].rolling(w, center=True).min()
    pts = [(d, v, "H") for d, v in zip(df["Date"][hi], df["High"][hi], strict=False)]
    pts += [(d, v, "L") for d, v in zip(df["Date"][lo], df["Low"][lo], strict=False)]
    return sorted(pts)


def unfilled_gaps(df: pd.DataFrame) -> list[tuple[float, float, pd.Timestamp]]:
    """(bottom, top, date) of the part of each gap later bars have not traded back into."""
    hi, lo, out = df["High"].to_numpy(), df["Low"].to_numpy(), []
    for i in range(1, len(df)):
        if lo[i] > hi[i - 1]:  # gap up: later lows eat it from the top
            bottom, top = hi[i - 1], min([lo[i], *lo[i + 1:]])
        elif hi[i] < lo[i - 1]:  # gap down: later highs eat it from the bottom
            bottom, top = max([hi[i], *hi[i + 1:]]), lo[i - 1]
        else:
            continue
        if top > bottom:
            out.append((bottom, top, df["Date"].iloc[i]))
    return out


def retracements(start: float, end: float, label: str) -> list[tuple[str, float, str]]:
    """Levels a move from start to end would retrace to, all of one kind (see the module docstring)."""
    move = start - end
    out = [("retrace", end + move * f, f"{label} fib {f:.1%}") for f in FIB]
    out += [("retrace", end + move * g, f"{label} gann {round(g * 8)}/8" if g * 8 % 1 == 0 else f"{label} gann {round(g * 3)}/3")
            for g in GANN]
    return out


def collect_levels(df: pd.DataFrame) -> list[tuple[str, float, str]]:
    last = df.iloc[-1]
    lv: list[tuple[str, float, str]] = []

    pts = swing_points(df)
    lv += [("swing", v, f"swing {'high' if t == 'H' else 'low'} {d:%m-%d}") for d, v, t in pts]

    lv += [(cat, px, f"gap {d:%m-%d} {edge}") for b, t, d in unfilled_gaps(df)
           for cat, px, edge in (("gap", b, "bottom"), ("gap", t, "top"))]

    # Major range = the whole lookback; its direction is whichever extreme came last.
    hi_i, lo_i = df["High"].idxmax(), df["Low"].idxmin()
    major_hi, major_lo = df["High"][hi_i], df["Low"][lo_i]
    lv += retracements(major_lo, major_hi, "major") if hi_i > lo_i else retracements(major_hi, major_lo, "major")

    # Latest leg = last confirmed pivot to the most extreme price since it.
    if pts:
        d0, p0, t0 = pts[-1]
        after = df[df["Date"] > d0]
        if not after.empty:
            end = after["Low"].min() if t0 == "H" else after["High"].max()
            lv += retracements(p0, end, f"leg {d0:%m-%d}")
            lv.append(("swing", end, "leg extreme (unconfirmed)"))

    for anchor, name in ((major_hi, "high"), (major_lo, "low")):
        root = math.sqrt(anchor)
        lv += [("sq9", (root + s / 2) ** 2, f"sq9 from {name} {s * 90:+d}°") for s in range(-8, 9) if s]

    for n in (20, 50, 200):
        lv.append(("ma", df["Close"].rolling(n).mean().iloc[-1], f"SMA{n}"))
        lv.append(("ma", df["Close"].ewm(span=n, adjust=False).mean().iloc[-1], f"EMA{n}"))

    # Classic pivots from the last complete week before the one holding the latest bar.
    week = df["Date"].dt.to_period("W-FRI")
    prior = df[week == week[week < week.iloc[-1]].max()]
    if not prior.empty:
        hi, lo, c = prior["High"].max(), prior["Low"].min(), prior["Close"].iloc[-1]
        p = (hi + lo + c) / 3
        lv += [("pivot", v, f"weekly {k}") for k, v in
               (("P", p), ("R1", 2 * p - lo), ("S1", 2 * p - hi), ("R2", p + hi - lo), ("S2", p - hi + lo))]

    step = 5 * 10 ** (math.floor(math.log10(last["Close"])) - 1)
    base = math.floor(last["Close"] / step) * step
    lv += [("round", base + i * step, "round number") for i in range(-3, 5)]
    return [(c, float(p), w) for c, p, w in lv if not math.isnan(p)]


def zones(levels: list[tuple[str, float, str]], tol: float) -> list[dict]:
    """Densest-first clustering: the level with the most distinct source kinds within
    +-tol claims those neighbours as a zone, then repeat on the rest. Plain chaining
    would melt a dense area into one band dozens of points wide."""
    left, out = sorted(levels, key=lambda x: x[1]), []
    while left:
        near = {i: [item for item in left if abs(item[1] - lv[1]) <= tol] for i, lv in enumerate(left)}
        best = max(near, key=lambda i: (len({c for c, _, _ in near[i]}), len(near[i])))
        members = near[best]
        out.append({"lo": members[0][1], "hi": members[-1][1], "score": len({c for c, _, _ in members}),
                    "why": [f"{w} {p:.2f}" for _, p, w in members]})
        left = [item for item in left if item not in members]
    return out


def gann_time_windows(df: pd.DataFrame, horizon_days: int = 90) -> list[tuple[date, date, str]]:
    """(start, end, why) windows after the last bar and within horizon_days calendar days:
    GANN_DAY_COUNTS days from the major high, the major low and the last confirmed swing,
    and the seasonal dates. A window still open on the last bar is kept."""
    last = df["Date"].iloc[-1].date()
    end = last + timedelta(horizon_days)
    anchors = {df["Date"][df["High"].idxmax()].date(): "major high", df["Date"][df["Low"].idxmin()].date(): "major low"}
    pts = swing_points(df)
    if pts:
        anchors.setdefault(pts[-1][0].date(), f"last swing {'high' if pts[-1][2] == 'H' else 'low'}")
    out = [(t, t, f"{n}d from {name} {d}") for d, name in anchors.items() for n in GANN_DAY_COUNTS
           if last < (t := d + timedelta(n)) <= end]
    for year in (last.year, last.year + 1):
        for m, d in GANN_SEASONAL:
            c = date(year, m, d)
            if c + timedelta(2) >= last and c - timedelta(2) <= end:
                out.append((c - timedelta(2), c + timedelta(2), f"seasonal {m}/{d}"))
    return sorted(out)


def side(zone: dict, close: float, reach: float) -> str:
    """above / below / at: a zone whose front (near edge moved reach toward price) would
    cross price is already in play, so it is at price and a listed front never crosses it."""
    if zone["lo"] - reach > close:
        return "above"
    if zone["hi"] + reach < close:
        return "below"
    return "at"


def render_key_levels(df: pd.DataFrame, symbol: str, min_score: int = 2, top: int = 6) -> str:
    close, rng = float(df["Close"].iloc[-1]), atr(df)
    band = [lv for lv in collect_levels(df) if abs(lv[1] - close) <= 8 * rng]
    zs = [z for z in zones(band, 0.25 * rng) if z["score"] >= min_score]

    lines = [
        f"{symbol} close {close:.2f} on {df['Date'].iloc[-1]:%Y-%m-%d}   ATR14 {rng:.2f}   merge tol {0.25 * rng:.2f}",
        "Prices are dividend-adjusted: levels from older bars sit below unadjusted quotes by about the dividends paid since.",
        "score = distinct methods in the zone; front = the near edge moved a quarter ATR toward price, where price meets the zone first.",
    ]
    reach = 0.25 * rng
    above = sorted((z for z in zs if side(z, close, reach) == "above"), key=lambda z: z["lo"])[:top]
    below = sorted((z for z in zs if side(z, close, reach) == "below"), key=lambda z: -z["hi"])[:top]
    at = [z for z in zs if side(z, close, reach) == "at"]
    for title, rows, edge in (("RESISTANCE (nearest first)", above, "lo"),
                              ("AT PRICE (price is inside the zone or past its front)", at, None),
                              ("SUPPORT (nearest first)", below, "hi")):
        lines.append(f"\n{title}")
        for z in rows:
            near = z[edge] if edge else close
            front = near - reach if edge == "lo" else near + reach
            front_txt = f"front {front:7.2f}" if edge else " " * 13
            lines.append(f"  {z['lo']:7.2f}-{z['hi']:7.2f}  {100 * (near / close - 1):+5.1f}%  score {z['score']}  {front_txt}  "
                         + "; ".join(z["why"]))

    lines.append("\nGANN TIME WINDOWS (calendar days; dates to watch, not forecasts)")
    lines += [f"  {lo}..{hi}  {why}" if lo != hi else f"  {lo}              {why}" for lo, hi, why in gann_time_windows(df)]
    lines.append(render_chan(df))
    return "\n".join(lines)


def completed_bars(symbol: str, as_of_date: str, lookback: int = 250) -> pd.DataFrame:
    """Daily bars through the run's reference session, the bar the verified snapshot also
    ends on: a running session's bar, and in a point-in-time run the analysis day's own
    bar, were not known at analysis time."""
    df = load_ohlcv(symbol, as_of_date)
    reference = get_reference_price(symbol, as_of_date)
    if reference.price_date:
        df = df[df["Date"] <= pd.to_datetime(reference.price_date)]
    df = df.tail(lookback).reset_index(drop=True)
    if len(df) < 2:
        raise NoMarketDataError(symbol, normalize_symbol(symbol), "fewer than two completed sessions")
    return df


def key_levels_report(symbol: str, as_of_date: str, lookback: int = 250) -> str:
    return render_key_levels(completed_bars(symbol, as_of_date, lookback), symbol.upper())
