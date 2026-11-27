"""Daily Chan theory (缠论) structure: inclusion-merged bars, fractals, strokes, stroke
pivots and MACD-area divergence between strokes.

One reproducible reading, not the only one. Strokes follow the old-stroke rule (老笔): a
top and a bottom fractal centre sit at least MIN_STROKE_GAP merged bars apart, and each
end is the extreme of the bars between, so a swing too quick to be a stroke folds into
the stroke around it. Pivots are built from strokes, not segments, and a divergence compares a
stroke with the previous stroke the same way. The last stroke can still extend or be
replaced by later bars, so it is unconfirmed. Pivot edges come from
stroke ends, which are swing points, so they never add a score to key_levels zones.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_STROKE_GAP = 4  # merged bars between fractal centres, leaving one free bar between the two fractals


def merge_inclusion(df: pd.DataFrame) -> list[dict]:
    """Bars with inclusion merged: a bar inside or around the previous one joins it, keeping
    the higher high and higher low in an up move, the lower of each in a down move.
    "hi" and "li" are the df rows that set the merged high and low."""
    out: list[dict] = []
    for i, (hi, lo) in enumerate(zip(df["High"], df["Low"], strict=False)):
        bar = {"h": float(hi), "l": float(lo), "hi": i, "li": i}
        if out and ((hi <= out[-1]["h"] and lo >= out[-1]["l"]) or (hi >= out[-1]["h"] and lo <= out[-1]["l"])):
            prev = out.pop()
            pick = max if not out or prev["h"] > out[-1]["h"] else min
            top, bottom = pick(prev, bar, key=lambda b: b["h"]), pick(prev, bar, key=lambda b: b["l"])
            bar = {"h": top["h"], "hi": top["hi"], "l": bottom["l"], "li": bottom["li"]}
        out.append(bar)
    return out


def fractals(m: list[dict]) -> list[tuple[int, str]]:
    """(merged index, "top" or "bottom") of each fractal centre. Merged bars never include
    their neighbours, so a high above both neighbours' highs comes with a low above theirs."""
    out = []
    for i in range(1, len(m) - 1):
        if m[i]["h"] > m[i - 1]["h"] and m[i]["h"] > m[i + 1]["h"]:
            out.append((i, "top"))
        elif m[i]["l"] < m[i - 1]["l"] and m[i]["l"] < m[i + 1]["l"]:
            out.append((i, "bottom"))
    return out


def strokes(df: pd.DataFrame) -> list[dict]:
    """Strokes oldest first: {"start", "end"} df rows, {"from", "to"} prices and "dir". The
    last stroke runs on to the extreme since its fractal end, with "extending" set, when
    later bars went past that end before any fractal closed the move."""
    m = merge_inclusion(df)

    def ext(k: int, kind: str) -> float:  # larger is more extreme: a higher top, a lower bottom
        return m[k]["h"] if kind == "top" else -m[k]["l"]

    ends: list[tuple[int, str]] = []
    for i, kind in fractals(m):
        if not ends:
            ends.append((i, kind))
            continue
        j, last = ends[-1]
        if kind == last:
            if ext(i, kind) > ext(j, kind):
                ends[-1] = (i, kind)
        elif i - j >= MIN_STROKE_GAP and ext(i, kind) >= max(ext(k, kind) for k in range(j, i + 1)):
            # A spike too close to j to end a stroke, with only a weaker fractal far enough
            # out, ends none: the swing folds into the stroke around it, as the rule says.
            ends.append((i, kind))
        elif (len(ends) >= 2 and ext(i, kind) > ext(ends[-2][0], kind)
              and (len(ends) < 3 or ext(ends[-3][0], last) >= ext(j, last))):
            # A reversal too quick to be a stroke but past the last stroke's start undoes that
            # stroke and extends the one before, unless the undone end topped that one's start.
            ends[-2:] = [(i, kind)]

    pts = [(m[i]["hi"], m[i]["h"]) if kind == "top" else (m[i]["li"], m[i]["l"]) for i, kind in ends]
    out = [{"start": a, "end": b, "from": pa, "to": pb, "dir": "up" if pb > pa else "down"}
           for (a, pa), (b, pb) in zip(pts, pts[1:], strict=False)]
    if out:
        s = out[-1]
        col = df["High" if s["dir"] == "up" else "Low"].to_numpy()[s["end"]:]
        k = s["end"] + int(col.argmax() if s["dir"] == "up" else col.argmin())
        if k != s["end"]:
            s.update(end=k, to=float(col[k - s["end"]]), extending=True)
    return out


def pivots(st: list[dict]) -> list[dict]:
    """Stroke pivots: three strokes after an entering stroke whose ranges overlap, ZG the
    lowest of their highs and ZD the highest of their lows, extended by each later stroke
    that still trades into [ZD, ZG]. "first"/"last" are stroke indexes; the last member
    left the pivot, and it enters the next one."""
    hi = [max(s["from"], s["to"]) for s in st]
    lo = [min(s["from"], s["to"]) for s in st]
    out, k = [], 1
    while k + 2 < len(st):
        zg, zd = min(hi[k:k + 3]), max(lo[k:k + 3])
        if zg <= zd:
            k += 1
            continue
        end = k + 2
        while end + 1 < len(st) and lo[end + 1] < zg and hi[end + 1] > zd:
            end += 1
        out.append({"zd": zd, "zg": zg, "first": k, "last": end})
        k = end + 1
    return out


def macd_hist(close: pd.Series) -> np.ndarray:
    dif = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    return (dif - dif.ewm(span=9, adjust=False).mean()).to_numpy()


def divergences(st: list[dict], hist: np.ndarray) -> list[dict]:
    """The last two strokes, each against the previous stroke the same way. "area" sums the
    MACD histogram bars of the stroke's own sign; a new extreme on a smaller area diverges."""
    def area(s: dict) -> float:
        h = hist[s["start"] + 1:s["end"] + 1]
        return abs(float(h[h > 0].sum() if s["dir"] == "up" else h[h < 0].sum()))

    out = []
    for n in range(max(2, len(st) - 2), len(st)):
        s, p = st[n], st[n - 2]
        new = s["to"] > p["to"] if s["dir"] == "up" else s["to"] < p["to"]
        out.append({"n": n, "prev": n - 2, "new_extreme": new, "area": area(s), "prev_area": area(p)})
    return out


def render_chan(df: pd.DataFrame, show: int = 9) -> str:
    st, day = strokes(df), lambda i: f"{df['Date'].iloc[i]:%Y-%m-%d}"
    lines = ["\nCHAN STRUCTURE (daily strokes, old-stroke rule; one reproducible reading, not the only one)"]
    if not st:
        return "\n".join(lines + ["  no complete stroke in the lookback"])
    close, last = float(df["Close"].iloc[-1]), len(st) - 1
    first = max(0, len(st) - show)
    lines.append(f"Strokes, oldest first ({len(st) - first} of {len(st)}); the last can still extend or be replaced:")
    for n in range(first, len(st)):
        s = st[n]
        lines.append(f"  #{n + 1:<3} {s['dir']:<4} {day(s['start'])} {s['from']:.2f} -> {day(s['end'])} {s['to']:.2f}  "
                     f"{100 * (s['to'] / s['from'] - 1):+.1f}%  {s['end'] - s['start']} bars"
                     + ("  UNCONFIRMED" if n == last else "")
                     + (", still extending (no fractal has closed it)" if s.get("extending") else ""))
    lines.append(f"  since the last end: {len(df) - 1 - st[-1]['end']} bars, close {close:.2f}")

    pv = pivots(st)
    lines.append("Pivots (ZD-ZG, where three or more strokes overlap; structure, not a scored zone):")
    lines += [f"  ZD {p['zd']:.2f} - ZG {p['zg']:.2f}  strokes #{p['first'] + 1}-#{p['last'] + 1}  "
              f"{day(st[p['first']]['start'])}..{day(st[p['last']]['end'])}" for p in pv[-3:]] or ["  none in the lookback"]
    if pv:
        z = pv[-1]
        where = "above its ZG" if close > z["zg"] else "below its ZD" if close < z["zd"] else "inside it"
        state = ("the last stroke still trades into it" if z["last"] == last
                 else f"stroke #{z['last'] + 2} stayed out of it")
        lines.append(f"  close {close:.2f} is {where}; {state}")

    lines.append("MACD-area divergence (a stroke against the previous stroke the same way; histogram summed over its bars):")
    rows = divergences(st, macd_hist(df["Close"]))
    if not rows:
        lines.append("  fewer than three strokes")
    for d in rows:
        s, p = st[d["n"]], st[d["prev"]]
        word = "high" if s["dir"] == "up" else "low"
        verdict = (f"new {word} {s['to']:.2f} vs {p['to']:.2f}, area {d['area']:.2f} vs {d['prev_area']:.2f} -> "
                   + ("DIVERGENCE" if d["area"] < d["prev_area"] else "no divergence")
                   if d["new_extreme"] else f"no new {word} ({s['to']:.2f} vs {p['to']:.2f}), not tested")
        lines.append(f"  #{d['n'] + 1} {s['dir']}{' (unconfirmed)' if d['n'] == last else ''} vs #{d['prev'] + 1}: {verdict}")
    return "\n".join(lines)
