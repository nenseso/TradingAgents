"""Checks an Elliott wave count laid on the daily Chan stroke ends scripts/key_levels.py lists.

The model labels stroke ends and this module checks the labels, on prices the model did
not type: the waves alternate, each labelled point is the extreme between its
neighbours, and the three rules hold (wave 2 never passes wave 1's start, wave 3 is
never the shortest of 1, 3 and 5, wave 4 never enters wave 1's range unless the impulse
is a contracting diagonal). It also states the prices that would void the count from
here, and whether price has crossed them since the last labelled point.
"""
from __future__ import annotations

import re

import pandas as pd

from tradingagents.dataflows.chan import strokes
from tradingagents.dataflows.key_levels import completed_bars

USAGE = ("Write the count as label=#n pairs, labels 0-5 then A-C in order, e.g. '0=#4, 1=#5, 2=#6, 3=#9'. "
         "#n is the end of stroke #n in the CHAN STRUCTURE of scripts/key_levels.py, so stroke #n starts at #(n-1) and #0 "
         "is the start of stroke #1. A correction alone starts at 0 or 5, e.g. '5=#9, A=#10, B=#11'.")
POINT = re.compile(r"\b([0-5A-C])\s*[=:]\s*#?(\d+)", re.IGNORECASE)


def parse_points(text: str) -> list[tuple[str, int]]:
    pts = [(label.upper(), int(n)) for label, n in POINT.findall(text)]
    labels = "".join(label for label, _ in pts)
    waves = labels[1:]
    if len(pts) < 2 or not ((labels[0] == "0" and ("12345ABC".startswith(waves) or "ABC".startswith(waves)))
                            or (labels[0] == "5" and "ABC".startswith(waves))):
        raise ValueError(f"labels {' '.join(labels) or 'none'} are not a run of 0-5 then A-C")
    if any(b <= a for (_, a), (_, b) in zip(pts, pts[1:], strict=False)):
        raise ValueError("stroke numbers must rise with the labels")
    return pts


def check_count(df: pd.DataFrame, st: list[dict], text: str, symbol: str) -> str:
    try:
        pts = parse_points(text)
    except ValueError as exc:
        return f"Could not read the count: {exc}. {USAGE}"
    if not st or pts[-1][1] > len(st):
        return f"Point #{pts[-1][1]} does not exist: the strokes run #1-#{len(st)}, so points run #0-#{len(st)}. {USAGE}"

    def day(r: int) -> str:
        return f"{df['Date'].iloc[r]:%Y-%m-%d}"

    rows = [st[0]["start"] if n == 0 else st[n - 1]["end"] for _, n in pts]
    px = [st[0]["from"] if n == 0 else st[n - 1]["to"] for _, n in pts]
    P = {label: p for (label, _), p in zip(pts, px, strict=False)}
    up = px[1] > px[0]
    s = 1 if up else -1
    lines = [f"WAVE COUNT CHECK {symbol} (daily Chan stroke ends; bars through {day(len(df) - 1)})",
             "  " + " | ".join(f"{label} #{n} {day(r)} {p:.2f}" for (label, n), r, p in zip(pts, rows, px, strict=False))]
    flat = [pts[p][0] for p in range(1, len(pts)) if px[p] == px[p - 1]]
    if flat:  # a wave of no length has no direction, and every ratio below would divide by it
        return "\n".join(lines + [f"  FAIL  wave {', '.join(flat)} starts and ends at the same price",
                                  "RESULT: FAIL (1 check); relabel or drop this count"])
    fails = 0

    def say(ok: bool, what: str) -> None:
        nonlocal fails
        fails += not ok
        lines.append(("  PASS  " if ok else "  FAIL  ") + what)

    def is_high(p: int) -> bool:  # the wave into point p rises; point 0 is a high when wave 1 falls
        return (p % 2 == 1) == up

    wrong = [pts[p][0] for p in range(2, len(pts)) if (px[p] > px[p - 1]) != is_high(p)]
    say(not wrong, "the waves alternate in direction" + (f": wave {', '.join(wrong)} runs the wrong way" if wrong else ""))

    off = []
    for p in range(len(pts)):
        col = df["High" if is_high(p) else "Low"].to_numpy()
        lo, hi = rows[max(p - 1, 0)], rows[min(p + 1, len(pts) - 1)]
        k = lo + int(col[lo:hi + 1].argmax() if is_high(p) else col[lo:hi + 1].argmin())
        if (col[k] > px[p]) if is_high(p) else (col[k] < px[p]):
            off.append(f"{pts[p][0]} (#{pts[p][1]} {px[p]:.2f}; {col[k]:.2f} on {day(k)} goes further)")
    say(not off, "each point is the extreme between its neighbours" + (f": not {'; '.join(off)}" if off else ""))

    def size(a: str, b: str) -> float:
        return abs(P[b] - P[a])

    if {"0", "1", "2"} <= P.keys():
        say(s * (P["2"] - P["0"]) > 0, f"rule 1, wave 2 may not pass wave 1's start {P['0']:.2f}: wave 2 ended at {P['2']:.2f}")
    if {"1", "3", "5"} <= P.keys():
        w1, w3, w5 = size("0", "1"), size("2", "3"), size("4", "5")
        say(not (w3 < w1 and w3 < w5), f"rule 2, wave 3 may not be the shortest of 1, 3, 5: {w1:.2f}, {w3:.2f}, {w5:.2f}")
    diagonal = False
    if {"1", "4"} <= P.keys():
        inside = s * (P["4"] - P["1"]) <= 0
        # A contracting diagonal: 4 overlaps 1 but stops short of 2's end, and 1 > 3 > 5, 2 > 4.
        diagonal = (inside and s * (P["4"] - P["2"]) > 0 and size("2", "3") < size("0", "1")
                    and size("3", "4") < size("1", "2") and ("5" not in P or size("4", "5") < size("2", "3")))
        if diagonal:
            lines.append(f"  NOTE  rule 3 holds only as a contracting diagonal: wave 4 ended at {P['4']:.2f}, inside "
                         f"wave 1's range beyond {P['1']:.2f} but short of wave 2's end {P['2']:.2f}, and the waves "
                         "shrink (1 > 3 > 5, 2 > 4)")
        else:
            say(not inside, f"rule 3, wave 4 may not enter wave 1's range beyond {P['1']:.2f} unless the impulse is "
                            f"a contracting diagonal: wave 4 ended at {P['4']:.2f}")
    cap = None
    if {"0", "1", "2", "3", "4"} <= P.keys() and size("2", "3") < size("0", "1"):
        cap = P["4"] + s * size("2", "3")
        if "5" not in P:
            lines.append(f"  NOTE  wave 3 is shorter than wave 1, so wave 5 must stay shorter than wave 3: it ends before {cap:.2f}")

    ratios = []
    if {"0", "1", "2"} <= P.keys():
        ratios.append(f"2 = {size('1', '2') / size('0', '1'):.3f} of 1")
    if {"0", "1", "3"} <= P.keys():
        ratios.append(f"3 = {size('2', '3') / size('0', '1'):.3f} x 1")
    if {"2", "3", "4"} <= P.keys():
        ratios.append(f"4 = {size('3', '4') / size('2', '3'):.3f} of 3")
    if {"0", "1", "5"} <= P.keys():
        ratios.append(f"5 = {size('4', '5') / size('0', '1'):.3f} x 1")
    a0 = pts["".join(label for label, _ in pts).index("A") - 1][0] if "A" in P else None
    if a0 and "B" in P:
        ratios.append(f"B = {size('A', 'B') / size(a0, 'A'):.3f} of A")
    if a0 and "C" in P:
        ratios.append(f"C = {size('B', 'C') / size(a0, 'A'):.3f} x A")
    if ratios:
        lines.append("  NOTE  ratios: " + ", ".join(ratios))

    # The levels that void the count from here: (price, +1 above / -1 below, why, hard rule?).
    last = pts[-1][0]
    levels = []
    if last in "12" and "0" in P and "1" in P:
        levels.append((P["0"], -s, "wave 2 may not pass wave 1's start", True))
    elif last == "3":
        levels.append((P["1"], -s, "wave 4 may not enter wave 1's range, a contracting diagonal excepted", True))
    elif last == "4":
        levels.append((P["2"], -s, "in a contracting diagonal wave 4 may not pass wave 2's end", True) if diagonal
                      else (P["1"], -s, "wave 4 may not enter wave 1's range", True))
    elif last in "5C":
        d = 1 if px[-1] > px[-2] else -1
        levels.append((px[-1], d, f"past its end wave {last} has not ended", False))
        if last == "C":  # a C still running fails back past its start; a finished C is confirmed there
            levels.append((P["B"], -d, "if wave C is still running, back past wave B's end it has failed", False))
        if last == "5" and cap is not None:
            levels.append((cap, s, "wave 5 may not outrun a wave 3 shorter than wave 1", True))
    elif last in "AB":
        d = 1 if P["A"] > P[a0] else -1
        levels.append((P[a0], -d, "a zigzag's wave B may not pass wave A's start; an expanded flat may", False))

    start = rows[-1] + 1
    if start < len(df):
        hi, lo = df["High"].to_numpy()[start:], df["Low"].to_numpy()[start:]
        kh, kl_ = start + int(hi.argmax()), start + int(lo.argmin())
        if last not in "5C":  # for 5 and C the past-its-end level below says it
            if is_high(len(pts) - 1) and hi.max() > px[-1]:
                lines.append(f"  NOTE  price went past point {last} since: {hi.max():.2f} on {day(kh)}, so wave {last} may not have ended")
            if not is_high(len(pts) - 1) and lo.min() < px[-1]:
                lines.append(f"  NOTE  price went past point {last} since: {lo.min():.2f} on {day(kl_)}, so wave {last} may not have ended")
    for price, d, why, hard in levels:
        lines.append(f"  invalidation from here: {'above' if d > 0 else 'below'} {price:.2f} ({why}{'' if hard else '; soft'})")
        if start < len(df):
            k = kh if d > 0 else kl_
            got = float(df["High" if d > 0 else "Low"].iloc[k])
            if (got > price) if d > 0 else (got < price):
                if hard:
                    say(False, f"invalidation crossed since: {got:.2f} on {day(k)}")
                else:
                    lines.append(f"  NOTE  soft invalidation crossed since: {got:.2f} on {day(k)}")
    lines.append(("RESULT: PASS" + (" as a contracting diagonal" if diagonal else "")) if not fails
                 else f"RESULT: FAIL ({fails} check{'s' if fails > 1 else ''}); relabel or drop this count")
    return "\n".join(lines)


def wave_count_report(symbol: str, as_of_date: str, points: str) -> str:
    """The count checked on the same bars and strokes scripts/key_levels.py shows."""
    df = completed_bars(symbol, as_of_date)
    return check_count(df, strokes(df), points, symbol.upper())
