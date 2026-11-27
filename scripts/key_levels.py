"""Support/resistance confluence map, Gann time windows and Chan strokes, so no class of level gets skipped.

The computation lives in tradingagents/dataflows/key_levels.py; see its docstring for
the sources and the scoring.

    python scripts/key_levels.py QQQ
    python scripts/key_levels.py QQQ --as-of 2026-11-03
"""
from __future__ import annotations

import argparse
from datetime import date

# swing_points, unfilled_gaps and zones are re-exported: the elliott-gann-levels skill imports them from here.
from tradingagents.dataflows.key_levels import render_key_levels, swing_points, unfilled_gaps, zones  # noqa: F401
from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("symbol")
    ap.add_argument("--as-of", default=date.today().isoformat(), help="last daily bar to use (no look-ahead)")
    ap.add_argument("--lookback", type=int, default=250, help="daily bars to scan (default: about a year)")
    ap.add_argument("--min-score", type=int, default=2)
    ap.add_argument("--top", type=int, default=6, help="zones to list on each side")
    a = ap.parse_args()

    df = load_ohlcv(a.symbol, a.as_of).tail(a.lookback).reset_index(drop=True)
    print(render_key_levels(df, a.symbol, a.min_score, a.top))


if __name__ == "__main__":
    main()
