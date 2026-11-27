"""Level clustering, gap/swing detection and Gann time windows in tradingagents/dataflows/key_levels.py.
Invented prices; no network."""
from datetime import date

import pandas as pd

from tradingagents.dataflows import key_levels as kl


def bars(highs, lows):
    return pd.DataFrame({"Date": pd.bdate_range("2025-01-06", periods=len(highs)), "High": highs, "Low": lows,
                         "Close": [(hi + lo) / 2 for hi, lo in zip(highs, lows, strict=False)]})


def test_dense_area_splits_into_zones_and_scores_distinct_kinds():
    levels = [("swing", 100.0, "a"), ("gap", 101.0, "b"), ("fib", 101.5, "c"), ("fib", 102.0, "d"),
              ("ma", 104.5, "e"), ("sq9", 106.0, "f"), ("swing", 107.0, "g")]
    zs = sorted(kl.zones(levels, tol=2.0), key=lambda z: z["lo"])
    # Chaining at tol 2 would make one 100-107 band; densest-first keeps it to two.
    assert [(z["lo"], z["hi"], z["score"]) for z in zs] == [(100.0, 102.0, 3), (104.5, 107.0, 3)]


def test_gap_down_shrinks_as_later_highs_trade_into_it():
    df = bars(highs=[110, 111, 100, 104, 102], lows=[108, 109, 98, 99, 97])  # gap 100..109 on bar 2
    assert [(b, t) for b, t, _ in kl.unfilled_gaps(df)] == [(104, 109)]


def test_filled_gap_is_dropped():
    df = bars(highs=[110, 111, 100, 109.5], lows=[108, 109, 98, 99])
    assert kl.unfilled_gaps(df) == []


def test_swing_needs_k_bars_on_both_sides():
    df = bars(highs=[1, 2, 3, 9, 3, 2, 1, 8], lows=[0, 1, 2, 5, 2, 1, 0, 7])
    assert [(v, t) for _, v, t in kl.swing_points(df, k=3)] == [(9, "H")]


def test_fib_and_gann_retracements_of_one_move_score_once():
    # Gann 4/8 is the Fibonacci 50%; two names for one ratio must not make a two-method zone.
    zs = kl.zones(kl.retracements(100.0, 200.0, "m"), tol=1.0)
    assert next(z for z in zs if z["lo"] <= 150 <= z["hi"])["score"] == 1


def test_gann_time_windows_lie_after_the_last_bar_and_within_the_horizon():
    highs = [10 + i for i in range(11)] + [20 - 0.1 * i for i in range(1, 30)]  # one peak, on 2025-01-20
    df = bars(highs=highs, lows=[h - 1 for h in highs])
    last = df["Date"].iloc[-1].date()  # 2025-02-28
    w = kl.gann_time_windows(df, horizon_days=90)
    whys = [why for _, _, why in w]
    assert (date(2025, 3, 6), date(2025, 3, 6), "45d from major high 2025-01-20") in w
    assert "30d from major high 2025-01-20" not in whys  # 2025-02-19, already past
    assert "seasonal 3/21" in whys and "seasonal 2/4" not in whys
    assert all(hi >= last and lo <= date(2025, 5, 29) for lo, hi, _ in w)


def test_report_ends_on_the_run_reference_session(monkeypatch):
    # A point-in-time run does not know the analysis day's own bar; the snapshot ends a bar earlier too.
    from types import SimpleNamespace
    df = bars(highs=[100 + i % 7 for i in range(30)], lows=[95 + i % 7 for i in range(30)])
    day_before = df["Date"].iloc[-2]
    monkeypatch.setattr(kl, "load_ohlcv", lambda symbol, as_of: df)
    monkeypatch.setattr(kl, "get_reference_price", lambda symbol, as_of: SimpleNamespace(price_date=f"{day_before:%Y-%m-%d}"))
    out = kl.key_levels_report("abc", f"{df['Date'].iloc[-1]:%Y-%m-%d}")
    assert out.startswith(f"ABC close {df['Close'].iloc[-2]:.2f} on {day_before:%Y-%m-%d}")


def test_a_zone_whose_front_would_cross_price_is_at_price():
    z = {"lo": 101.0, "hi": 102.0}
    assert kl.side(z, close=100.0, reach=2.0) == "at"  # its front, 99, would sit below price
    assert kl.side(z, close=100.0, reach=0.5) == "above"
    assert kl.side({"lo": 97.0, "hi": 98.0}, close=100.0, reach=0.5) == "below"
    assert kl.side({"lo": 99.0, "hi": 101.0}, close=100.0, reach=0.5) == "at"
