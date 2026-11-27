"""Inclusion merging, strokes, stroke pivots and divergence in tradingagents/dataflows/chan.py.
Invented prices; no network."""
import numpy as np
import pandas as pd

from tradingagents.dataflows import chan


def bars(highs, lows):
    return pd.DataFrame({"Date": pd.bdate_range("2025-01-06", periods=len(highs)), "High": highs, "Low": lows,
                         "Close": [(hi + lo) / 2 for hi, lo in zip(highs, lows, strict=False)]})


def zigzag(*legs):
    """Bars along straight legs (target, bars) from 100, highs and lows 1 either side, so no
    bar includes its neighbour."""
    px, path = 100.0, [100.0]
    for target, n in legs:
        path += [px + (target - px) * k / n for k in range(1, n + 1)]
        px = target
    return bars([p + 1 for p in path], [p - 1 for p in path])


def ends(df):
    return [(s["dir"], s["from"], s["to"]) for s in chan.strokes(df)]


def test_inclusion_keeps_the_higher_pair_going_up_and_the_lower_pair_going_down():
    up = chan.merge_inclusion(bars([10, 12, 11.5], [9, 10, 10.5]))
    assert [(b["h"], b["l"]) for b in up] == [(10, 9), (12, 10.5)]
    down = chan.merge_inclusion(bars([12, 10, 9.5], [11, 8, 8.5]))
    assert [(b["h"], b["l"]) for b in down] == [(12, 11), (9.5, 8)]
    assert (down[1]["hi"], down[1]["li"]) == (2, 1)  # the rows that set the merged high and low


def test_strokes_join_alternating_fractals_at_their_extremes():
    df = zigzag((120, 10), (105, 8), (125, 8), (110, 6), (112, 1))
    assert ends(df) == [("down", 121, 104), ("up", 104, 126), ("down", 126, 109)]


def test_a_swing_shorter_than_a_stroke_is_skipped():
    # The two-bar dip to 117 is too short; 130 then replaces 120 as the top.
    df = zigzag((120, 10), (117, 2), (130, 8), (110, 8), (112, 1))
    assert ends(df) == [("down", 131, 109)]


def test_a_quick_reversal_past_the_stroke_start_extends_the_stroke_before():
    # 120 -> 90 in two bars is too short to be a stroke but breaks the 100 low, so the
    # 100 -> 120 stroke goes and the 130 -> 100 stroke runs on to 90.
    df = zigzag((130, 10), (100, 8), (120, 8), (90, 2), (115, 8), (105, 5), (107, 1))
    assert ends(df) == [("down", 131, 89), ("up", 89, 116), ("down", 116, 104)]


def test_a_spike_shorter_than_a_stroke_folds_into_the_stroke_around_it_however_large():
    # 89 -> 131 in two bars is too short to be a stroke under the old- or the new-stroke rule,
    # and 126 is not the high, so the swing sits inside 142 -> 78. Ending a stroke at such a
    # spike also split daily QQQ and SPY chop into one-bar strokes; key_levels still lists
    # the spike as a swing high.
    df = zigzag((141, 4), (89, 4), (131, 2), (114, 3), (126, 2), (79, 6), (81, 1))
    assert ends(df) == [("down", 142, 78)]


def test_pivot_is_the_overlap_of_three_strokes_after_the_entering_one_and_ends_where_strokes_stay_out():
    pts = [100, 120, 105, 118, 108, 130, 122, 135]
    st = [{"from": a, "to": b} for a, b in zip(pts, pts[1:], strict=False)]
    # 120->105, 105->118 and 118->108 overlap on 108-118; 108->130 still trades into it, 130->122 does not.
    assert chan.pivots(st) == [{"zd": 108, "zg": 118, "first": 1, "last": 4}]


def test_a_new_high_on_a_smaller_macd_area_is_a_divergence():
    st = [{"start": 0, "end": 3, "from": 100, "to": 120, "dir": "up"},
          {"start": 3, "end": 6, "from": 120, "to": 100, "dir": "down"},
          {"start": 6, "end": 9, "from": 100, "to": 125, "dir": "up"}]
    hist = np.array([0, 5, 5, 5, -1, -1, -1, 1, 1, 1], dtype=float)
    assert chan.divergences(st, hist) == [{"n": 2, "prev": 0, "new_extreme": True, "area": 3.0, "prev_area": 15.0}]


def test_the_last_stroke_runs_on_past_its_fractal_end_until_a_fractal_closes_it():
    # The down stroke's fractal end is 109; the bars after it fall to 99 with no fractal yet,
    # so the stroke, its divergence area and the report all end at 99.
    df = zigzag((120, 10), (105, 8), (125, 8), (110, 6), (112, 1), (100, 3))
    last = chan.strokes(df)[-1]
    assert (last["to"], last["end"], last.get("extending")) == (99, len(df) - 1, True)
    lines = [line for line in chan.render_chan(df).splitlines() if line.lstrip().startswith("#") and "bars" in line]
    assert "99.00" in lines[-1] and "UNCONFIRMED, still extending" in lines[-1]
    assert not any("UNCONFIRMED" in line for line in lines[:-1])
