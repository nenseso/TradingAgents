"""Wave count checks in tradingagents/dataflows/elliott.py, on strokes of invented bars; no network."""
from tests.test_chan import zigzag
from tradingagents.dataflows import chan, elliott


def check(legs, points):
    df = zigzag(*legs)
    return elliott.check_count(df, chan.strokes(df), points, "ABC")


IMPULSE = [(90, 5), (120, 6), (105, 5), (150, 8), (130, 5), (165, 6), (150, 5), (152, 1)]  # ends 89 121 104 151 129 166 149


def test_a_clean_five_wave_impulse_and_its_correction_pass_and_state_where_they_fail():
    out = check(IMPULSE, "0=#0, 1=#1, 2=#2, 3=#3, 4=#4, 5=#5")
    assert "FAIL" not in out and out.endswith("RESULT: PASS")
    assert "invalidation from here: above 166.00 (past its end wave 5 has not ended; soft)" in out
    out = check(IMPULSE, "5=#5, A=#6")
    assert out.endswith("RESULT: PASS") and "above 166.00" in out and "soft" in out


def test_a_count_ending_at_c_states_both_of_its_levels():
    legs = IMPULSE + [(160, 5), (140, 6), (142, 1)]  # after the 149 low: 161 then 139
    out = check(legs, "5=#5, A=#6, B=#7, C=#8")
    assert "below 139.00 (past its end wave C has not ended; soft)" in out
    assert "above 161.00 (if wave C is still running, back past wave B's end it has failed; soft)" in out


def test_wave_4_inside_wave_1_fails_rule_3():
    legs = IMPULSE[:4] + [(115, 6), (165, 8), (150, 5), (152, 1)]
    assert "FAIL  rule 3" in check(legs, "0=#0, 1=#1, 2=#2, 3=#3, 4=#4, 5=#5")


def test_wave_4_inside_wave_1_passes_as_a_contracting_diagonal():
    # Waves 42, 21, 31, 14, 19 (1 > 3 > 5, 2 > 4); 4 ends at 127, inside wave 1's 131 but above wave 2's 110.
    legs = [(90, 5), (130, 6), (111, 5), (140, 6), (128, 5), (145, 6), (130, 5), (132, 1)]
    out = check(legs, "0=#0, 1=#1, 2=#2, 3=#3, 4=#4, 5=#5")
    assert "rule 3 holds only as a contracting diagonal" in out and out.endswith("RESULT: PASS as a contracting diagonal")
    assert "invalidation from here: below 110.00" in check(legs, "0=#0, 1=#1, 2=#2, 3=#3, 4=#4")


def test_a_wave_of_no_length_fails_instead_of_dividing_by_zero():
    legs = [(90, 4), (100, 5), (90, 5), (95, 5), (93, 4), (99, 1)]  # a double bottom at 89
    assert check(legs, "0=#0, 1=#2, 2=#3").endswith("RESULT: FAIL (1 check); relabel or drop this count")


def test_a_shortest_wave_3_fails_rule_2():
    legs = [(90, 5), (130, 6), (115, 5), (140, 5), (134, 5), (175, 8), (160, 5), (162, 1)]  # waves 42, 27, 43
    out = check(legs, "0=#0, 1=#1, 2=#2, 3=#3, 4=#4, 5=#5")
    assert "FAIL  rule 2" in out and "FAIL  rule 3" not in out


def test_price_since_the_last_point_crossing_the_invalidation_fails_the_count():
    # Wave 4 is still falling with no fractal yet and is already below wave 1's top, 121.
    out = check([(90, 5), (120, 6), (105, 5), (150, 8), (110, 6)], "0=#0, 1=#1, 2=#2, 3=#3")
    assert "invalidation from here: below 121.00" in out and "FAIL  invalidation crossed since: 109.00" in out


def test_a_point_that_is_not_the_extreme_between_its_neighbours_fails():
    legs = [(90, 5), (120, 6), (105, 5), (150, 8), (130, 5), (140, 5), (110, 6), (112, 1)]
    out = check(legs, "0=#0, 1=#1, 2=#2, 3=#5")  # 141 is wave 3's end, but 151 came between
    assert "FAIL  each point is the extreme" in out and "151.00" in out
    assert "FAIL  the waves alternate" in check(IMPULSE, "0=#0, 1=#1, 2=#3")


def test_an_unreadable_or_missing_count_explains_the_format():
    assert check(IMPULSE, "1=#2, 0=#1").startswith("Could not read the count")
    assert check(IMPULSE, "0=#0, 1=#99").startswith("Point #99 does not exist")
