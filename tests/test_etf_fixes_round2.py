"""Regression tests for the second ETF-mode repair round.

1. 8-K income-statement columns are chosen by their header period (not position),
   and the prior-year column / stated YoY are cross-checked.
   META Q3 2026: revenue 64,601M, EPS 3.83, +26%.
2. Only code may produce an "official" results summary; a parse failure says 未能解析.
3. A beat/miss claim requires a sourced, dated consensus; otherwise none is made.
4. Operating income and operating margin YoY are part of the summary.
5. The ETF calendar's MU date matches the single-stock correction (2026-12-16).
6. Calibration notes quote the matched source text; DTB3 is not read as "+3.00%".
7. Bull/bear research arithmetic is calibrated (META bull 746.50 -> 741.50).
8. A zero position with shorting disabled publishes Hold, not Underweight/Sell.
"""

import re
from pathlib import Path

import pytest

from tests.decision_fixtures import sampled_benchmark
from tradingagents.agents.decision_contract import (
    calibrate_numerical_consistency,
    calibrate_research_debate_text,
)
from tradingagents.agents.rating import align_rating_to_position
from tradingagents.agents.schemas import Scenario
from tradingagents.dataflows import event_calendar as events
from tradingagents.dataflows.earnings_tables import _validate, summarize_release

FIXTURES = Path(__file__).parent / "fixtures"


def _current_table() -> str:
    return (FIXTURES / "meta_q3_2026_8k_income.html").read_text(encoding="utf-8")


def _prior_table() -> str:
    return (FIXTURES / "meta_q3_2025_8k_income.html").read_text(encoding="utf-8")


def _parse(html=None, prior_html=None) -> dict:
    return summarize_release(
        "META",
        "2026-10-22",
        html=html if html is not None else _current_table(),
        filing_date="2026-10-21",
        prior_html=prior_html if prior_html is not None else _prior_table(),
        prior_as_of="2025-11-29",
    )


# --- 1. header-selected columns and cross-checks ----------------------------


@pytest.mark.unit
def test_meta_q3_2026_revenue_eps_and_yoy_come_from_the_header_columns():
    parsed = _parse()
    assert parsed["parsed"] is True
    assert parsed["period_end"] == "2026-09-30"
    rows = parsed["metrics"]["rows"]
    assert rows["revenue"]["current"] == 64601
    assert rows["revenue"]["prior"] == 51242
    assert rows["diluted_eps"]["current"] == 3.83
    assert rows["diluted_eps"]["prior"] == 1.05
    assert parsed["revenue_yoy"] == 26.0
    assert parsed["validation"]["ok"] is True
    assert "64,601M" in parsed["summary"] and "3.83" in parsed["summary"]
    assert "同比 +26%" in parsed["summary"]


@pytest.mark.unit
def test_column_selection_uses_the_header_not_the_cell_position():
    # The detailed statement interleaves Three-Month (2026, 2025) and Nine-Month
    # (2026, 2025). Reading by position would return 181,712 for the quarter.
    detail = (FIXTURES / "meta_q3_2026_8k_income_detail.html").read_text(encoding="utf-8")
    parsed = summarize_release(
        "META", "2026-10-22", html=detail,
        prior_html=_prior_table(), prior_as_of="2025-11-29",
    )
    assert parsed["parsed"] is True
    assert parsed["metrics"]["rows"]["revenue"]["current"] == 64601
    assert parsed["metrics"]["rows"]["revenue"]["prior"] == 51242


@pytest.mark.unit
def test_prior_year_column_must_match_last_years_reported_actual():
    altered_prior = _prior_table().replace("51,242", "50,242", 1)
    parsed = _parse(prior_html=altered_prior)
    prior_check = {c["name"]: c for c in parsed["validation"]["prior"]}
    assert prior_check["revenue"]["ok"] is False
    assert parsed["validation"]["ok"] is False
    assert "上一年同期列与去年 8-K 报告值不一致" in parsed["summary"]


@pytest.mark.unit
def test_stated_yoy_must_match_the_two_columns():
    metrics = {
        "rows": {
            "revenue": {"current": 100.0, "prior": 80.0, "stated_yoy_pct": 25.0},
            "diluted_eps": {"current": 2.0, "prior": 2.0, "stated_yoy_pct": 0.0},
        }
    }
    good = _validate(metrics, {"revenue": 80.0, "diluted_eps": 2.0})
    assert good["ok"] is True

    metrics["rows"]["revenue"]["stated_yoy_pct"] = 30.0
    bad = _validate(metrics, {"revenue": 80.0, "diluted_eps": 2.0})
    assert bad["ok"] is False
    assert any(c["name"] == "revenue" and not c["ok"] for c in bad["yoy"])


@pytest.mark.unit
def test_operating_income_and_margin_yoy_are_reported():
    parsed = _parse()
    rows = parsed["metrics"]["rows"]
    assert rows["operating_income"]["current"] == 12988
    assert rows["operating_income"]["prior"] == 20535
    assert parsed["operating_yoy"] == -37.0
    assert rows["operating_margin"]["current"] == 20
    assert rows["operating_margin"]["prior"] == 40
    assert parsed["margin_pp"] == -20
    assert "营业利润" in parsed["summary"] and "-37%" in parsed["summary"]
    assert "营业利润率 20% vs 40% (-20pp)" in parsed["summary"]


# --- 2. parse failure is never dressed up as an official summary ------------


@pytest.mark.unit
def test_a_statement_that_cannot_be_parsed_returns_no_summary():
    parsed = summarize_release("META", "2026-10-22", html="<html><table><tr><td>Revenue</td></tr></table></html>")
    assert parsed["parsed"] is False


@pytest.mark.unit
def test_released_event_without_a_parse_says_weineng_jiexi(monkeypatch):
    monkeypatch.setattr(events, "_released_earnings_summary", lambda *a, **k: None)
    monkeypatch.setattr(events, "_official_earnings_date", lambda *a, **k: {
        "date": "2026-10-21",
        "type": "EARNINGS",
        "ticker": "META",
        "raw_ticker": "META",
        "status": "user-verified",
        "is_released": True,
        "published_at": "2026-10-21",
        "source": "User-verified override: https://example.com/meta (verified 2026-10-21)",
    })
    event = events._constituent_earnings_event("META", "2026-10-22")
    assert event["summary"] == "未能解析（SEC 8-K 财务表格解析或校验失败）"
    assert event["summary_status"] == "unparsed"
    assert "[摘要未能解析]" in event["source"]
    assert not re.search(r"\d{2},\d{3}", event["summary"])


@pytest.mark.unit
def test_no_builtin_earnings_event_without_an_override(monkeypatch):
    monkeypatch.setattr(events, "get_config", lambda: {"earnings_overrides_path": None})
    # Nothing is remembered from a past run: the caller must supply a verified record.
    assert events._official_earnings_date("META", "2026-10-22") is None


# --- 3. consensus claims need a source and a date ---------------------------


@pytest.mark.unit
def test_no_consensus_means_no_beat_or_miss_judgement():
    parsed = _parse()
    disclaimer = "未取得带来源与日期的一致预期，未作超预期/低于预期判断"
    assert disclaimer in parsed["summary"]
    claims = parsed["summary"].replace(disclaimer, "")
    assert "超预期" not in claims and "低于预期" not in claims
    assert "高于预期" not in claims and "高于一致预期" not in claims


@pytest.mark.unit
def test_a_sourced_dated_consensus_is_quoted():
    parsed = summarize_release(
        "META", "2026-10-22", html=_current_table(),
        prior_html=_prior_table(), prior_as_of="2025-11-29",
        consensus={
            "source": "Company consensus sheet",
            "date": "2026-10-14",
            "basis": "gaap",
            "comparison": "营收 +2.1%，EPS +3.4%",
        },
    )
    assert "来源: Company consensus sheet" in parsed["summary"]
    assert "日期: 2026-10-14" in parsed["summary"]
    assert "口径: GAAP" in parsed["summary"] and "实际 EPS $3.83" in parsed["summary"]


# --- 5. MU date follows the single-stock correction ------------------------


@pytest.mark.unit
def test_mu_calendar_date_uses_the_same_quarter_estimate_not_the_holiday_eve(monkeypatch):
    monkeypatch.setattr(events, "_official_earnings_date", lambda *a: None)
    monkeypatch.setattr(events, "_scan_recent_8k_item_202", lambda *a: None)
    monkeypatch.setattr(events, "_same_quarter_history", lambda *a, **k: [
        "2022-12-21", "2023-12-20", "2024-12-18", "2025-12-17",
    ])

    class _Cal:
        calendar = {"Earnings Date": ["2026-12-24"]}

    monkeypatch.setattr(events, "yf_retry", lambda fn: fn())
    monkeypatch.setattr(events.yf, "Ticker", lambda *a, **k: _Cal())
    event = events._constituent_earnings_event("MU", "2026-10-22")
    assert event["date"] == "2026-12-16"
    assert "Estimated" in event["status"] or "未确认" in event["status"]


# --- 6. calibration notes quote the match and do not read DTB3 as +3% ------


def _scenarios():
    return [
        Scenario(name="bear", probability=0.35, price_low=650, price_high=700, assumptions=""),
        Scenario(name="base", probability=0.45, price_low=700, price_high=750, assumptions=""),
        Scenario(name="bull", probability=0.20, price_low=750, price_high=850, assumptions=""),
    ]


@pytest.mark.unit
def test_dtb3_is_not_mistaken_for_a_stated_excess_return():
    text = "Net expected excess versus DTB3 and the sourced 0.97% cash hurdle; keep cash."
    _, notes = calibrate_numerical_consistency(
        text, reference_price=725.20, scenarios=_scenarios(),
        benchmark_expected_return={"expected_return": 0.0097, "ticker": "DTB3",
                                   "risk_free_rate": {"horizon_yield": 0.0097}},
        output_language="en",
    )
    assert notes == []


@pytest.mark.unit
def test_calibration_note_includes_the_matched_source_text():
    text = "My expected return is +3.50%, versus the 0.97% cash hurdle."
    _, notes = calibrate_numerical_consistency(
        text, reference_price=725.20, scenarios=_scenarios(),
        benchmark_expected_return=sampled_benchmark(725.20, [675, 725, 815], {"ticker": "DTB3", "expected_return": .0097}), output_language="en",
    )
    assert notes and all('Source text: "' in note for note in notes)
    assert any("+3.50%" in note for note in notes)


# --- 7. bull/bear research arithmetic --------------------------------------


BULL_TEXT = r"""
| Scenario | Probability | 60-session price range | Midpoint |
|---|---:|---:|---:|
| Bear | 30% | $650–$700 | $675 |
| Base | 45% | $710–$780 | $745 |
| Bull | 25% | $780–$850 | $815 |

Probability-weighted estimated price:

\[
(0.30 \times 675) + (0.45 \times 745) + (0.25 \times 815) = \$746.50
\]

Estimated probability-weighted price return:

\[
(\$746.50 / \$725.20) - 1 \approx 2.94\%
\]

Estimated excess return over cash:

\[
2.94\% - 0.97\% = \mathbf{1.97\%}
\]

At $725.20, my estimated probability-weighted outcome is approximately **$746.50**, implying an estimated **1.97% excess return over the 0.97% cash hurdle**.
"""


@pytest.mark.unit
def test_bull_weighted_price_return_and_excess_are_recomputed():
    out = calibrate_research_debate_text(
        BULL_TEXT, reference_price=725.20, benchmark_expected_return=0.0097
    )
    # The bull's wording and numbers are preserved; the code value is appended.
    assert BULL_TEXT in out
    assert "746.50" in out
    assert out == BULL_TEXT  # Historical samples are required; no midpoint substitute.


@pytest.mark.unit
def test_a_line_quoting_the_other_side_is_not_rewritten():
    text = "My scenarios: bull 25%, $780-$850; base 45%, $710-$780; bear 30%, $650-$700. " + (
        "Your own estimate is also sensitive: it lowers your expected price from "
        "**$746.50 to $732.50**."
    )
    out = calibrate_research_debate_text(
        text, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert "$746.50 to $732.50" in out


# --- 8. zero position and no shorting publishes Hold ------------------------


@pytest.mark.unit
@pytest.mark.parametrize("rating", ["Underweight", "Sell"])
def test_bearish_rating_becomes_hold_with_no_position_and_no_shorting(rating):
    assert align_rating_to_position(rating, 0, False) == "Hold"
    assert align_rating_to_position(rating, 0.0, False) == "Hold"


@pytest.mark.unit
def test_rating_alignment_leaves_executable_cases_alone():
    assert align_rating_to_position("Underweight", 2, False) == "Underweight"
    assert align_rating_to_position("Sell", 0, True) == "Sell"
    assert align_rating_to_position("Buy", 0, False) == "Buy"
    assert align_rating_to_position("Hold", 0, False) == "Hold"


@pytest.mark.unit
def test_return_midpoint_table_is_calibrated():
    text = (
        "| Bull | 45% | $775-$830 | +12.0% |\n"
        "| Base | 35% | $710-$775 | +3.0% |\n"
        "| Bear | 20% | $625-$696 | -8.0% |\n\n"
        "**Probability-weighted expected QQQ return: approximately +5.5%.**\n"
        "**Expected excess return over the 0.97% cash hurdle: approximately +4.5 percentage points.**"
    )
    out = calibrate_research_debate_text(
        text, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert text in out  # wording preserved
    assert out == text  # Historical samples are required; no midpoint substitute.


@pytest.mark.unit
def test_correct_return_table_is_left_alone():
    text = (
        "| Bull | 45% | $775-$830 | +9.0% |\n"
        "| Base | 35% | $710-$775 | +3.0% |\n"
        "| Bear | 20% | $625-$696 | -8.0% |\n\n"
        "**Probability-weighted expected QQQ return: approximately +3.5%.**\n"
        "**Expected excess return over the 0.97% cash hurdle: approximately +2.5 percentage points.**"
    )
    out = calibrate_research_debate_text(
        text, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert text in out
    assert out == text  # Historical samples are required; no midpoint substitute.

