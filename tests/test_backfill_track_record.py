"""Backfill scoring of past ratings. Every ticker and price here is invented (ACME, BETA, ...); no network."""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

from tradingagents.track_record import direction_hit, to_date_return

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "backfill_track_record.py"
spec = importlib.util.spec_from_file_location("backfill_track_record", SCRIPT)
backfill = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backfill)

# Session 0 is the analysis day (2025-03-03); the entry close is session 1; session 11 is the latest.
DAYS = pd.bdate_range("2025-03-03", periods=12)
PRICES = {
    "ACME": [90, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110],
    "BETA": [55, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 48],
    "GAMMA": [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10],
    "QQQ": [150, 200, 201, 202, 203, 203, 204, 205, 206, 207, 208, 210],
    "SPY": [300, 400, 400, 400, 400, 400, 404, 404, 404, 404, 404, 396],
}
AS_OF = DAYS[-1].date().isoformat()
BENCHMARKS = ["QQQ", "SPY"]


def closes_for(ticker):
    return pd.Series(PRICES[ticker], index=DAYS, dtype=float)  # KeyError for a ticker with no prices


def write(root, relative, text):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "src"
    both = "**Rating**: Buy\n**Target**: 1 delta_pct\n\nBody."
    write(root, "ACME/2025-03-03/reports/final_trade_decision.md", both)
    write(root, "reports/ACME_20250303_101010/5_portfolio/decision.md", both)
    write(root, "BETA/2025-03-03/reports/final_trade_decision.md", "Underweight\n\n## Executive Summary\nTrim.")
    write(root, "reports/GAMMA_20250303_120000/5_portfolio/decision.md", "**Rating: Hold**\n\nKeep.")
    write(root, "DELTA/2025-03-03/reports/final_trade_decision.md",
          "### Neutral Analyst\nI would rate this Sell, but that is analyst talk.\n")
    write(root, "EPS/2025-03-03/reports/final_trade_decision.md", "**Rating**: PARSE_ERROR\n")
    write(root, "ZETA/2025-03-03/reports/final_trade_decision.md", "**Rating**: Buy\n")
    return root


def run(source, tmp_path, summary_html=""):
    summary = backfill.run([str(source)], tmp_path / "out.jsonl", AS_OF, BENCHMARKS,
                           tmp_path / "summary.md", summary_html, closes_for)
    records = {r["ticker"]: r for r in map(json.loads, (tmp_path / "out.jsonl").read_text().splitlines())}
    return summary, records


def test_both_layouts_are_found_and_the_same_run_is_kept_once(source, tmp_path):
    _, records = run(source, tmp_path)
    assert set(records) == {"ACME", "BETA", "GAMMA", "DELTA", "EPS", "ZETA"}
    acme = records["ACME"]
    assert sorted(Path(p).name for p in acme["report_paths"]) == ["decision.md", "final_trade_decision.md"]
    assert acme["source"] == "backfill" and acme["as_of_date"] == "2025-03-03"
    assert records["GAMMA"]["as_of_date"] == "2025-03-03"  # from the timestamped folder name


def test_a_different_rating_on_the_same_day_is_a_separate_record(source, tmp_path):
    write(source, "reports/ACME_20250303_150000/5_portfolio/decision.md", "**Rating**: Sell\n")
    records = backfill.build_records([str(source)], BENCHMARKS)
    assert sorted(r["rating"] for r in records if r["ticker"] == "ACME") == ["Buy", "Sell"]


@pytest.mark.parametrize("text, expected", [
    ("**Rating**: Overweight\n", ("Overweight", "labelled")),
    ("**Rating: Sell**\n", ("Sell", "labelled")),
    ("评级：Hold\n", ("Hold", "labelled")),
    ("Underweight\n\n## Executive Summary\n", ("Underweight", "bare_first_line")),
    ("# Report\n\nThe analyst would Buy.\n", (None, None)),
    ("**Rating**: PARSE_ERROR\n", ("PARSE_ERROR", "labelled")),
    ("\n".join(["filler"] * 30) + "\n**Rating**: Buy\n", (None, None)),  # quoted deep in the body
])
def test_rating_is_read_only_where_it_is_stated(text, expected):
    assert backfill.parse_report(text)[:2] == expected


def test_unparsed_reports_are_kept_with_their_path_and_never_scored(source, tmp_path):
    _, records = run(source, tmp_path)
    for ticker in ("DELTA", "EPS"):
        record = records[ticker]
        assert record["status"] == "UNPARSED" and record["rating"] is None
        assert record["forward"]["status"] == "not_scored"
        assert Path(record["report_paths"][0]).exists()
    assert records["EPS"]["reason"] == "report rating is PARSE_ERROR"


def test_the_entry_is_the_close_after_the_analysis_day_not_the_day_itself():
    result = to_date_return({"as_of_date": "2025-03-03"}, closes_for("ACME"), closes_for("QQQ"), AS_OF)
    assert result["entry_date"] == "2025-03-04" and result["entry_price"] == 100  # not the 90 on the day
    assert to_date_return({"as_of_date": AS_OF}, closes_for("ACME"), closes_for("QQQ"), AS_OF)["status"] == "pending"
    assert to_date_return({"as_of_date": "2025-03-17"}, closes_for("ACME"), closes_for("QQQ"), AS_OF)["status"] == "pending"


def test_to_date_and_excess_returns_match_the_hand_computed_values(source, tmp_path):
    _, records = run(source, tmp_path)
    forward = records["ACME"]["forward"]
    to_date = forward["to_date"]
    assert (to_date["entry_date"], to_date["exit_date"], to_date["trading_days"]) == ("2025-03-04", AS_OF, 10)
    assert to_date["entry_price"] == 100 and to_date["exit_price"] == 110
    assert to_date["return"] == pytest.approx(0.10)
    assert forward["excess_return"]["QQQ"] == pytest.approx(0.10 - (210 / 200 - 1))  # +5%
    assert forward["excess_return"]["SPY"] == pytest.approx(0.10 - (396 / 400 - 1))  # +11%
    five = forward["horizons"]["5"]
    assert five["return"] == pytest.approx(0.05)
    assert five["excess_return"]["QQQ"] == pytest.approx(0.05 - 0.02)
    assert five["excess_return"]["SPY"] == pytest.approx(0.05 - 0.01)
    assert forward["horizons"]["20"]["status"] == "pending"


def test_direction_hits(source, tmp_path):
    _, records = run(source, tmp_path)
    beta = records["BETA"]["forward"]  # fell 20%, benchmarks rose or fell far less
    assert beta["excess_return"]["QQQ"] == pytest.approx(-0.20 - 0.05)
    assert beta["direction_hit"] == {"QQQ": True, "SPY": True}
    assert records["ACME"]["forward"]["direction_hit"] == {"QQQ": True, "SPY": True}  # Buy, excess > 0
    assert records["GAMMA"]["forward"]["direction_hit"] == {"QQQ": None, "SPY": None}  # Hold never counts
    assert direction_hit("Underweight", 0.01) is False and direction_hit("Buy", -0.01) is False
    assert direction_hit("Sell", -0.01) is True and direction_hit("Hold", 0.5) is None


def test_missing_prices_mark_one_record_unavailable_and_leave_the_rest(source, tmp_path):
    summary, records = run(source, tmp_path)
    zeta = records["ZETA"]["forward"]
    assert zeta["status"] == "unavailable" and "ZETA" in zeta["reason"]
    assert records["ACME"]["forward"]["status"] == "complete"
    assert "ZETA" in summary and "未参与打分" in summary


def test_a_ticker_is_not_scored_against_itself(tmp_path):
    root = tmp_path / "src"
    write(root, "QQQ/2025-03-03/reports/final_trade_decision.md", "**Rating**: Buy\n")
    _, records = run(root, tmp_path)
    forward = records["QQQ"]["forward"]
    assert forward["excess_return"]["QQQ"] is None and forward["direction_hit"]["QQQ"] is None
    assert forward["excess_return"]["SPY"] is not None


def test_a_file_date_that_disagrees_with_the_folder_is_used_and_warned(tmp_path):
    root = tmp_path / "src"
    write(root, "ACME/2025-03-04/reports/final_trade_decision.md",
          "**Decision date:** 2025-03-03\n**Rating**: Buy\n")
    (record,) = backfill.build_records([str(root)], BENCHMARKS)
    assert record["as_of_date"] == "2025-03-03" and "differs" in record["warnings"][0]


def test_running_twice_leaves_the_same_records(source, tmp_path):
    run(source, tmp_path)
    first = (tmp_path / "out.jsonl").read_text()
    run(source, tmp_path)
    assert (tmp_path / "out.jsonl").read_text() == first
    ids = [json.loads(line)["run_id"] for line in first.splitlines()]
    assert len(ids) == len(set(ids)) == 6


def test_summary_has_the_rating_table_detail_and_the_caveat(source, tmp_path):
    summary, _ = run(source, tmp_path)
    assert (tmp_path / "summary.md").read_text() == summary
    assert "| Underweight | 1 | -25.00% | -19.00% | 1/1 (100%) | 1/1 (100%) |" in summary
    assert "n/a (Hold 不计命中)" in summary
    assert "| ACME | 2025-03-03 | Buy | 2025-03-04 | 100.00 | +10.00% / 10d | +5.00% | +11.00% |" in summary
    assert "20日" in summary and "pending" in summary
    assert "不构成统计显著的结论" in summary


def test_only_the_track_record_section_of_the_dashboard_changes(source, tmp_path):
    before = "<html>\r\n<body>\r\n<p>固定内容 &amp; table</p>\r\n</body></html>\r\n".encode()
    page = tmp_path / "board.html"
    page.write_bytes(before)
    run(source, tmp_path, str(page))
    first = page.read_bytes()
    start, end = b"<!-- TRACK_RECORD_START -->", b"<!-- TRACK_RECORD_END -->"
    head, rest = first.split(start)
    section, tail = rest.split(end)
    assert (head + tail) == before  # the section is the only addition
    assert b"ACME" in section
    assert Path(f"{page}.bak").read_bytes() == before

    run(source, tmp_path, str(page))  # a second run swaps the section in place
    assert page.read_bytes() == first
    # stale content between existing markers is replaced and the outside stays byte-identical
    page.write_bytes(head + start + b"stale" + end + tail)
    run(source, tmp_path, str(page))
    assert page.read_bytes() == first
    assert Path(f"{page}.bak").read_bytes() == before  # the pre-rewrite copy is not overwritten
