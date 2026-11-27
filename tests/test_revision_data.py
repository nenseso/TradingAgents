import logging
import sqlite3

from tradingagents.agents.risk_mgmt.opinion import record_opinion
from tradingagents.dataflows import news_coverage, social_baseline
from tradingagents.dataflows.config import run_config
from tradingagents.dataflows.earnings_dates import check_earnings_date
from tradingagents.dataflows.earnings_remarks import get_earnings_remarks, remark_links
from tradingagents.dataflows.peer_entities import peers_for
from tradingagents.graph.conditional_logic import ConditionalLogic


def test_estimated_earnings_suspicious_for_holiday_weekend_or_seasonal_outlier():
    assert check_earnings_date("2025-12-25", [])["status"] == "suspicious"
    assert check_earnings_date("2025-12-20", [])["status"] == "suspicious"
    history = ["2021-12-16", "2022-12-15", "2023-12-14", "2024-12-18"]
    result = check_earnings_date("2025-12-03", history)
    assert result["status"] == "suspicious" and result["seasonal_expected_date"].startswith(
        "2025-12-"
    )


def test_stocktwits_records_each_run_and_never_backfills_history(tmp_path, monkeypatch):
    monkeypatch.setattr(social_baseline, "get_current_date", lambda: "2025-06-01")
    cfg = {"data_cache_dir": str(tmp_path)}
    with run_config(cfg):
        social_baseline.observed_baseline("ABC", "2025-06-01", 7, 3)
        social_baseline.observed_baseline("ABC", "2025-06-01", 8, 2)
        social_baseline.observed_baseline("ABC", "2025-05-01", 9, 1)
    with sqlite3.connect(tmp_path / "stocktwits/sentiment.sqlite3") as db:
        rows = db.execute("SELECT sample_date,bullish,bearish,ratio FROM observations").fetchall()
    assert rows == [("2025-06-01", 7, 3, 0.7), ("2025-06-01", 8, 2, 0.8)]


def test_default_memory_peers_and_news_body_metrics(tmp_path, monkeypatch, caplog):
    assert {"Samsung Electronics", "SK hynix", "CXMT", "SanDisk", "WDC"} <= set(peers_for("MU", {}))
    from datetime import datetime

    rows = [
        {
            "title": "Results",
            "summary": "",
            "link": "https://example.com/a",
            "publisher": "issuer",
            "pub_date": datetime(2025, 6, 1),
        },
        {
            "title": "Guidance",
            "summary": "source detail",
            "link": "https://example.com/b",
            "publisher": "issuer",
            "pub_date": datetime(2025, 6, 1),
        },
    ]
    monkeypatch.setattr(news_coverage, "_fetch_articles", lambda *a: (rows, []))
    monkeypatch.setattr(news_coverage, "is_historical", lambda *a: False)
    monkeypatch.setattr(news_coverage, "_body", lambda *a: "")
    with caplog.at_level(logging.INFO), run_config({"data_cache_dir": str(tmp_path)}):
        text = news_coverage.get_news_coverage("ABC", "2025-06-01")
    assert "full_text_success_rate=0.0%" in caplog.text
    assert "headline_only_count=1" in caplog.text and "summaries=1" in text


def test_remarks_only_use_date_verified_documents(monkeypatch, tmp_path):
    from tradingagents.dataflows import earnings_remarks

    filing = '<a href="remarks.htm">Prepared remarks</a>'
    assert remark_links(filing, "https://www.sec.gov/Archives/issuer/release.htm") == [
        "https://www.sec.gov/Archives/issuer/remarks.htm"
    ]
    monkeypatch.setattr(
        earnings_remarks,
        "_fetch_document",
        lambda *a: (
            "<p>Gross margin outlook: stable.</p><p>Capital expenditures will rise.</p>",
            None,
        ),
    )
    with run_config({"data_cache_dir": str(tmp_path)}):
        text = get_earnings_remarks(
            "ABC",
            "2025-06-01",
            filing,
            "https://www.sec.gov/Archives/issuer/release.htm",
            "2025-05-01",
        )
        withheld = get_earnings_remarks(
            "ABC",
            "2025-06-01",
            '<a href="https://ir.example.com/remarks.htm">Prepared remarks</a>',
            "https://www.sec.gov/Archives/issuer/release.htm",
            "2025-05-01",
        )
    assert "Gross margin outlook" in text and "Capital expenditures" in text
    assert "withheld" in withheld and "Gross margin outlook" not in withheld


def vote(value=1):
    return {
        "rating": "Hold",
        "target_type": "shares",
        "target_value": value,
        "horizon_days": 60,
        "one_line_reason": "配置合理",
    }


def test_consensus_requires_complete_round_and_same_target():
    state = {"current_position_quantity": 1, "evaluation_horizon_days": 60}
    debate = {"count": 1, "recommendations": {}}
    for i, role in enumerate(("Aggressive", "Conservative", "Neutral"), 1):
        debate["count"] = i
        debate = record_opinion(debate, role, vote(), state)
    assert debate["consensus"] is True
    assert (
        ConditionalLogic().should_continue_risk_analysis({"risk_debate_state": debate})
        == "Portfolio Manager"
    )
    debate["count"] = 4
    debate = record_opinion(debate, "Aggressive", vote(2), state)
    assert debate["consensus"] is False
    debate["count"] = 6
    debate = record_opinion(debate, "Neutral", None, state)
    assert debate["consensus"] is False


def test_different_short_targets_are_not_consensus_just_because_shorts_are_disabled():
    state = {"current_position_quantity": 0, "execution_config": {"allow_short": False}}
    votes = {
        "Aggressive": {**vote(), "target_value": -1},
        "Conservative": {**vote(), "target_value": -2},
    }
    debate = record_opinion(
        {"count": 3, "recommendations": votes}, "Neutral", {**vote(), "target_value": -3}, state
    )
    assert debate["consensus"] is False


def test_printed_prepared_remarks_publication_date_is_accepted():
    from tradingagents.dataflows.earnings_remarks import _published

    assert _published("Prepared Remarks\nMay 01, 2025\nGross margin guidance.") == "2025-05-01"
    assert _published("PDF CreationDate: D:20250501\nSome financial table") is None


def test_issuer_event_page_has_a_dated_call():
    from tradingagents.dataflows.earnings_remarks import _published

    html = """<title>2026 Q3 Earnings Call</title>
        <span class="evergreen-event-date-time-text">October 28, 2026 1:30 PM PT</span>
        <p>Operator: Welcome to the call.</p>"""
    assert _published(html) == "2026-10-28"


def test_prepared_remarks_can_be_found_via_primary_8k(monkeypatch, tmp_path):
    from tradingagents.dataflows import earnings_remarks
    from tradingagents.dataflows.vendors import sec_filings

    base = "https://www.sec.gov/Archives/edgar/data/1/000000000125000001/"

    def fetch(url, name):
        if url.endswith("-index.html"):
            return '<table><tr><td>Current report</td><td><a href="primary.htm">primary.htm</a></td><td>8-K</td></tr></table>'
        return '<a href="remarks.htm">Prepared remarks</a>'

    monkeypatch.setattr(sec_filings, "_fetch_text", fetch)
    monkeypatch.setattr(
        earnings_remarks, "_fetch_document", lambda *a: ("Gross margin guidance: steady.", None)
    )
    with run_config({"data_cache_dir": str(tmp_path)}):
        text = get_earnings_remarks(
            "ABC", "2025-06-01", "<p>Earnings release</p>", base + "release.htm", "2025-05-01"
        )
    assert "remarks.htm" in text and "Gross margin guidance" in text


def test_legacy_baseline_import_is_once_even_with_bad_rows(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(social_baseline, "get_current_date", lambda: "2025-06-01")
    folder = tmp_path / "stocktwits"
    folder.mkdir()
    (folder / "ABC.json").write_text(
        json.dumps(
            [
                {
                    "date": "2025-01-01",
                    "observed_at": "2025-01-01",
                    "ratio": 0.5,
                    "labeled_count": 20,
                },
                {"date": "bad"},
            ]
        )
    )
    with run_config({"data_cache_dir": str(tmp_path)}):
        social_baseline.observed_baseline("ABC", "2025-05-01", 7, 3)
        social_baseline.observed_baseline("ABC", "2025-05-01", 7, 3)
    with sqlite3.connect(folder / "sentiment.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM observations").fetchone()[0] == 1
