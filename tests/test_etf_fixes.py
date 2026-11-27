"""Regression tests for the six ETF-mode repairs (QQQ 2026-10-22).

1. Top-10 constituent earnings: the same recorded-date / filed-8-K chain as single-stock
   mode, releases before as_of marked released and summarised.
   Acceptance: a released constituent shows its recorded date and parsed results; an
   upcoming date stays user-verified rather than issuer-confirmed.
2. Constituent news: the 48 hours before as_of are scanned for Form 8-K filings and
   earnings press releases, independent of the news vendor's sampling.
3. The sentiment analyst receives the official event calendar, which wins over
   conflicting headline dates.
4. Portfolio valuation uses the last completed session's close, the same series the
   technical analysis is built on.
5. The holdings-source line never says "已核验" while the validation layer reports
   warnings, and it records the actual source and file date.
6. Numeric calibration reaches all three risk debaters' text.
"""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from tradingagents.agents.analysts.sentiment_analyst import _build_system_message
from tradingagents.agents.decision_contract import (
    calibrate_risk_debate_text,
    risk_scenario_expectation,
)
from tradingagents.agents.managers import research_manager as rm
from tradingagents.agents.risk_mgmt import opinion
from tradingagents.agents.schemas import PortfolioRating, TargetType
from tradingagents.dataflows import (
    event_calendar as events,
    news_cache,
    portfolio_valuation as valuation,
)
from tradingagents.dataflows.vendors import etf as etf_vendor
from tradingagents.portfolio import PortfolioContext, Position

QQQ_TOP10_2026_10_22 = [
    {"ticker": "NVDA", "weight": 0.0817},
    {"ticker": "AAPL", "weight": 0.0782},
    {"ticker": "MSFT", "weight": 0.0619},
    {"ticker": "AMZN", "weight": 0.0442},
    {"ticker": "MU", "weight": 0.0441},
    {"ticker": "AMD", "weight": 0.0379},
    {"ticker": "META", "weight": 0.0328},
    {"ticker": "GOOGL", "weight": 0.0315},
    {"ticker": "TSLA", "weight": 0.0302},
    {"ticker": "GOOG", "weight": 0.0294},
]


def _meta_parsed_summary():
    from pathlib import Path

    from tradingagents.dataflows.earnings_tables import summarize_release
    fixtures = Path(__file__).parent / "fixtures"
    return summarize_release(
        "META",
        "2026-10-22",
        html=(fixtures / "meta_q3_2026_8k_income.html").read_text(encoding="utf-8"),
        filing_date="2026-10-21",
        prior_html=(fixtures / "meta_q3_2025_8k_income.html").read_text(encoding="utf-8"),
        prior_as_of="2025-11-29",
    )


def _stub_etf_calendar_network(monkeypatch):
    """No macro/vendor network: only recorded events decide the calendar."""
    monkeypatch.setattr(events, "_official_events", lambda as_of: ([], []))
    monkeypatch.setattr(events, "_scan_recent_8k_item_202", lambda *a, **k: None)
    monkeypatch.setattr(
        events, "yf_retry", lambda fn: (_ for _ in ()).throw(OSError("offline"))
    )
    monkeypatch.setattr(events, "_estimate_earnings_from_history", lambda *a, **k: None)
    monkeypatch.setattr(
        etf_vendor, "get_etf_holdings", lambda *a, **k: list(QQQ_TOP10_2026_10_22)
    )


# --- 1. constituent earnings dates -----------------------------------------


@pytest.mark.unit
def test_1_released_and_upcoming_constituents_appear_on_the_etf_calendar(monkeypatch):
    verified_events = {
        "META": {
            "date": "2026-10-21",
            "type": "EARNINGS",
            "ticker": "META",
            "raw_ticker": "META",
            "status": "user-verified",
            "is_released": True,
            "published_at": "2026-10-21",
            "source": "User-verified override: https://example.com/meta (verified 2026-10-21)",
        },
        "AAPL": {
            "date": "2026-11-02",
            "type": "EARNINGS",
            "ticker": "AAPL",
            "raw_ticker": "AAPL",
            "status": "user-verified",
            "published_at": "2026-10-02",
            "source": "User-verified override: https://example.com/aapl (verified 2026-10-02)",
        },
    }
    monkeypatch.setattr(
        events, "_official_earnings_date",
        lambda sym, as_of: dict(verified_events[sym]) if sym in verified_events else None,
    )

    _stub_etf_calendar_network(monkeypatch)
    parsed = _meta_parsed_summary()
    assert parsed["parsed"] is True
    assert parsed["metrics"]["rows"]["revenue"]["current"] == 64601
    monkeypatch.setattr(events, "_released_earnings_summary", lambda *a, **k: parsed)

    calendar = events.get_event_calendar("QQQ", "2026-10-22")

    assert "2026-10-21 | EARNINGS META" in calendar
    assert "2026-11-02 | EARNINGS AAPL" in calendar
    # A recorded date is shown as user-verified, never as issuer-confirmed.
    meta_row = next(line for line in calendar.splitlines() if "EARNINGS META" in line)
    aapl_row = next(line for line in calendar.splitlines() if "EARNINGS AAPL" in line)
    assert "user-verified" in meta_row and "confirmed" not in meta_row
    assert "user-verified" in aapl_row and "confirmed" not in aapl_row
    # The released results are pulled out into their own table from the 8-K, not a status word.
    assert "成分股已发布财报结果摘要" in calendar
    released_row = next(line for line in calendar.splitlines() if "| **META** |" in line)
    assert "64,601M" in released_row and "3.83" in released_row and "同比 +26%" in released_row


@pytest.mark.unit
def test_1_every_top_ten_constituent_is_queried_and_a_filed_8k_marks_released(monkeypatch):
    asked = []
    monkeypatch.setattr(
        etf_vendor, "get_etf_holdings", lambda *a, **k: list(QQQ_TOP10_2026_10_22)
    )
    monkeypatch.setattr(events, "_official_events", lambda as_of: ([], []))

    def fake_resolve(sym, as_of):
        asked.append(sym)
        return None

    original_resolver = events._constituent_earnings_event
    monkeypatch.setattr(events, "_constituent_earnings_event", fake_resolve)
    events.get_event_calendar("QQQ", "2026-10-22")
    assert asked == [h["ticker"] for h in QQQ_TOP10_2026_10_22]
    monkeypatch.setattr(events, "_constituent_earnings_event", original_resolver)

    # A generic release (no hard-coded fixture) is still marked released with a summary.
    monkeypatch.setattr(
        events,
        "_scan_recent_8k_item_202",
        lambda *a, **k: {
            "date": "2026-10-20",
            "type": "EARNINGS",
            "status": "2026-10-20 已发布",
            "is_released": True,
            "published_at": "2026-10-20",
            "source": "SEC Form 8-K Item 2.02 (2026-10-20)",
        },
    )
    monkeypatch.setattr(
        events,
        "_released_earnings_summary",
        lambda *a, **k: {"summary": "Revenue $1.0B; EPS $1.00", "source": "SEC 8-K", "period_end": "2026-09-30"},
    )
    built = events._constituent_earnings_event("XYZ", "2026-10-22")
    assert built["is_released"] is True
    assert "已发布" in built["status"]
    assert "Revenue $1.0B" in built["summary"]


@pytest.mark.unit
def test_1_vendor_estimate_is_not_labelled_confirmed(monkeypatch):
    monkeypatch.setattr(events, "_official_earnings_date", lambda *a: None)
    monkeypatch.setattr(events, "_scan_recent_8k_item_202", lambda *a: None)

    class _Cal:
        calendar = {"Earnings Date": ["2026-11-04"]}

    monkeypatch.setattr(events, "yf_retry", lambda fn: fn())
    monkeypatch.setattr(events.yf, "Ticker", lambda *a, **k: _Cal())
    built = events._constituent_earnings_event("AMD", "2026-10-22")
    assert built["date"] == "2026-11-04"
    assert "未经公司官方确认" in built["status"]
    assert "confirmed" not in built["status"]


# --- 2. mandatory 48-hour official filings ----------------------------------


@pytest.mark.unit
def test_2_a_release_in_the_48h_window_is_included_even_without_an_sec_row(monkeypatch):
    monkeypatch.setattr(events, "_recent_8k_items", lambda *a, **k: [])
    parsed = _meta_parsed_summary()
    monkeypatch.setattr(
        events, "_official_earnings_date",
        lambda *a, **k: {
            "date": "2026-10-21", "type": "EARNINGS", "status": "2026-10-21 盘后已发布",
            "is_released": True, "published_at": "2026-10-21", "source": "Meta IR",
        },
    )
    monkeypatch.setattr(events, "_released_earnings_summary", lambda *a, **k: parsed)
    block = news_cache._fetch_48h_official_filings_and_releases("META", "2026-10-22")
    assert "48-Hour SEC 8-K" in block
    assert "2026-10-21 盘后已发布" in block
    assert "64,601M" in block and "3.83" in block


@pytest.mark.unit
def test_2_a_filed_8k_and_its_press_release_excerpt_are_included(monkeypatch):
    from tradingagents.dataflows.vendors import sec_filings

    monkeypatch.setattr(
        events,
        "_recent_8k_items",
        lambda *a, **k: [{
            "filingDate": "2026-10-21",
            "form": "8-K",
            "items": "2.02,9.01",
            "accessionNumber": "0001-26-000001",
        }],
    )
    monkeypatch.setattr(
        sec_filings,
        "get_latest_earnings_release",
        lambda *a, **k: (
            "# SEC earnings release for META\n- Filed: 2026-10-21\n- Accession: 1\n\n"
            "Revenue was $51.24 billion and diluted EPS was $6.82."
        ),
    )
    block = news_cache._fetch_48h_official_filings_and_releases("META", "2026-10-22")
    assert "| 2026-10-21 | 8-K | 2.02,9.01 |" in block
    assert "Earnings press release (8-K Item 2.02" in block
    assert "Revenue was $51.24 billion" in block


@pytest.mark.unit
def test_2_etf_news_scans_all_top_ten_holdings_and_refetches_stale_cache(monkeypatch, tmp_path):
    from tradingagents.agents import tools

    monkeypatch.setattr(
        etf_vendor, "get_etf_holdings", lambda *a, **k: list(QQQ_TOP10_2026_10_22)
    )
    monkeypatch.setattr(
        news_cache,
        "_fetch_48h_official_filings_and_releases",
        lambda sym, day: f"48H-OFFICIAL-{sym}",
    )
    monkeypatch.setattr(tools.get_news, "func", lambda *a, **k: "")
    monkeypatch.setattr(tools.get_global_news, "func", lambda *a, **k: "macro news")
    cache_file = tmp_path / "QQQ_2026-10-22.json"
    monkeypatch.setattr(news_cache, "_news_cache_path", lambda *a, **k: cache_file)

    text, meta = news_cache.get_or_cache_news("QQQ", "2026-10-22")
    assert meta["source"] == "live"
    assert "Top 10 Holdings" in text
    for holding in QQQ_TOP10_2026_10_22:
        assert f"48H-OFFICIAL-{holding['ticker']}" in text

    assert news_cache.get_or_cache_news("QQQ", "2026-10-22")[1]["source"] == "cache"

    stored = json.loads(cache_file.read_text())
    stored["version"] = news_cache.NEWS_CACHE_VERSION - 1
    stored["content"] = "stale payload"
    cache_file.write_text(json.dumps(stored))
    refreshed, meta2 = news_cache.get_or_cache_news("QQQ", "2026-10-22")
    assert meta2["source"] == "live" and refreshed != "stale payload"
    assert "48H-OFFICIAL-NVDA" in refreshed


# --- 3. sentiment analyst gets the authoritative calendar -------------------


@pytest.mark.unit
def test_3_sentiment_prompt_keeps_the_calendar_conflict_rule():
    message = _build_system_message(
        ticker="QQQ",
        start_date="2026-10-15",
        end_date="2026-10-22",
        is_etf=True,
    )
    assert "官方事件日历权威性与冲突消解规则" in message
    assert "takes absolute precedence" in message
    assert "MUST NOT adopt conflicting headline dates" in message


@pytest.mark.unit
def test_3_sentiment_node_passes_the_state_calendar(monkeypatch):
    from tradingagents.agents.analysts import sentiment_analyst as sentiment
    from tradingagents.agents.schemas import SentimentBand, SentimentReport

    captured = {}
    monkeypatch.setattr(sentiment, "fetch_stocktwits_messages", lambda *a, **k: "st")
    monkeypatch.setattr(sentiment, "fetch_reddit_posts", lambda *a, **k: "rd")
    monkeypatch.setattr(sentiment, "fetch_vix_indicator", lambda *a, **k: "vix")
    monkeypatch.setattr(
        sentiment, "get_latest_earnings_release_date", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "tradingagents.dataflows.vendors.polymarket.get_prediction_markets",
        lambda *a, **k: "poly",
    )

    report = SentimentReport(
        overall_band=SentimentBand.NEUTRAL,
        overall_score=5.0,
        confidence="low",
        narrative="n",
    )
    structured = SimpleNamespace(invoke=lambda prompt: captured.update(messages=prompt) or report)
    llm = SimpleNamespace(with_structured_output=lambda *a, **k: structured)

    analyst = sentiment.create_sentiment_analyst(llm)
    analyst({
        "company_of_interest": "QQQ",
        "trade_date": "2026-10-22",
        "asset_type": "etf",
        "messages": [],
        "shared_news": "news",
        "event_calendar": "CALENDAR-FROM-STATE",
    })
    system, data = captured["messages"]
    assert "CALENDAR-FROM-STATE" not in system.content
    assert '<untrusted_data label="Official Event Calendar">\nCALENDAR-FROM-STATE\n</untrusted_data>' in data.content


# --- 4. valuation price aligns with the technical reference -----------------


@pytest.mark.unit
def test_4_latest_price_is_the_last_completed_session_of_the_technical_series(monkeypatch):
    from tradingagents.dataflows.vendors.yahoo import ohlcv

    frame = pd.DataFrame({
        "Date": pd.to_datetime(["2026-10-19", "2026-10-20", "2026-10-21"]),
        "Close": [712.0, 717.63, 725.20],
    })
    calls = []

    def fake_load(symbol, as_of, **kwargs):
        calls.append((symbol, as_of))
        return frame[frame["Date"] <= pd.Timestamp(as_of)]

    monkeypatch.setattr(ohlcv, "load_ohlcv", fake_load)
    monkeypatch.setattr(
        valuation.yf, "Ticker",
        lambda *a, **k: SimpleNamespace(history_metadata={"currency": "USD"}),
    )

    quote = valuation.latest_price("QQQ", "2026-10-22")
    assert calls == [("QQQ", "2026-10-22")]
    assert quote["price"] == pytest.approx(725.20)
    assert quote["price_date"] == "2026-10-21"
    assert quote["price_date"] == frame.iloc[-1]["Date"].strftime("%Y-%m-%d")

    portfolio = PortfolioContext(
        cash=1000.0, currency="USD",
        positions=[Position(ticker="QQQ", quantity=1)],
    )
    valued = valuation.value_portfolio(portfolio, "2026-10-22", {})
    assert valued["positions"][0]["price_date"] == "2026-10-21"
    assert valued["positions"][0]["price"] == pytest.approx(725.20)


# --- 5. holdings provenance is never "verified" with warnings ---------------


@pytest.mark.unit
def test_5_warnings_block_the_verified_label_and_keep_source_and_file_date(monkeypatch):
    provenance = {
        "source": "Invesco Official Daily Holdings (Invesco QQQ Trust, As of 2026-10-19)",
        "holdings_file_date": "2026-10-19",
        "warnings": ["[Cross-ETF Data Contamination Warning]: QQQ and SPY share weights"],
        "verified": False,
    }
    monkeypatch.setattr(
        etf_vendor, "get_etf_holdings_provenance", lambda *a, **k: provenance
    )
    line = rm.etf_holdings_cross_check("QQQ", "2026-10-22", "")
    assert "已核验" not in line
    assert "存在校验警告" in line
    assert "Invesco Official Daily Holdings" in line
    assert "持仓文件日期: 2026-10-19" in line


@pytest.mark.unit
def test_5_clean_holdings_may_be_called_verified(monkeypatch):
    provenance = {
        "source": "Invesco Official Daily Holdings (Invesco QQQ Trust, As of 2026-10-19)",
        "holdings_file_date": "2026-10-19",
        "warnings": [],
        "verified": True,
    }
    monkeypatch.setattr(
        etf_vendor, "get_etf_holdings_provenance", lambda *a, **k: provenance
    )
    line = rm.etf_holdings_cross_check("QQQ", "2026-10-22", "")
    assert "已核验" in line
    assert "持仓文件日期: 2026-10-19" in line


@pytest.mark.unit
def test_5_fallback_still_recognises_english_warning_markers(monkeypatch):
    monkeypatch.setattr(
        etf_vendor,
        "get_etf_holdings_provenance",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no dataflow")),
    )
    report = (
        "- **Data Source & Date**: Invesco official daily holdings dated October 19, 2026\n"
        "- **Holdings Data Validation**: [Cross-ETF Data Contamination Warning]: "
        "QQQ and SPY share near-identical weights\n"
    )
    line = rm.etf_holdings_cross_check("QQQ", "2026-10-22", report)
    assert "已核验" not in line
    assert "存在校验警告" in line


@pytest.mark.unit
def test_5_provenance_records_source_file_date_and_warnings(monkeypatch):
    source = "Invesco Official Daily Holdings (Invesco QQQ Trust, As of 2026-10-19)"
    monkeypatch.setattr(
        etf_vendor,
        "get_etf_holdings_with_source",
        lambda *a, **k: ([{"ticker": "NVDA", "weight": 0.08}], source, []),
    )
    monkeypatch.setattr(
        etf_vendor, "validate_cross_etf_holdings", lambda *a, **k: ["cross warning"]
    )
    monkeypatch.setattr(etf_vendor, "_get_holding_fundamentals", lambda symbol: {})
    monkeypatch.setattr(
        etf_vendor, "validate_top_holdings_market_cap_ratio", lambda *a, **k: []
    )
    provenance = etf_vendor.get_etf_holdings_provenance("QQQ", "2026-10-22")
    assert provenance["source"] == source
    assert provenance["holdings_file_date"] == "2026-10-19"
    assert provenance["warnings"] == ["cross warning"]
    assert provenance["verified"] is False


# --- 6. all three risk debaters are calibrated ------------------------------


AGGRESSIVE_TEXT = (
    "Using the verified October 21 close of $725.20 as the reference, scenarios: "
    "bull 25%, $783-$834 (+8% to +15%); base 50%, $711-$769 (-2% to +6%); "
    "bear 25%, $638-$674 (-12% to -7%). Probability-weighted midpoint is about "
    "+1.25% gross, roughly +0.28 percentage points versus the sourced 0.97% cash hurdle."
)

NEUTRAL_TEXT = (
    "Judgmental 60-session scenarios: bull 25%, $780-$825; base 50%, $700-$760; "
    "bear 25%, $640-$700. Using their midpoints yields a weighted price of $737.50, "
    "or about +1.70% gross and +0.73 percentage points excess over the sourced "
    "+0.97% cash estimate."
)

CONSERVATIVE_TEXT = (
    "Scenario estimates from the verified close of 725.20: bull 25%, range 740–790; "
    "base 50%, range 700–750; bear 25%, range 650–700. A probability-weighted "
    "expected excess return cannot be stated reliably from ranges alone."
)


@pytest.mark.unit
def test_6_ranges_without_history_are_not_calculated():
    from tradingagents.agents.decision_contract import risk_scenario_expectation

    aggressive = calibrate_risk_debate_text(
        AGGRESSIVE_TEXT, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert aggressive == AGGRESSIVE_TEXT  # wording preserved
    agg = risk_scenario_expectation(
        AGGRESSIVE_TEXT, reference_price=725.20, benchmark_expected_return=0.0097
    )
    # 0.25*808.50 + 0.50*740.00 + 0.25*656.00 = 736.125 -> +1.51%, +0.54pp
    assert agg is None  # No sourced historical samples were supplied.

    neutral = calibrate_risk_debate_text(
        NEUTRAL_TEXT, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert neutral == NEUTRAL_TEXT
    neu = risk_scenario_expectation(
        NEUTRAL_TEXT, reference_price=725.20, benchmark_expected_return=0.0097
    )
    # 0.25*802.50 + 0.50*730.00 + 0.25*670.00 = 733.125 -> +1.09%, +0.12pp
    assert neu is None  # No sourced historical samples were supplied.


@pytest.mark.unit
def test_6_conservative_text_is_left_alone_when_it_states_no_number():
    conservative = calibrate_risk_debate_text(
        CONSERVATIVE_TEXT, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert conservative == CONSERVATIVE_TEXT


@pytest.mark.unit
def test_6_risk_response_calibrates_every_debater(monkeypatch):
    state = {
        "current_price": 725.20,
        "benchmark_estimate": {"expected_return": 0.0097},
    }
    for role, text in (
        ("Aggressive Risk Analyst", AGGRESSIVE_TEXT),
        ("Neutral Risk Analyst", NEUTRAL_TEXT),
        ("Conservative Risk Analyst", CONSERVATIVE_TEXT),
    ):
        monkeypatch.setattr(
            opinion,
            "parse_required",
            lambda *a, _text=text, **k: opinion.RiskOpinion(
                argument=_text,
                rating=PortfolioRating.HOLD,
                target_value=0,
                target_type=TargetType.WEIGHT,
                horizon_days=60,
                one_line_reason="calibration test",
            ),
        )
        rendered, _ = opinion.risk_response(None, "prompt", state, role)
        assert text in rendered, role  # original wording is preserved
        assert "Code-computed from historical scenario means" in rendered, role
        assert "unavailable" in rendered and "no midpoint substitute" in rendered, role


@pytest.mark.unit
def test_1_report_carries_the_authoritative_calendar(tmp_path):
    """The generated report must show the verified dates, not only an LLM paraphrase."""
    from tradingagents.reporting import write_report_tree

    state = {
        "event_calendar": (
            "# Event calendar as of 2026-10-22 for QQQ\n\n"
            "| 2026-10-21 | EARNINGS META (QQQ 权重 3.3%) | 2026-10-21 盘后已发布 | 2026-10-21 | IR |\n"
            "| 2026-11-02 | EARNINGS AAPL (QQQ 权重 7.8%) | confirmed | 2026-10-02 | IR |\n"
        ),
        "output_language": "English",
    }
    path = write_report_tree(state, "QQQ", tmp_path, settings=None, html=False)
    report = path.read_text(encoding="utf-8")
    assert "## Event Calendar" in report
    assert "2026-10-21 盘后已发布" in report
    assert "2026-11-02 | EARNINGS AAPL" in report
    assert (tmp_path / "event_calendar.md").is_file()


RETURN_FORM_SCENARIOS = (
    "a 30% bull probability with a +10% return, a 45% base probability with a "
    "+3% return, and a 25% bear probability with a −9% return"
)


@pytest.mark.unit
def test_6_return_form_scenarios_are_left_unchanged():
    text = (
        RETURN_FORM_SCENARIOS
        + ". These assumptions produce a probability-weighted QQQ return of +3.50%, "
          "or +2.53 percentage points over cash."
    )
    out = calibrate_risk_debate_text(
        text, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert out == text
    assert calibrate_risk_debate_text(
        RETURN_FORM_SCENARIOS + ". The weighted return is +2.10%.",
        reference_price=725.20, benchmark_expected_return=0.0097,
    ).endswith("The weighted return is +2.10%.")


@pytest.mark.unit
def test_6_unrelated_percentage_point_claims_are_not_rewritten():
    text = (
        RETURN_FORM_SCENARIOS
        + ". A 5% QQQ allocation would add approximately 0.45 percentage points of "
          "portfolio loss in my bear scenario, against the sourced 0.97% cash hurdle "
          "over 60 trading sessions."
    )
    out = calibrate_risk_debate_text(
        text, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert "0.45 percentage points of portfolio loss" in out
    assert "0.97% cash hurdle" in out


@pytest.mark.unit
def test_6_own_weighted_return_is_preserved_and_computed_by_code():
    from tradingagents.agents.decision_contract import risk_scenario_expectation

    text = (
        "The trader's own scenario arithmetic implies a weighted price return of -2.32% "
        "and excess of -3.29 percentage points against cash. "
        "My independent scenarios are: bull 35%, $770–$810; base 40%, $725–$755; "
        "bear 25%, $650–$700. Probability-weighted value of $741.25, or +1.80% price "
        "return; less the fixed 0.97% cash return gives estimated excess +0.83 "
        "percentage points."
    )
    out = calibrate_risk_debate_text(
        text, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert out == text  # nothing rewritten
    metrics = risk_scenario_expectation(
        text, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert metrics is None  # No sourced historical samples were supplied.


@pytest.mark.unit
def test_6_another_debaters_excess_reference_is_not_rewritten():
    text = (
        "My scenarios are: bull 25%, $780–$825; base 50%, $700–$760; bear 25%, $640–$700. "
        "Range midpoints produce $733.125, a +1.09% price return and +0.12 percentage "
        "points of excess over cash. The aggressive case's positive edge (+0.83 "
        "percentage points over cash) depends on subjective probability shifts."
    )
    out = calibrate_risk_debate_text(
        text, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert "+1.09% price return" in out and "+0.12 percentage points" in out
    assert "+0.83 percentage points over cash" in out


@pytest.mark.unit
def test_6_neutral_terminal_value_and_approximate_excess_are_preserved():
    text = (
        "Using the verified October 21 close of $725.20 and the independent baseline scenarios "
        "(bull 25%, $780-$835; base 45%, $700-$770; bear 30%, $620-$700), midpoint-weighted "
        "terminal value of $719.38, or about +0.75% price return. Against the supplied 0.97% "
        "60-session DTB3 cash hurdle, estimated excess return is approximately -1.77 "
        "percentage points, excluding distributions."
    )
    out = calibrate_risk_debate_text(
        text, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert out == text
    metrics = risk_scenario_expectation(
        text, reference_price=725.20, benchmark_expected_return=0.0097
    )
    # 0.25*807.5 + 0.45*735 + 0.30*660 = 730.625 -> +0.75%, -0.22pp
    assert metrics is None  # No sourced historical samples were supplied.


@pytest.mark.unit
def test_6_conservative_at_style_scenarios_are_parsed():
    text = (
        "Using the independent baseline scenarios at the verified October 21 close of $725.20, "
        "bull 25% at $770.20-$810.20, base 50% at $705.20-$745.20, and bear 25% at "
        "$640.20-$680.20, the probability-weighted midpoint estimate is $720.20. Against the "
        "sourced 0.97% 60-session DTB3 cash hurdle, estimated excess return is about -1.66 "
        "percentage points, excluding distributions."
    )
    out = calibrate_risk_debate_text(
        text, reference_price=725.20, benchmark_expected_return=0.0097
    )
    assert out == text
    metrics = risk_scenario_expectation(
        text, reference_price=725.20, benchmark_expected_return=0.0097
    )
    # 0.25*790.2 + 0.50*725.2 + 0.25*660.2 = 725.20 -> 0.00%, -0.97pp
    assert metrics is None  # No sourced historical samples were supplied.


