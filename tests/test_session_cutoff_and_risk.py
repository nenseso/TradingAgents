"""Offline T16-A acceptance tests with fictional prices and a frozen clock."""

import json
import os
from datetime import datetime
from math import sqrt
from statistics import stdev
from types import SimpleNamespace
from unittest.mock import Mock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from langgraph.graph import END, START, StateGraph

from tradingagents import benchmark
from tradingagents.agents.state import AgentState
from tradingagents.compute.risk import compute_single_asset_diagnostics
from tradingagents.compute.series import adjacent_session_returns
from tradingagents.dataflows import (
    adjusted_series,
    portfolio_valuation,
    reference_price,
    session_cutoff,
)
from tradingagents.dataflows.config import run_config
from tradingagents.dataflows.vendors.alpha_vantage import stock as alpha_vantage
from tradingagents.dataflows.vendors.yahoo import ohlcv
from tradingagents.graph import trading_graph
from tradingagents.graph.checkpointer import checkpoint_step, get_checkpointer, thread_id
from tradingagents.graph.propagation import Propagator
from tradingagents.portfolio import PortfolioContext

pytestmark = pytest.mark.unit
TICKER = "ACME"
EARLY_DAY = "2026-11-27"
PRIOR_CLOSE = "2026-11-25"


def ny_time(local):
    return datetime.fromisoformat(local).replace(tzinfo=ZoneInfo("America/New_York")).astimezone(ZoneInfo("UTC"))


def bars(rows):
    days, prices = zip(*rows, strict=True)
    return pd.DataFrame(
        {"Open": prices, "High": prices, "Low": prices, "Close": prices, "Volume": 100},
        index=pd.DatetimeIndex(days, name="Date", tz="America/New_York"),
    )


@pytest.fixture(autouse=True)
def clean_reference_cache():
    reference_price.clear_reference_cache()
    yield
    reference_price.clear_reference_cache()


@pytest.fixture
def vendor(monkeypatch, tmp_path):
    """Ignore the requested end deliberately so consumer-side bounds are exercised."""
    frame = bars([
        ("2026-11-23", 98), ("2026-11-24", 99), (PRIOR_CLOSE, 100), (EARLY_DAY, 110),
        ("2026-11-30", 999),
    ])
    feed = SimpleNamespace(frame=frame, now=ny_time(f"{EARLY_DAY}T14:00:00"), calls=[])
    for module in (ohlcv, adjusted_series, reference_price, portfolio_valuation, trading_graph, session_cutoff):
        monkeypatch.setattr(module, "utc_now", lambda: feed.now)

    class OfflineTicker:
        history_metadata = {"currency": "USD", "exchangeTimezoneName": "America/New_York"}

        def __init__(self, ticker):
            assert ticker == TICKER

        def history(self, **kwargs):
            feed.calls.append(kwargs)
            return feed.frame.copy()

    monkeypatch.setattr(ohlcv.yf, "Ticker", OfflineTicker)
    monkeypatch.setattr(alpha_vantage, "get_stock", Mock(return_value=""))
    feed.adjusted_cache = tmp_path / "ACME-YFin-adj-v1.json"
    feed.ohlcv_cache = tmp_path / "ACME-YFin-data.csv"
    with run_config({"data_cache_dir": str(tmp_path)}):
        yield feed


@pytest.mark.parametrize(("as_of", "clock", "market_state", "expected"), [
    ("2026-11-25", "2026-11-30T11:00:00", "regular", "2026-11-24"),
    (PRIOR_CLOSE, "2026-11-25T08:00:00", "pre", "2026-11-24"),
    (PRIOR_CLOSE, "2026-11-25T15:59:59", "regular", "2026-11-24"),
    (PRIOR_CLOSE, "2026-11-25T16:00:00", "post", PRIOR_CLOSE),
    (EARLY_DAY, "2026-11-27T08:00:00", "pre", PRIOR_CLOSE),
    (EARLY_DAY, "2026-11-27T12:30:00", "regular", PRIOR_CLOSE),
    (EARLY_DAY, "2026-11-27T14:00:00", "post", EARLY_DAY),
    ("2026-11-28", "2026-11-28T10:00:00", "closed", EARLY_DAY),
    ("2026-11-26", "2026-11-26T14:00:00", "closed", PRIOR_CLOSE),
])
def test_t16a1_all_price_paths_observe_the_frozen_xnys_cutoff(
    monkeypatch, vendor, as_of, clock, market_state, expected,
):
    vendor.now = ny_time(clock)
    cutoff = session_cutoff.resolve_xnys_cutoff(as_of, vendor.now)
    assert cutoff.session_state == market_state
    assert cutoff.expected_completed_session == expected
    if as_of == EARLY_DAY:
        assert cutoff.session_close_utc == ny_time(f"{EARLY_DAY}T13:00:00")
    reference = reference_price.get_reference_price(TICKER, as_of, now_utc=vendor.now)
    assert reference.price_date == reference.expected_session == expected
    primary = portfolio_valuation.latest_price(TICKER, as_of, now_utc=vendor.now)
    assert primary["price_date"] == expected
    monkeypatch.setattr(reference_price, "get_reference_price", Mock(side_effect=ValueError("no reference")))
    fallback = portfolio_valuation.latest_price(TICKER, as_of, now_utc=vendor.now)
    assert fallback["price_date"] == expected
    assert "auto_adjust=False" in fallback["source"]

    adjusted = adjusted_series.load_adjusted_series(TICKER, as_of, now_utc=vendor.now, asset_type="etf")
    assert adjusted.coverage_through == adjusted.cutoff_date == expected
    assert all(day <= expected for day in adjusted.dates)


def test_t16a1_calendar_failure_is_explicit_and_conservative(vendor, monkeypatch):
    vendor.now = ny_time("2026-11-25T18:00:00")
    monkeypatch.setattr(session_cutoff, "xnys_calendar", Mock(side_effect=RuntimeError("offline calendar")))
    cutoff = session_cutoff.resolve_xnys_cutoff(PRIOR_CLOSE, vendor.now)
    assert not cutoff.calendar_available
    assert cutoff.session_close_utc is None
    assert cutoff.expected_completed_session == "2026-11-24"
    reference = reference_price.get_reference_price(TICKER, PRIOR_CLOSE, now_utc=vendor.now)
    assert reference.price_date == "2026-11-24"
    assert reference.degraded and "calendar unavailable" in reference.degradation_note
    monkeypatch.setattr(reference_price, "get_reference_price", Mock(side_effect=ValueError("no reference")))
    fallback = portfolio_valuation.latest_price(TICKER, PRIOR_CLOSE, now_utc=vendor.now)
    assert fallback["price_date"] == "2026-11-24" and fallback["degraded"]
    with pytest.raises(ValueError, match="XNYS calendar unavailable"):
        adjusted_series.load_adjusted_series(TICKER, PRIOR_CLOSE, now_utc=vendor.now)


@pytest.mark.parametrize(("ticker", "asset_type"), [
    ("0700.HK", "stock"), ("BTC-USD", "stock"), ("ACME", "crypto"), ("ACME=F", "stock"), ("^ACME", "stock"),
])
def test_t16a1_non_xnys_symbols_are_refused_before_data_fetch(vendor, ticker, asset_type):
    assert not session_cutoff.is_supported_xnys_instrument(ticker, asset_type)[0]
    with pytest.raises(ValueError, match="US equities and US-listed ETFs"):
        adjusted_series.load_adjusted_series(ticker, EARLY_DAY, now_utc=vendor.now, asset_type=asset_type)
    assert vendor.calls == []


def test_t16a2_missing_expected_bar_never_falls_forward(vendor):
    vendor.now = ny_time("2026-11-30T10:30:00")
    vendor.frame = bars([("2026-11-23", 100), (PRIOR_CLOSE, 150), (EARLY_DAY, 999)])
    chosen = reference_price.get_reference_price(TICKER, PRIOR_CLOSE, now_utc=vendor.now)
    assert chosen.expected_session == "2026-11-24"
    assert chosen.price_date == "2026-11-23"
    assert chosen.price == 100
    assert chosen.degraded and chosen.source == f"Fallback earlier completed close — {ohlcv.YAHOO_ADJUSTED_CLOSE}"
    assert "unadjusted" not in chosen.source.lower()


@pytest.mark.parametrize(("secondary", "source", "value"), [
    ("", ohlcv.YAHOO_ADJUSTED_CLOSE, 110),
    ("timestamp,close,adjusted_close\n2026-11-27,110,109.5", "Alpha Vantage adjusted daily close", 109.5),
    ("timestamp,close\n2026-11-27,110", "Alpha Vantage raw daily close", 110),
    ("fresh", f"{ohlcv.YAHOO_UNADJUSTED_CLOSE} (fresh request)", 110),
])
def test_t16a2_source_matches_the_selected_bar(vendor, monkeypatch, secondary, source, value):
    if secondary:
        full = vendor.frame
        vendor.frame = full[full.index.date < pd.Timestamp(EARLY_DAY).date()]
        alpha_vantage.get_stock.return_value = "" if secondary == "fresh" else secondary
        if secondary == "fresh":
            original = ohlcv.yf.Ticker

            def ticker(symbol):
                company = original(symbol)
                history = company.history

                def fill_raw(**kwargs):
                    request = history(**kwargs)
                    return full.copy() if not kwargs["auto_adjust"] else request

                company.history = fill_raw
                return company

            monkeypatch.setattr(ohlcv.yf, "Ticker", ticker)
    price = reference_price.get_reference_price(TICKER, EARLY_DAY, now_utc=vendor.now)
    assert price.price == value
    assert price.price_date == EARLY_DAY and price.source == source


def test_t16a2_raw_patch_keeps_its_source(vendor, monkeypatch):
    vendor.now = ny_time("2026-11-27T12:30:00")
    vendor.frame.loc[PRIOR_CLOSE, "Close"] = None
    from tradingagents.dataflows.vendors.alpha_vantage import common

    monkeypatch.setattr(common, "get_api_keys", lambda: ["fictional"])
    monkeypatch.setattr(common, "_make_api_request", Mock(
        return_value="timestamp,open,high,low,close,volume\n2026-11-25,100,101,98,100,50",
    ))
    with run_config({"data_cache_dir": str(vendor.ohlcv_cache.parent),
                     "data_vendors": {"core_stock_apis": "alpha_vantage"}}):
        quote = reference_price.get_reference_price(TICKER, "2026-11-26", now_utc=vendor.now)
    assert quote.price == 100 and quote.source == "Alpha Vantage raw daily close (OHLCV patch)"


def write_adjusted_cache(vendor, request_time, *, price_basis=adjusted_series.PRICE_BASIS, source_ok=True):
    payload = {
        "schema_version": 1, "ticker": TICKER, "price_basis": price_basis, "vendor": "yahoo",
        "request_started_utc": request_time.isoformat(), "fetched_at_utc": request_time.isoformat(),
        "cutoff_date": EARLY_DAY, "source_ok": source_ok,
        "bars": [{"date": PRIOR_CLOSE, "close": 100}, {"date": EARLY_DAY, "close": 5}],
    }
    vendor.adjusted_cache.write_text(json.dumps(payload), encoding="utf-8")


def stamp(path, moment):
    os.utime(path, (moment.timestamp(), moment.timestamp()))


def test_t16a3_preclose_caches_expire_and_postclose_caches_are_reused(vendor):
    vendor.now = ny_time(f"{EARLY_DAY}T12:55:00")
    pre = vendor.now
    earlier = reference_price.get_reference_price(TICKER, EARLY_DAY, now_utc=pre)
    assert earlier.price_date == PRIOR_CLOSE
    stamp(vendor.ohlcv_cache, pre)
    # A valid price is still a partial bar if its request started before close.
    write_adjusted_cache(vendor, pre)
    calls_before_close = len(vendor.calls)
    vendor.frame.loc[EARLY_DAY, "Close"] = 113

    vendor.now = ny_time(f"{EARLY_DAY}T13:01:00")
    later = reference_price.get_reference_price(TICKER, EARLY_DAY, now_utc=vendor.now)
    assert later.price_date == EARLY_DAY and later.price == 113
    assert later.session_status == "post" and earlier.session_status == "regular"
    adjusted = adjusted_series.load_adjusted_series(TICKER, EARLY_DAY, now_utc=vendor.now)
    assert adjusted.closes[-1] == 113 and adjusted.request_started_utc == vendor.now.isoformat()
    assert len(vendor.calls) == calls_before_close + 2
    stamp(vendor.ohlcv_cache, vendor.now)
    vendor.now = ny_time(f"{EARLY_DAY}T15:00:00")  # well beyond the legacy 900s TTL
    reference_price.clear_reference_cache()
    assert reference_price.get_reference_price(TICKER, EARLY_DAY, now_utc=vendor.now).price == 113
    assert adjusted_series.load_adjusted_series(TICKER, EARLY_DAY, now_utc=vendor.now) == adjusted
    assert len(vendor.calls) == calls_before_close + 2


@pytest.mark.parametrize("stamp_late", [False, True])
def test_t16a3_postclose_does_not_accept_delayed_partial_responses(vendor, monkeypatch, stamp_late):
    vendor.frame["status"] = "final" if stamp_late else "partial"
    moment = vendor.now
    if stamp_late:
        # The response looks complete, but the successful attempt was started in session.
        monkeypatch.setattr(ohlcv, "utc_now", lambda: ny_time(f"{EARLY_DAY}T12:59:00"))
        monkeypatch.setattr(reference_price, "utc_now", lambda: ny_time(f"{EARLY_DAY}T12:59:00"))
    reference = reference_price.get_reference_price(TICKER, EARLY_DAY, now_utc=moment)
    assert reference.price_date == PRIOR_CLOSE and reference.degraded
    monkeypatch.setattr(reference_price, "get_reference_price", Mock(side_effect=ValueError("no reference")))
    fallback = portfolio_valuation.latest_price(TICKER, EARLY_DAY, now_utc=moment)
    assert fallback["price_date"] == PRIOR_CLOSE and fallback["degraded"]
    adjusted = adjusted_series.load_adjusted_series(TICKER, EARLY_DAY, now_utc=moment)
    assert adjusted.coverage_through == PRIOR_CLOSE and adjusted.degraded
    assert not json.loads(vendor.adjusted_cache.read_text())["source_ok"]


@pytest.mark.parametrize("cache", ["damaged", "mixed", "incomplete"])
def test_t16a4_adjusted_series_refetches_invalid_cache_without_av_or_legacy_writes(vendor, monkeypatch, cache):
    if cache == "damaged":
        vendor.adjusted_cache.write_text("{not valid JSON")
    elif cache == "mixed":
        write_adjusted_cache(vendor, vendor.now, price_basis="mixed")
    else:
        write_adjusted_cache(vendor, vendor.now, source_ok=False)
    vendor.ohlcv_cache.write_text("sentinel legacy bytes")
    av = Mock(side_effect=AssertionError("adjusted prices must never be patched"))
    monkeypatch.setattr(ohlcv, "_patch_unsettled_bar_from_alpha_vantage", av)
    monkeypatch.setattr(ohlcv, "_fill_price_gaps", Mock(side_effect=AssertionError("no gap filling")))

    # Fictional vendor response: old raw quote 204 before a split and a
    # dividend, close 100 afterward. Yahoo's adjusted close keeps continuity.
    vendor.frame = bars([("2026-11-23", 98.0), ("2026-11-24", 99.0), (PRIOR_CLOSE, 100.0), (EARLY_DAY, 101.0)])
    vendor.frame["Raw Close"] = [204, 102, 100, 101]
    adjusted = adjusted_series.load_adjusted_series(TICKER, EARLY_DAY, now_utc=vendor.now)
    payload = json.loads(vendor.adjusted_cache.read_text())
    assert vendor.calls[0]["auto_adjust"] is True and len(vendor.calls) == 1
    assert vendor.ohlcv_cache.read_text() == "sentinel legacy bytes"
    assert adjusted.closes == (98, 99, 100, 101)
    assert adjusted.price_basis == payload["price_basis"] == "split_dividend_adjusted"
    assert payload["vendor"] == "yahoo" and payload["source_ok"] is True
    assert adjusted.revision == ("final", "final", "final", "provisional")
    assert "retroactive" in adjusted.notes[0]
    assert not any("possible unadjusted" in note for note in
                   compute_single_asset_diagnostics(adjusted, adjusted.expected_sessions)["notes"])
    av.assert_not_called()


@pytest.mark.parametrize(("rows", "reason"), [
    ([(PRIOR_CLOSE, 100), ("2026-11-24", 90)], "out-of-order"),
    ([(PRIOR_CLOSE, 100), (PRIOR_CLOSE, 99)], "duplicate"),
    ([("2026-11-24", 0), (PRIOR_CLOSE, 100)], "positive"),
    ([("2026-11-24", float("inf")), (PRIOR_CLOSE, 100)], "finite"),
])
def test_t16a4_rejects_invalid_rows(vendor, rows, reason):
    vendor.frame = bars(rows)
    with pytest.raises(ValueError, match=reason):
        adjusted_series.load_adjusted_series(TICKER, EARLY_DAY, now_utc=vendor.now)
    assert not vendor.adjusted_cache.exists()


def test_t16a4_null_close_remains_a_gap_and_is_counted(vendor):
    vendor.frame = bars([("2026-11-23", 98), ("2026-11-24", None), (PRIOR_CLOSE, 100), (EARLY_DAY, 110)])
    series = adjusted_series.load_adjusted_series(TICKER, EARLY_DAY, now_utc=vendor.now)
    assert "2026-11-24" not in series.dates
    assert series.missing_sessions == len(series.expected_sessions) - 3
    assert series.closes == (98, 100, 110)


def series_for(dates, closes, sessions=None):
    dates, closes = tuple(dates), tuple(closes)
    sessions = tuple(sessions or dates)
    observed_at = ny_time("2026-11-30T11:00:00").isoformat()
    return adjusted_series.AdjustedCloseSeries(
        ticker=TICKER, dates=dates, closes=closes, expected_sessions=sessions,
        price_basis=adjusted_series.PRICE_BASIS, request_started_utc=observed_at,
        fetched_at_utc=observed_at, cutoff_date=sessions[-1], coverage_from=dates[0],
        coverage_through=dates[-1], missing_sessions=len(sessions) - len(dates),
        revision=("final",) * (len(dates) - 1) + ("provisional",), notes=(), degraded=False,
    )


def test_t16a5_returns_do_not_bridge_missing_expected_sessions():
    sessions = ("2026-11-23", "2026-11-24", PRIOR_CLOSE, EARLY_DAY)
    observed = (sessions[0], sessions[2], sessions[3])
    result = adjacent_session_returns(observed, (70, 100, 105), sessions)
    assert result["returns"] == pytest.approx((0.05,))
    assert result["return_dates"] == (EARLY_DAY,)
    assert result["missing_sessions"] == result["skipped_cross_gap_returns"] == 1
    assert result["valid_adjacent_returns"] == 1


@pytest.mark.parametrize("count", [19, 20])
def test_t16a5_volatility_threshold_and_sample_formula(count):
    sessions = tuple(
        day.date().isoformat() for day in session_cutoff.xnys_calendar().sessions_in_range("2026-01-05", "2026-03-01")
    )[:count + 1]
    closes = [100 + index % 3 for index, _ in enumerate(sessions)]
    diagnostics = compute_single_asset_diagnostics(series_for(sessions, closes), sessions)
    assert diagnostics["valid_adjacent_returns"] == count
    if count == 19:
        assert diagnostics["annualized_volatility_pct"] is None
        assert any("20 adjacent-session" in note for note in diagnostics["notes"])
    else:
        returns = [closes[i] / closes[i - 1] - 1 for i in range(1, len(closes))]
        assert diagnostics["annualized_volatility_pct"] == pytest.approx(stdev(returns) * sqrt(252) * 100)


@pytest.mark.parametrize(("days", "end"), [(89, "2026-04-06"), (90, "2026-04-07")])
def test_t16a5_annualized_return_threshold(days, end):
    sessions = tuple(
        day.date().isoformat() for day in session_cutoff.xnys_calendar().sessions_in_range("2026-01-07", end)
    )
    dates = (sessions[0], sessions[-1])
    diagnostics = compute_single_asset_diagnostics(series_for(dates, (100, 120), sessions), sessions)
    assert diagnostics["total_return_pct"] == pytest.approx(20)
    if days == 89:
        assert diagnostics["annualized_return_pct"] is None
        assert any("90 calendar days" in note for note in diagnostics["notes"])
    else:
        assert diagnostics["annualized_return_pct"] == pytest.approx((1.2 ** (365 / days) - 1) * 100)


@pytest.mark.parametrize(("trough", "recovery_close", "warn"), [(54, 101, True), (55, 99, True), (56, 99, False)])
def test_t16a5_drawdown_recovery_and_split_warning(trough, recovery_close, warn):
    dates = ("2026-11-23", "2026-11-24", PRIOR_CLOSE, EARLY_DAY)
    result = compute_single_asset_diagnostics(series_for(dates, (100, trough, 75, recovery_close)), dates)
    assert result["max_drawdown"] == {
        "depth_pct": pytest.approx(100 - trough), "peak_date": dates[0], "trough_date": dates[1],
        "recovery_date": EARLY_DAY if recovery_close >= 100 else None, "recovered": recovery_close >= 100,
    }
    assert any("possible unadjusted stock split" in note for note in result["notes"]) == warn


def bare_graph(tmp_path, monkeypatch):
    graph = object.__new__(trading_graph.TradingAgentsGraph)
    graph.config = {
        "data_cache_dir": str(tmp_path), "checkpoint_enabled": True, "max_debate_rounds": 1,
        "max_risk_discuss_rounds": 1, "portfolio_classifications": {TICKER: "other"},
    }
    graph.selected_analysts = ("market",)
    graph._checkpointer_ctx = None
    graph._resuming = False
    graph.debug = False
    graph.propagator = Propagator()
    graph.resolve_instrument_context = Mock(return_value="Fictional US equity.")
    graph.record_decision = Mock()
    monkeypatch.setattr(trading_graph, "get_current_date", lambda: "2026-11-30")
    monkeypatch.setattr("tradingagents.agents.context.is_etf_instrument", Mock(return_value=False))
    monkeypatch.setattr("tradingagents.dataflows.event_calendar.get_event_calendar", Mock(return_value=""))
    return graph


def test_t16a6_propagate_resumes_versioned_sqlite_without_initializing(tmp_path, monkeypatch):
    graph = bare_graph(tmp_path, monkeypatch)
    graph.create_run_state = Mock(side_effect=AssertionError("resume must never read prices"))
    workflow = StateGraph(AgentState)
    workflow.add_node("step", lambda state: {"final_rating": "Buy"})
    workflow.add_edge(START, "step")
    workflow.add_edge("step", END)
    graph.workflow = workflow
    signature = graph._run_signature("stock")
    assert "|prompt_boundary=v1|price_cutoff=v1|" in signature
    previous_signature = signature.replace("|price_cutoff=v1", "")
    frozen = "2026-11-27T17:30:00+00:00"
    stored = {"run_now_utc": frozen, "quantitative_diagnostics": {"status": "ok"}, "trade_date": EARLY_DAY}

    def seed(saver, run_signature):
        checkpoint_config = {"configurable": {"thread_id": thread_id(TICKER, EARLY_DAY, run_signature)}}
        workflow.compile(checkpointer=saver, interrupt_before=["step"]).invoke(stored, checkpoint_config)

    with get_checkpointer(tmp_path, TICKER) as saver:
        seed(saver, previous_signature)
    assert checkpoint_step(tmp_path, TICKER, EARLY_DAY, previous_signature) is not None
    with graph.checkpoint_scope(TICKER, EARLY_DAY) as new_thread:
        assert new_thread != thread_id(TICKER, EARLY_DAY, previous_signature)
        assert graph.resuming is False

    with get_checkpointer(tmp_path, TICKER) as saver:
        seed(saver, signature)
    final_state, rating = graph.propagate(TICKER, EARLY_DAY)
    graph.create_run_state.assert_not_called()
    assert rating == "Buy"
    assert final_state["run_now_utc"] == frozen
    assert final_state["quantitative_diagnostics"] == stored["quantitative_diagnostics"]


@pytest.mark.parametrize("have_adjusted", [True, False])
def test_t16a7_diagnostics_are_computed_once_and_reused_by_both_reports(
    tmp_path, monkeypatch, vendor, have_adjusted,
):
    from tradingagents.compute import risk

    graph = bare_graph(tmp_path, monkeypatch)
    moment = ny_time(f"{EARLY_DAY}T12:30:00")
    vendor.now = moment
    reference_loader = Mock(wraps=reference_price.get_reference_price)
    holdings_loader = Mock(wraps=portfolio_valuation.latest_price)
    diag_loader = (Mock(wraps=adjusted_series.load_adjusted_series) if have_adjusted
                   else Mock(side_effect=ValueError("Fictional adjusted closes unavailable")))
    calculate = Mock(wraps=risk.compute_single_asset_diagnostics)
    bench = Mock(return_value={"primary_benchmark_type": "cash", "source": "Fictional benchmark"})
    monkeypatch.setattr(reference_price, "get_reference_price", reference_loader)
    monkeypatch.setattr(portfolio_valuation, "latest_price", holdings_loader)
    monkeypatch.setattr(adjusted_series, "load_adjusted_series", diag_loader)
    monkeypatch.setattr(risk, "compute_single_asset_diagnostics", calculate)
    monkeypatch.setattr(benchmark, "benchmark_estimate", bench)
    book = PortfolioContext.model_validate({
        "cash": 1000, "currency": "USD", "positions": [{"ticker": TICKER, "quantity": 2}],
    })
    state = graph.create_run_state(TICKER, EARLY_DAY, portfolio=book, now_utc=moment)
    assert state["run_now_utc"] == moment.isoformat()
    holdings_loader.assert_called_once_with(TICKER, EARLY_DAY, now_utc=moment)
    assert all(call.kwargs["now_utc"] == moment for call in reference_loader.call_args_list)
    diag_loader.assert_called_once_with(TICKER, EARLY_DAY, now_utc=moment, asset_type="stock")
    assert calculate.call_count == int(have_adjusted)
    assert bench.call_args.kwargs["completed_through"] == PRIOR_CLOSE
    assert state["current_price"] == 100 and state["portfolio_valuation"]["positions"][0]["price"] == 100

    state["final_rating"] = "Buy"
    state["final_trade_decision"] = "Rating: Buy"
    state["final_order"] = {"action": "BUY", "order_quantity": 1, "position_after": 3}
    vendor.now = ny_time(f"{EARLY_DAY}T14:00:00")
    previous_quotes = list(vendor.calls)
    folder = tmp_path / "report"
    graph.save_reports(state, TICKER, folder)

    assert vendor.calls == previous_quotes
    assert diag_loader.call_count == 1 and calculate.call_count == int(have_adjusted)
    assert state["final_order"]["action"] == "BUY"
    markdown = (folder / "complete_report.md").read_text()
    html = (folder / "complete_report.html").read_text()
    assert "Quantitative Risk & Return Summary (Code-Owned)" in markdown
    assert "Quantitative Risk &amp; Return Summary (Code-Owned)" in html
    if have_adjusted:
        for content in (markdown, html):
            assert f"cutoff {PRIOR_CLOSE}, latest bar provisional" in content
            assert "Total return: 2.04%" in content
    else:
        for content in (markdown, html):
            assert "Unavailable — Fictional adjusted closes unavailable" in content
