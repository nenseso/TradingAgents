"""One reference price per run, labelled intraday prices, and a dated degradation."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from tradingagents.dataflows import reference_price as refmod
from tradingagents.dataflows.reference_price import (
    clear_reference_cache,
    get_reference_price,
    market_session_state,
)


def _frame(rows):
    return pd.DataFrame(
        [{"Date": pd.Timestamp(day), "Close": close} for day, close in rows]
    )


@pytest.fixture(autouse=True)
def _clear_cache():
    clear_reference_cache()
    yield
    clear_reference_cache()


@pytest.mark.unit
def test_reference_is_the_last_completed_close_during_a_live_session(monkeypatch):
    monkeypatch.setattr(refmod, "_series", lambda ticker, as_of: _frame([
        ("2026-10-19", 718.36), ("2026-10-20", 717.63),
        ("2026-10-21", 725.20), ("2026-10-22", 706.70),
    ]))
    ref = get_reference_price("QQQ", "2026-10-22", now_utc=datetime.fromisoformat("2026-10-22T15:00:00+00:00"))
    assert ref.price == pytest.approx(725.20)
    assert ref.price_date == "2026-10-21"
    assert ref.intraday_price == pytest.approx(706.70)
    assert ref.intraday_date == "2026-10-22"
    assert ref.degraded is False


@pytest.mark.unit
def test_missing_completed_session_is_recovered_from_a_second_vendor(monkeypatch):
    monkeypatch.setattr(refmod, "_series", lambda ticker, as_of: _frame([
        ("2026-10-19", 718.36), ("2026-10-20", 717.63),
    ]))
    monkeypatch.setattr(refmod, "_alpha_vantage_close", lambda ticker, day: (725.20, None))
    ref = get_reference_price("QQQ", "2026-10-22", now_utc=datetime.fromisoformat("2026-10-22T15:00:00+00:00"))
    assert ref.price == pytest.approx(725.20)
    assert ref.price_date == "2026-10-21"
    assert ref.degraded is False
    assert "cross-vendor" in (ref.cross_check or "")


@pytest.mark.unit
def test_both_vendors_missing_falls_back_and_marks_degradation(monkeypatch):
    monkeypatch.setattr(refmod, "_series", lambda ticker, as_of: _frame([
        ("2026-10-19", 718.36), ("2026-10-20", 717.63),
    ]))
    monkeypatch.setattr(refmod, "_alpha_vantage_close", lambda ticker, day: (None, "no rows"))
    monkeypatch.setattr(refmod, "_fresh_yahoo_close", lambda ticker, day: (None, "no rows"))
    ref = get_reference_price("QQQ", "2026-10-22", now_utc=datetime.fromisoformat("2026-10-22T15:00:00+00:00"))
    assert ref.price == pytest.approx(717.63)
    assert ref.price_date == "2026-10-20"
    assert ref.degraded is True
    assert ref.degradation_note.startswith("数据降级：参考价为 2026-10-20 收盘价")


@pytest.mark.unit
def test_report_header_shows_run_and_render_times_and_degradation():
    from tradingagents.reporting import _header

    header = _header("QQQ", {
        "trade_date": "2026-10-22",
        "run_started_at": "2026-10-22 22:00:00",
        "reference_price_info": {
            "price": 717.63, "price_date": "2026-10-20", "degraded": True,
            "degradation_note": "数据降级：参考价为 2026-10-20 收盘价",
        },
    }, {"output_language": "English"})
    assert "- Run started: 2026-10-22 22:00:00" in header
    assert "- Report rendered: " in header
    assert "数据降级：参考价为 2026-10-20 收盘价" in header


@pytest.mark.unit
def test_latest_price_uses_the_reference_not_the_intraday_print(monkeypatch):
    from tradingagents.dataflows import portfolio_valuation as valuation

    monkeypatch.setattr(
        "tradingagents.dataflows.reference_price.get_reference_price",
        lambda ticker, as_of: refmod.ReferencePrice(
            ticker=ticker.upper(), price=725.20, price_date="2026-10-21",
            session_status="regular", source="Last completed close",
            intraday_price=706.70, intraday_date="2026-10-22",
        ),
    )
    quote = valuation.latest_price("QQQ", "2026-10-22")
    assert quote["price"] == pytest.approx(725.20)
    assert quote["price_date"] == "2026-10-21"
    assert "intraday" not in quote["source"].lower()


@pytest.mark.unit
def test_market_session_state_classifies_the_new_york_clock():
    def state_at(iso: str) -> str:
        return market_session_state(datetime.fromisoformat(iso).replace(tzinfo=ZoneInfo("America/New_York")))["state"]

    assert state_at("2026-10-22T10:00:00") == "regular"
    assert state_at("2026-10-22T08:00:00") == "pre"
    assert state_at("2026-10-22T17:00:00") == "post"
    assert state_at("2026-10-24T10:00:00") == "closed"  # Saturday
