from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from scripts import live_swing_ledger
from tradingagents.live_ledger import (
    LiveLedgerConfig,
    _latest_completed_nyse_session,
    append_event,
    init_ledger,
    load_events,
    plan_next_orders,
    reconcile_ledger,
    unadjust_yahoo_splits,
    unlock_risk_gate,
)


def _mock_fetcher(series_map: dict[str, list[tuple]]):
    """Build deterministic raw-OHLC fetcher from {symbol: [(date, open, close[, split[, div]]), ...]}."""
    frames: dict[str, pd.DataFrame] = {}
    for sym, rows in series_map.items():
        recs = []
        for row in rows:
            d, o, c = row[0], row[1], row[2]
            sp = row[3] if len(row) > 3 else 0.0
            dv = row[4] if len(row) > 4 else 0.0
            recs.append({
                "Date": d,
                "Open": o,
                "High": max(o, c) if (pd.notna(o) and pd.notna(c)) else c,
                "Low": min(o, c) if (pd.notna(o) and pd.notna(c)) else c,
                "Close": c,
                "Stock Splits": sp,
                "Dividends": dv,
            })
        frames[sym.upper()] = pd.DataFrame(recs)

    def fetch(symbol: str, start: str, end: str) -> pd.DataFrame:
        df = frames[symbol.upper()].copy()
        df["Date"] = pd.to_datetime(df["Date"])
        return df.loc[df["Date"] <= pd.Timestamp(end)].reset_index(drop=True)

    return fetch


def _pre_open_utc(session_date: str) -> datetime:
    """08:00 EST (13:00 UTC in winter) — strictly before 09:30 EST NYSE open."""
    d = pd.Timestamp(session_date).date()
    return datetime(d.year, d.month, d.day, 13, 0, tzinfo=UTC)


def _write_paper_journal(path: Path, rows: list[dict]) -> Path:
    enriched = []
    for r in rows:
        row = dict(r)
        if "logged_at_utc" not in row:
            ns = str(row["next_session"])
            if row.get("logged_before_open", True):
                row["logged_at_utc"] = _pre_open_utc(ns).isoformat(timespec="seconds")
            else:
                d = pd.Timestamp(ns).date()
                row["logged_at_utc"] = datetime(d.year, d.month, d.day, 15, 0, tzinfo=UTC).isoformat(timespec="seconds")
        enriched.append(row)
    pd.DataFrame(enriched).to_csv(path, index=False)
    return path


def test_accounting_identity_dividends_qii_exdate_split_and_twr(tmp_path):
    """Verify penny-level PnL conservation across all 9 event types, ex-date accrual,
    Yahoo split un-adjustment, and EOD withdrawal TWR accuracy."""
    ldir = init_ledger(
        tmp_path / "live",
        LiveLedgerConfig(equity_symbol="QQQM", tbill_symbol="SGOV", treasury_symbol="VGIT"),
    )

    append_event(ldir, date="2026-11-16", event="DEPOSIT", amount=10_000.0, fees=10.0, external_id="dep-1")
    append_event(ldir, date="2026-11-16", event="BUY", symbol="SGOV", shares=50, price=100.10, commission=1.0, external_id="buy-1")
    append_event(ldir, date="2026-11-16", event="BUY", symbol="QQQM", shares=10, price=250.00, commission=1.0, fees=0.25, external_id="buy-2")

    append_event(ldir, date="2026-11-19", ex_date="2026-11-17", event="DIVIDEND", symbol="SGOV", amount=25.0, tax=2.50, external_id="div-1")
    append_event(ldir, date="2026-11-17", event="INTEREST", amount=2.0, tax=0.0, external_id="int-1")
    append_event(ldir, date="2026-11-17", event="FEE", amount=3.0, external_id="fee-1")

    append_event(ldir, date="2026-11-18", event="DEPOSIT", amount=5_000.0, external_id="dep-2")
    append_event(ldir, date="2026-11-18", event="SPLIT", symbol="QQQM", shares=2.0, external_id="spl-1")
    append_event(ldir, date="2026-11-18", event="TAX_REFUND", symbol="SGOV", amount=2.50, external_id="qii-1", note="QII refund")

    append_event(ldir, date="2026-11-19", event="SELL", symbol="QQQM", shares=10, price=135.00, commission=1.0, external_id="sell-1")
    append_event(ldir, date="2026-11-19", event="WITHDRAW", amount=2_000.0, fees=5.0, external_id="wd-1")

    qqqm_yahoo = pd.DataFrame([
        {"Date": "2026-11-16", "Open": 124.75, "High": 127.50, "Low": 124.75, "Close": 127.50, "Stock Splits": 0.0, "Dividends": 0.0},
        {"Date": "2026-11-17", "Open": 127.50, "High": 130.00, "Low": 127.50, "Close": 130.00, "Stock Splits": 0.0, "Dividends": 0.0},
        {"Date": "2026-11-18", "Open": 130.00, "High": 130.00, "Low": 130.00, "Close": 130.00, "Stock Splits": 2.0, "Dividends": 0.0},
        {"Date": "2026-11-19", "Open": 135.50, "High": 136.00, "Low": 135.50, "Close": 136.00, "Stock Splits": 0.0, "Dividends": 0.0},
    ])
    qqqm_raw = unadjust_yahoo_splits(qqqm_yahoo)
    assert qqqm_raw.loc[0, "Open"] == pytest.approx(249.50)
    assert qqqm_raw.loc[0, "Close"] == pytest.approx(255.00)
    assert qqqm_raw.loc[2, "Close"] == pytest.approx(130.00)

    def fetcher(symbol: str, start: str, end: str) -> pd.DataFrame:
        if symbol == "QQQM":
            df = qqqm_raw.copy()
        else:
            df = pd.DataFrame([
                {"Date": "2026-11-16", "Open": 100.00, "High": 100.10, "Low": 100.00, "Close": 100.10, "Stock Splits": 0.0, "Dividends": 0.0},
                {"Date": "2026-11-17", "Open": 99.60, "High": 99.60, "Low": 99.60, "Close": 99.60, "Stock Splits": 0.0, "Dividends": 0.50},
                {"Date": "2026-11-18", "Open": 99.60, "High": 99.60, "Low": 99.60, "Close": 99.60, "Stock Splits": 0.0, "Dividends": 0.0},
                {"Date": "2026-11-19", "Open": 99.60, "High": 99.70, "Low": 99.60, "Close": 99.70, "Stock Splits": 0.0, "Dividends": 0.0},
            ])
        df["Date"] = pd.to_datetime(df["Date"])
        return df.loc[df["Date"] <= pd.Timestamp(end)].reset_index(drop=True)

    # Default reconcile on 11-17 evening (when future 11-19 pay-date is already pre-recorded) stays at 11-17!
    r_mid = reconcile_ledger(ldir, now=datetime(2026, 11, 17, 22, 0, tzinfo=UTC), price_fetcher=fetcher)
    assert r_mid["as_of"] == "2026-11-17"
    assert r_mid["valuation_verified"] is True
    assert r_mid["accrued_dividends"] == pytest.approx(22.50)
    assert abs(r_mid["pnl_attribution"]["accounting_residual_usd"]) < 1e-9

    res = reconcile_ledger(ldir, as_of="2026-11-19", price_fetcher=fetcher)
    attr = res["pnl_attribution"]
    assert abs(attr["accounting_residual_usd"]) < 1e-9
    assert res["accrued_dividends"] == pytest.approx(0.0)
    assert res["net_contributed"] == pytest.approx(13_000.0)
    assert res["positions"]["QQQM"]["shares"] == pytest.approx(10.0)
    assert attr["effective_dividend_tax_rate_pct"] == pytest.approx(0.0)
    assert res["max_drawdown_pct"] > -0.5
    ex = res["execution_audit"]
    assert ex["trade_count"] == 3
    assert ex["slippage_missing_open_trades"] == 0
    assert ex["total_slippage_usd"] == pytest.approx(15.0)


def test_eod_withdrawal_twr_stale_close_unrecorded_dividend_and_halfday_asof(tmp_path):
    """Reproduce Round-3/4 P0-4 & P0-5 exploits: EOD withdrawal distortion, zero-denom exit,
    missing close masking -20%, unrecorded ex-dividend preventing false hard stop, and half-day close."""
    ldir = init_ledger(tmp_path / "wd_twr", LiveLedgerConfig())
    append_event(ldir, date="2026-11-16", event="DEPOSIT", amount=10_000.0)
    append_event(ldir, date="2026-11-16", event="BUY", symbol="QQQM", shares=10, price=100.0)
    append_event(ldir, date="2026-11-17", event="WITHDRAW", amount=9_000.0)
    px = _mock_fetcher({"QQQM": [("2026-11-16", 100.0, 100.0), ("2026-11-17", 100.0, 80.0)]})
    res = reconcile_ledger(ldir, as_of="2026-11-17", price_fetcher=px)
    assert res["twr_return_pct"] == pytest.approx(-2.0)
    assert res["risk_status"] == "OK"

    ldir2 = init_ledger(tmp_path / "wd_profit", LiveLedgerConfig())
    append_event(ldir2, date="2026-11-16", event="DEPOSIT", amount=10_000.0)
    append_event(ldir2, date="2026-11-16", event="BUY", symbol="QQQM", shares=100, price=100.0)
    append_event(ldir2, date="2026-11-17", event="SELL", symbol="QQQM", shares=100, price=101.0)
    append_event(ldir2, date="2026-11-17", event="WITHDRAW", amount=10_000.0)
    px2 = _mock_fetcher({"QQQM": [("2026-11-16", 100.0, 100.0), ("2026-11-17", 101.0, 101.0)]})
    res2 = reconcile_ledger(ldir2, as_of="2026-11-17", price_fetcher=px2)
    assert res2["twr_return_pct"] == pytest.approx(1.0)

    # Missing 11-17 Close raises instead of hiding a -20% crash.
    px_stale = _mock_fetcher({"QQQM": [("2026-11-16", 100.0, 100.0)]})
    with pytest.raises(ValueError, match="missing closing price for QQQM on NYSE session 2026-11-17"):
        reconcile_ledger(ldir, as_of="2026-11-17", price_fetcher=px_stale)

    # Round-4 P0-5: Unrecorded large ex-dividend drops close by 16% -> detects unrecorded_dividend,
    # marks valuation_verified=False, and DOES NOT falsely latch HARD_STOP!
    ldir_div = init_ledger(tmp_path / "unrec_div", LiveLedgerConfig())
    append_event(ldir_div, date="2026-11-16", event="DEPOSIT", amount=10_000.0)
    append_event(ldir_div, date="2026-11-16", event="BUY", symbol="SGOV", shares=100, price=100.0)
    px_exdiv = _mock_fetcher({
        "SGOV": [("2026-11-16", 100.0, 100.0, 0.0, 0.0), ("2026-11-17", 84.0, 84.0, 0.0, 16.0)],
    })
    r_div = reconcile_ledger(ldir_div, as_of="2026-11-17", price_fetcher=px_exdiv)
    assert r_div["valuation_verified"] is False
    assert r_div["risk_status"] == "OK"  # Not falsely latched!
    assert any("unrecorded_dividend:SGOV:2026-11-17" in a for a in r_div["alerts"])

    # Black Friday half-day close (2026-11-27 13:00 EST).
    assert _latest_completed_nyse_session(datetime(2026, 11, 27, 18, 20, tzinfo=UTC)) == "2026-11-27"
    assert _latest_completed_nyse_session(datetime(2026, 11, 27, 17, 50, tzinfo=UTC)) == "2026-11-25"


def test_concurrency_dedup_strict_fields_gfv_and_missing_open_coverage(tmp_path):
    """Reproduce Round-3 P1-1, P0-2 GFV, and P1-3 slippage coverage findings."""
    ldir = init_ledger(tmp_path / "strict", LiveLedgerConfig())
    append_event(ldir, date="2026-11-16", event="DEPOSIT", amount=10_000.0, external_id="dep-1")
    append_event(ldir, date="2026-11-16", event="BUY", symbol="SGOV", shares=10, price=100.0, external_id="buy-1")

    with pytest.raises(ValueError, match="duplicate external_id"):
        append_event(ldir, date="2026-11-16", event="DEPOSIT", amount=10_000.0, external_id="dep-1")
    with pytest.raises(ValueError, match="TAX_REFUND does not accept"):
        append_event(ldir, date="2026-11-17", event="TAX_REFUND", symbol="SGOV", amount=30.0, tax=3.0)
    with pytest.raises(ValueError, match="do not pass amount"):
        append_event(ldir, date="2026-11-17", event="BUY", symbol="SGOV", shares=1, price=100.0, amount=100.0)

    def _sell_six():
        return append_event(ldir, date="2026-11-17", event="SELL", symbol="SGOV", shares=6, price=100.0)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = []
        for f in [pool.submit(_sell_six) for _ in range(2)]:
            try:
                outcomes.append(("ok", f.result()))
            except ValueError as exc:
                outcomes.append(("err", str(exc)))
    assert sum(1 for k, _ in outcomes if k == "ok") == 1
    assert sum(1 for k, _ in outcomes if k == "err") == 1
    assert len(load_events(ldir)) == 3

    ldir_gfv = init_ledger(tmp_path / "gfv", LiveLedgerConfig())
    append_event(ldir_gfv, date="2026-11-16", event="DEPOSIT", amount=10_000.0)
    append_event(ldir_gfv, date="2026-11-16", event="BUY", symbol="SGOV", shares=100, price=100.0)
    append_event(ldir_gfv, date="2026-11-17", event="SELL", symbol="SGOV", shares=100, price=100.0)
    append_event(ldir_gfv, date="2026-11-17", event="BUY", symbol="QQQM", shares=40, price=250.0)
    append_event(ldir_gfv, date="2026-11-17", event="SELL", symbol="QQQM", shares=40, price=251.0)
    px_gfv = _mock_fetcher({
        "SGOV": [("2026-11-16", 100.0, 100.0), ("2026-11-17", float("nan"), 100.0)],
        "QQQM": [("2026-11-16", 250.0, 250.0), ("2026-11-17", 250.0, 251.0)],
    })
    rg = reconcile_ledger(ldir_gfv, as_of="2026-11-17", price_fetcher=px_gfv)
    assert "potential_gfv:QQQM:2026-11-17" in rg["gfv_warnings"]
    assert rg["execution_audit"]["slippage_missing_open_trades"] == 1
    assert rg["execution_audit"]["vw_total_execution_bps"] is None
    assert "slippage_missing_open:1" in rg["alerts"]


def test_order_planner_round4_intraday_stage2_disjoint_caps_and_approval_chain(tmp_path):
    """Reproduce ALL Round-4 P0-1, P0-2, and P0-3 exploits."""
    pj_path = tmp_path / "paper_journal.csv"
    # Notice: NO 2026-11-24 close bar exists yet (true intraday 10:00 EST scenario)!
    intraday_prices = _mock_fetcher({
        "SGOV": [("2026-11-23", 100.0, 100.0)],
        "VGIT": [("2026-11-23", 60.0, 60.0)],
        "QQQM": [("2026-11-23", 200.0, 200.0)],
    })

    # 1. TRUE INTRADAY STAGE 2: At 10:00 EST on 11-24, user records SELL 25 SGOV @$98 ($1 comm),
    #    then calls plan(stage="buy", available_cash_override=2549) WITHOUT any 11-24 Close bar!
    ldir_s2 = init_ledger(tmp_path / "intraday_s2", LiveLedgerConfig(paper_journal_path=str(pj_path)))
    append_event(ldir_s2, date="2026-11-23", event="DEPOSIT", amount=10_000.0)
    append_event(ldir_s2, date="2026-11-23", event="BUY", symbol="SGOV", shares=99, price=100.0)
    _write_paper_journal(pj_path, [{
        "data_through": "2026-11-23", "next_session": "2026-11-24", "logged_before_open": True,
        "equity": 10000.0, "weight": 0.0, "next_open_signal": "BUY", "next_open_target_weight": 0.30,
        "sleeve_next_session": "tbills", "stop": False, "sleeve_data_warning": "", "alert": "",
    }])
    append_event(ldir_s2, date="2026-11-24", event="SELL", symbol="SGOV", shares=25, price=98.0, commission=1.0)
    p_s2 = plan_next_orders(
        ldir_s2,
        now=datetime(2026, 11, 24, 15, 0, tzinfo=UTC),  # 10:00 EST (no 11-24 close exists!)
        stage="buy",
        available_cash_override=2549.0,
        price_overrides={"QQQM": 200.0, "SGOV": 98.0, "VGIT": 60.0},
        price_fetcher=intraday_prices,
    )
    assert p_s2["signal_valid"] is True and len(p_s2["orders"]) == 1
    o_q = p_s2["orders"][0]
    assert o_q["side"] == "BUY" and o_q["symbol"] == "QQQM"
    assert o_q["worst_case_notional_usd"] + p_s2["reserved_fees_usd"] + p_s2["reserved_cash_buffer_usd"] <= 2549.0 + 1e-6

    # 2. DISJOINT DUAL-BUY WORST-CASE CAP: $10,000 pure cash, BUY 37.5% QQQM + SGOV ->
    #    sum(shares * max_limit_price) + fees + 0.5% buffer <= $10,000 STRICTLY!
    ldir_dual = init_ledger(tmp_path / "dual_buy", LiveLedgerConfig(paper_journal_path=str(pj_path)))
    append_event(ldir_dual, date="2026-11-23", event="DEPOSIT", amount=10_000.0)
    _write_paper_journal(pj_path, [{
        "data_through": "2026-11-23", "next_session": "2026-11-24", "logged_before_open": True,
        "equity": 10000.0, "weight": 0.0, "next_open_signal": "BUY", "next_open_target_weight": 0.375,
        "sleeve_next_session": "tbills", "stop": False, "sleeve_data_warning": "", "alert": "",
    }])
    p_dual = plan_next_orders(ldir_dual, now=_pre_open_utc("2026-11-24"), price_fetcher=intraday_prices)
    assert len(p_dual["orders"]) == 2
    worst_sum = sum(o["shares"] * o["max_limit_price"] for o in p_dual["orders"])
    assert worst_sum + p_dual["reserved_fees_usd"] + p_dual["reserved_cash_buffer_usd"] <= 10_000.0 + 1e-6

    # 3. Intraday stage=buy at 10:00 EST with NO recorded SELL and NO --allow-intraday is BLOCKED!
    p_no_sell = plan_next_orders(
        ldir_dual, now=datetime(2026, 11, 24, 15, 0, tzinfo=UTC), stage="buy", price_fetcher=intraday_prices,
    )
    assert p_no_sell["signal_valid"] is False and p_no_sell["orders"] == []

    # 4. Cutoff bypass: cutoff=09:20 EST, signal logged at 09:25 EST -> BOTH stage=sell AND stage=buy blocked!
    ldir_cut = init_ledger(
        tmp_path / "cutoff",
        LiveLedgerConfig(paper_journal_path=str(pj_path), cutoff_minutes_before_open=10),
    )
    append_event(ldir_cut, date="2026-11-23", event="DEPOSIT", amount=10_000.0)
    _write_paper_journal(pj_path, [{
        "logged_at_utc": "2026-11-24T14:25:00+00:00",  # 09:25 EST > 09:20 EST cutoff!
        "data_through": "2026-11-23", "next_session": "2026-11-24", "logged_before_open": True,
        "equity": 10000.0, "weight": 0.0, "next_open_signal": "BUY", "next_open_target_weight": 0.30,
        "sleeve_next_session": "treasury", "stop": False, "sleeve_data_warning": "", "alert": "",
    }])
    assert plan_next_orders(ldir_cut, now=datetime(2026, 11, 24, 14, 26, tzinfo=UTC), stage="sell", price_fetcher=intraday_prices)["orders"] == []
    assert plan_next_orders(ldir_cut, now=datetime(2026, 11, 24, 14, 26, tzinfo=UTC), stage="buy", price_fetcher=intraday_prices)["orders"] == []

    # 5. Non-adjacent session (11-23 -> 11-27), contradictory timestamp, and >37.5% target weight ALL rejected!
    _write_paper_journal(pj_path, [{
        "logged_at_utc": "2026-11-27T15:00:00+00:00",  # 10:00 EST contradicting logged_before_open=True!
        "data_through": "2026-11-23", "next_session": "2026-11-27", "logged_before_open": True,
        "equity": 10000.0, "weight": 0.0, "next_open_signal": "BUY", "next_open_target_weight": 0.50,
        "sleeve_next_session": "tbills", "stop": False, "sleeve_data_warning": "", "alert": "",
    }])
    p_bad = plan_next_orders(ldir_dual, now=_pre_open_utc("2026-11-27"), price_fetcher=intraday_prices)
    assert p_bad["signal_valid"] is False and p_bad["orders"] == []
    assert any("non_adjacent_next_session" in b for b in p_bad["blocks"])
    assert any("target_weight_exceeds_strategy_cap" in b for b in p_bad["blocks"])
    assert any("logged_after_cutoff" in b for b in p_bad["blocks"])

    # 6. Frozen cash sleeve (missing_month_end) + mixed SGOV/VGIT + BUY QQQM MUST NOT sell SGOV/VGIT!
    ldir_frz = init_ledger(tmp_path / "frozen_mix", LiveLedgerConfig(paper_journal_path=str(pj_path)))
    append_event(ldir_frz, date="2026-11-23", event="DEPOSIT", amount=10_000.0)
    append_event(ldir_frz, date="2026-11-23", event="BUY", symbol="SGOV", shares=70, price=100.0)
    append_event(ldir_frz, date="2026-11-23", event="BUY", symbol="VGIT", shares=49, price=60.0)  # $60 cash left
    _write_paper_journal(pj_path, [{
        "data_through": "2026-11-23", "next_session": "2026-11-24", "logged_before_open": True,
        "equity": 10000.0, "weight": 0.0, "next_open_signal": "BUY", "next_open_target_weight": 0.375,
        "sleeve_next_session": "treasury", "stop": False,
        "sleeve_data_warning": "missing_month_end:2026-10(2026-10-30)", "alert": "missing_month_end:2026-10(2026-10-30)",
    }])
    p_frz = plan_next_orders(ldir_frz, now=_pre_open_utc("2026-11-24"), price_fetcher=intraday_prices)
    assert not any(o["symbol"] in {"SGOV", "VGIT"} for o in p_frz["orders"])

    # 7. SELL QQQM at cash=0: stage='all' emits ONLY executable SELL 20 QQQM + Stage-2 preview for SGOV!
    #    After recording real SELL fill, stage='buy' with --available-cash emits binding BUY 39 SGOV.
    ldir_rev = init_ledger(tmp_path / "sell_rev", LiveLedgerConfig(paper_journal_path=str(pj_path)))
    append_event(ldir_rev, date="2026-11-23", event="DEPOSIT", amount=10_000.0)
    append_event(ldir_rev, date="2026-11-23", event="BUY", symbol="QQQM", shares=20, price=200.0)
    append_event(ldir_rev, date="2026-11-23", event="BUY", symbol="SGOV", shares=60, price=100.0)
    _write_paper_journal(pj_path, [{
        "data_through": "2026-11-23", "next_session": "2026-11-24", "logged_before_open": True,
        "equity": 10000.0, "weight": 0.40, "next_open_signal": "SELL", "next_open_target_weight": 0.0,
        "sleeve_next_session": "tbills", "stop": False, "sleeve_data_warning": "", "alert": "",
    }])
    p_rev = plan_next_orders(ldir_rev, now=_pre_open_utc("2026-11-24"), price_fetcher=intraday_prices)
    assert [(o["side"], o["symbol"], o["shares"]) for o in p_rev["orders"]] == [("SELL", "QQQM", 20.0)]
    assert len(p_rev["pending_stage2_preview"]) == 1 and p_rev["pending_stage2_preview"][0]["symbol"] == "SGOV"
    append_event(ldir_rev, date="2026-11-24", event="SELL", symbol="QQQM", shares=20, price=200.0, commission=1.0)
    p_rev2 = plan_next_orders(
        ldir_rev, now=datetime(2026, 11, 24, 15, 0, tzinfo=UTC), stage="buy",
        available_cash_override=3999.0, price_overrides={"SGOV": 100.0, "QQQM": 200.0, "VGIT": 60.0},
        price_fetcher=intraday_prices,
    )
    assert [(o["side"], o["symbol"], o["shares"]) for o in p_rev2["orders"]] == [("BUY", "SGOV", 39.0)]
    assert p_rev2["worst_case_total_buy_usd"] + p_rev2["reserved_fees_usd"] + p_rev2["reserved_cash_buffer_usd"] <= 3999.0 + 1e-6


def test_round5_closing_fixes_leg_cap_signal_bounds_hardstop_dividends_and_net_reconcile(tmp_path):
    """Reproduce ALL Round-5 audit findings and verify each is cleanly closed."""
    pj_path = tmp_path / "paper_r5.csv"
    px_1123 = _mock_fetcher({
        "SGOV": [("2026-11-23", 100.0, 100.0)],
        "VGIT": [("2026-11-23", 60.0, 60.0)],
        "QQQM": [("2026-11-23", 200.0, 200.0)],
    })

    # 1. Single-leg QQQM max_limit_price capped by approved 37.5% notional ($3,750), NOT $9,948 / 18 = $552.67!
    ldir_cap = init_ledger(tmp_path / "cap_bound", LiveLedgerConfig(paper_journal_path=str(pj_path)))
    append_event(ldir_cap, date="2026-11-23", event="DEPOSIT", amount=10_000.0)
    _write_paper_journal(pj_path, [{
        "data_through": "2026-11-23", "next_session": "2026-11-24", "logged_before_open": True,
        "equity": 10000.0, "weight": 0.0, "next_open_signal": "BUY", "next_open_target_weight": 0.375,
        "sleeve_next_session": "treasury", "stop": False,
        "sleeve_data_warning": "missing_month_end:2026-10(2026-10-30)", "alert": "missing_month_end:2026-10(2026-10-30)",
    }])
    p_cap = plan_next_orders(ldir_cap, now=_pre_open_utc("2026-11-24"), price_fetcher=px_1123)
    assert len(p_cap["orders"]) == 1 and p_cap["orders"][0]["symbol"] == "QQQM"
    assert p_cap["orders"][0]["worst_case_notional_usd"] <= 3750.0 + 1e-6  # <= 37.5% NAV!

    # 2. Approval bounds & signal whitelist: future logged_at (09:19 when now=08:30), pre-close logged_at,
    #    BLOCK signal, and negative target weight MUST ALL emit ZERO orders!
    for bad_row, expected_block in (
        ({"logged_at_utc": "2026-11-24T14:19:00+00:00", "next_open_signal": "BUY", "next_open_target_weight": 0.30}, "future_logged_at_timestamp"),
        ({"logged_at_utc": "2026-11-23T19:00:00+00:00", "next_open_signal": "BUY", "next_open_target_weight": 0.30}, "logged_before_signal_close"),
        ({"logged_at_utc": "2026-11-24T13:00:00+00:00", "next_open_signal": "BLOCK", "next_open_target_weight": ""}, "invalid_or_blocked_signal"),
        ({"logged_at_utc": "2026-11-24T13:00:00+00:00", "next_open_signal": "BUY", "next_open_target_weight": -0.1}, "invalid_negative_or_nan_target_weight"),
    ):
        _write_paper_journal(pj_path, [{
            "data_through": "2026-11-23", "next_session": "2026-11-24", "logged_before_open": True,
            "equity": 10000.0, "weight": 0.0, "sleeve_next_session": "tbills",
            "stop": False, "sleeve_data_warning": "", "alert": "", **bad_row,
        }])
        pb = plan_next_orders(ldir_cap, now=datetime(2026, 11, 24, 13, 30, tzinfo=UTC), price_fetcher=px_1123)
        assert pb["signal_valid"] is False and pb["orders"] == []
        assert any(expected_block in b for b in pb["blocks"])

    # 3. Stage-2 rejects unrelated SELL QQQM on BUY day, requires --available-cash, deducts --pending-buy-usd!
    ldir_s2 = init_ledger(tmp_path / "s2_strict", LiveLedgerConfig(paper_journal_path=str(pj_path)))
    append_event(ldir_s2, date="2026-11-23", event="DEPOSIT", amount=10_000.0)
    append_event(ldir_s2, date="2026-11-23", event="BUY", symbol="QQQM", shares=10, price=200.0)
    append_event(ldir_s2, date="2026-11-23", event="BUY", symbol="SGOV", shares=79, price=100.0)
    _write_paper_journal(pj_path, [{
        "data_through": "2026-11-23", "next_session": "2026-11-24", "logged_before_open": True,
        "equity": 10000.0, "weight": 0.20, "next_open_signal": "REBALANCE", "next_open_target_weight": 0.375,
        "sleeve_next_session": "tbills", "stop": False, "sleeve_data_warning": "", "alert": "",
    }])
    # Unrelated SELL QQQM on 11-24 MUST NOT unlock intraday stage=buy for BUY QQQM!
    append_event(ldir_s2, date="2026-11-24", event="SELL", symbol="QQQM", shares=5, price=200.0)
    p_unrel = plan_next_orders(
        ldir_s2, now=datetime(2026, 11, 24, 15, 0, tzinfo=UTC), stage="buy",
        available_cash_override=1000.0, price_fetcher=px_1123,
    )
    assert p_unrel["orders"] == [] and any("stage_buy_requires_relevant_sell" in b for b in p_unrel["blocks"])
    # Recording actual funding SELL SGOV without --available-cash still blocks; with --available-cash & --pending-buy-usd works!
    append_event(ldir_s2, date="2026-11-24", event="SELL", symbol="SGOV", shares=20, price=100.0)
    p_nocash = plan_next_orders(ldir_s2, now=datetime(2026, 11, 24, 15, 0, tzinfo=UTC), stage="buy", price_fetcher=px_1123)
    assert p_nocash["orders"] == [] and any("stage_buy_requires_broker_available_cash" in b for b in p_nocash["blocks"])
    p_pend = plan_next_orders(
        ldir_s2, now=datetime(2026, 11, 24, 15, 0, tzinfo=UTC), stage="buy",
        available_cash_override=2000.0, pending_buy_usd=1800.0, price_fetcher=px_1123,
    )
    assert p_pend["orders"] == []  # only $200 left after $1800 pending reservation minus $50 buffer & $2 fee!

    # 4. Stale --as-of in plan rejected; intraday future as_of does NOT latch HARD_STOP;
    #    latched HARD_STOP holding ONLY VGIT sells VGIT even when historical feed fails and QQQM has no price!
    ldir_hs = init_ledger(tmp_path / "hs_r5", LiveLedgerConfig())
    append_event(ldir_hs, date="2026-11-16", event="DEPOSIT", amount=10_000.0)
    append_event(ldir_hs, date="2026-11-16", event="BUY", symbol="VGIT", shares=100, price=100.0)
    px_intra = _mock_fetcher({"VGIT": [("2026-11-16", 100.0, 100.0), ("2026-11-17", 80.0, 80.0)]})
    # Calling reconcile with intraday as_of="2026-11-17" at 11-17 10:00 EST (uncompleted!) MUST NOT latch HARD_STOP!
    r_intra = reconcile_ledger(ldir_hs, as_of="2026-11-17", now=datetime(2026, 11, 17, 15, 0, tzinfo=UTC), price_fetcher=px_intra)
    assert r_intra["is_completed_session"] is False and r_intra["risk_status"] == "OK"
    # Stale as_of="2026-11-16" passed to plan at 11-18 08:00 EST MUST raise ValueError!
    with pytest.raises(ValueError, match="latest completed NYSE session"):
        plan_next_orders(ldir_hs, as_of="2026-11-16", now=_pre_open_utc("2026-11-18"), price_fetcher=px_intra)
    # After 11-17 completes, reconcile latches HARD_STOP; then even with a BROKEN price fetcher and ONLY VGIT override,
    # stage="sell" succeeds cleanly without touching history or unheld QQQM!
    reconcile_ledger(ldir_hs, now=_pre_open_utc("2026-11-18"), price_fetcher=px_intra)
    def broken_fetcher(sym, s, e):
        raise OSError("vendor outage")
    ph_vgit = plan_next_orders(
        ldir_hs, now=_pre_open_utc("2026-11-18"), stage="sell",
        price_overrides={"VGIT": 80.0}, price_fetcher=broken_fetcher,
    )
    assert [(o["side"], o["symbol"], o["shares"]) for o in ph_vgit["orders"]] == [("SELL", "VGIT", 100.0)]

    # 5. Strict 1-to-1 dividend matching + refusing unlock when valuation_verified=False!
    ldir_div = init_ledger(tmp_path / "div_r5", LiveLedgerConfig())
    append_event(ldir_div, date="2026-11-16", event="DEPOSIT", amount=10_000.0)
    append_event(ldir_div, date="2026-11-16", event="BUY", symbol="SGOV", shares=100, price=100.0)
    # Record a future payment WITHOUT ex_date on day +10 -> MUST NOT satisfy 11-17 ex-date!
    append_event(ldir_div, date="2026-11-27", event="DIVIDEND", symbol="SGOV", amount=1600.0)
    px_div = _mock_fetcher({
        "SGOV": [("2026-11-16", 100.0, 100.0, 0.0, 0.0), ("2026-11-17", 84.0, 84.0, 0.0, 16.0)],
    })
    rd = reconcile_ledger(ldir_div, as_of="2026-11-17", now=_pre_open_utc("2026-11-18"), price_fetcher=px_div)
    assert rd["valuation_verified"] is False and rd["risk_status"] == "OK"
    with pytest.raises(ValueError, match="valuation_verified is False"):
        unlock_risk_gate(ldir_div, reason="try unlock unverified", now=_pre_open_utc("2026-11-18"))

    # 6. Net-sell on BUY day (SELL 2 + BUY 1 = net -1) + 1-share VGIT leaving $6,550 cash BOTH caught!
    pj_net = _write_paper_journal(tmp_path / "pj_net.csv", [
        {"data_through": "2026-11-16", "next_session": "2026-11-17", "logged_before_open": True,
         "equity": 10000.0, "weight": 0.20, "next_open_signal": "BUY", "next_open_target_weight": 0.30,
         "sleeve_next_session": "tbills", "stop": False, "sleeve_data_warning": "", "alert": ""},
        {"data_through": "2026-11-17", "next_session": "2026-11-18", "logged_before_open": True,
         "equity": 10010.0, "weight": 0.30, "next_open_signal": "HOLD", "next_open_target_weight": "",
         "sleeve_next_session": "treasury", "stop": False, "sleeve_data_warning": "", "alert": ""},
    ])
    ldir_net = init_ledger(tmp_path / "net_chk", LiveLedgerConfig(paper_journal_path=str(pj_net)))
    append_event(ldir_net, date="2026-11-16", event="DEPOSIT", amount=10_000.0)
    append_event(ldir_net, date="2026-11-16", event="BUY", symbol="QQQM", shares=16, price=200.0)
    append_event(ldir_net, date="2026-11-16", event="BUY", symbol="SGOV", shares=68, price=100.0)
    # 11-17: SELL 2 QQQM + BUY 1 QQQM (net -1 while weight still ~30%!) -> MUST catch wrong net direction!
    append_event(ldir_net, date="2026-11-17", event="SELL", symbol="QQQM", shares=2, price=200.0)
    append_event(ldir_net, date="2026-11-17", event="BUY", symbol="QQQM", shares=1, price=200.0)
    # 11-18: SELL all 68 SGOV, BUY only 1 VGIT leaving $6,940 cash -> MUST catch cash_deployed=False!
    append_event(ldir_net, date="2026-11-18", event="SELL", symbol="SGOV", shares=68, price=100.0)
    append_event(ldir_net, date="2026-11-18", event="BUY", symbol="VGIT", shares=1, price=60.0)
    px_net = _mock_fetcher({
        "SGOV": [("2026-11-16", 100.0, 100.0), ("2026-11-17", 100.0, 100.0), ("2026-11-18", 100.0, 100.0)],
        "VGIT": [("2026-11-16", 60.0, 60.0), ("2026-11-17", 60.0, 60.0), ("2026-11-18", 60.0, 60.0)],
        "QQQM": [("2026-11-16", 200.0, 200.0), ("2026-11-17", 200.0, 200.0), ("2026-11-18", 200.0, 200.0)],
    })
    rn = reconcile_ledger(ldir_net, as_of="2026-11-18", now=_pre_open_utc("2026-11-19"), price_fetcher=px_net)
    pc = rn["paper_reconciliation"]
    assert len(pc["unmatched_paper_signals"]) == 1
    assert pc["unmatched_paper_signals"][0]["reason"] == "missing_or_wrong_net_direction"
    assert len(pc["unmatched_paper_sleeve_switches"]) == 1
    assert pc["unmatched_paper_sleeve_switches"][0]["cash_deployed"] is False


def test_persisted_risk_gates_corrupt_paper_vgit_warn_float_boundary_and_unlock(tmp_path):
    """Reproduce ALL Round-4 P0-4 exploits: exact -10% float boundary, WARN blocking net VGIT buys
    even when already holding VGIT, corrupt paper CSV not blocking HARD_STOP, future unlock rejection,
    and post-unlock risk peak re-anchoring."""
    pj_path = tmp_path / "paper_journal.csv"
    ldir = init_ledger(
        tmp_path / "risk_r4",
        LiveLedgerConfig(
            equity_symbol="QQQM", tbill_symbol="SGOV", treasury_symbol="VGIT",
            paper_journal_path=str(pj_path), warn_drawdown_pct=10.0, hard_stop_drawdown_pct=15.0,
        ),
    )
    append_event(ldir, date="2026-11-16", event="DEPOSIT", amount=10_000.0)
    append_event(ldir, date="2026-11-16", event="BUY", symbol="QQQM", shares=40, price=100.0)  # $4,000
    append_event(ldir, date="2026-11-16", event="BUY", symbol="VGIT", shares=60, price=100.0)  # $6,000 (already holding VGIT!)

    # 1. Exact $10,000 -> $9,000 (-9.999999999999998% float edge) MUST trigger WARN_FREEZE!
    px_exact10 = _mock_fetcher({
        "SGOV": [("2026-11-16", 100.0, 100.0), ("2026-11-17", 100.0, 100.0)],
        "VGIT": [("2026-11-16", 100.0, 100.0), ("2026-11-17", 100.0, 100.0)],
        "QQQM": [("2026-11-16", 100.0, 100.0), ("2026-11-17", 75.0, 75.0)],  # -$1,000 exact -> $9,000
    })
    _write_paper_journal(pj_path, [{
        "data_through": "2026-11-17", "next_session": "2026-11-18", "logged_before_open": True,
        "equity": 9000.0, "weight": 0.33, "next_open_signal": "SELL", "next_open_target_weight": 0.0,
        "sleeve_next_session": "treasury", "stop": False, "sleeve_data_warning": "", "alert": "",
    }])
    pw = plan_next_orders(ldir, as_of="2026-11-17", now=_pre_open_utc("2026-11-18"), price_fetcher=px_exact10)
    assert pw["risk_status"] == "WARN_FREEZE"
    # Selling QQQM is permitted, but MUST NOT add more VGIT duration while WARN_FREEZE is active!
    assert [(o["side"], o["symbol"]) for o in pw["orders"]] == [("SELL", "QQQM")]

    # 2. -16% breach latches HARD_STOP -> corrupt paper CSV (2 bad columns) STILL allows HARD_STOP liquidation!
    px_hard = _mock_fetcher({
        "SGOV": [("2026-11-16", 100.0, 100.0), ("2026-11-17", 100.0, 100.0), ("2026-11-18", 100.0, 100.0), ("2026-11-19", 100.0, 100.0)],
        "VGIT": [("2026-11-16", 100.0, 100.0), ("2026-11-17", 100.0, 100.0), ("2026-11-18", 100.0, 100.0), ("2026-11-19", 100.0, 100.0)],
        "QQQM": [("2026-11-16", 100.0, 100.0), ("2026-11-17", 75.0, 75.0), ("2026-11-18", 60.0, 60.0), ("2026-11-19", 60.0, 60.0)],
    })
    reconcile_ledger(ldir, as_of="2026-11-18", use_linked_paper_journal=False, price_fetcher=px_hard)
    pj_path.write_text("bad_col1,bad_col2\n1,2\n", encoding="utf-8")
    ph = plan_next_orders(ldir, as_of="2026-11-18", now=_pre_open_utc("2026-11-19"), price_fetcher=px_hard)
    assert ph["risk_status"] == "HARD_STOP_LIQUIDATE"
    assert ph["orders"][0]["side"] == "SELL" and ph["orders"][0]["symbol"] == "QQQM"

    # 3. Future unlock date MUST be rejected!
    with pytest.raises(ValueError, match="cannot be in the future"):
        unlock_risk_gate(
            ldir, reason="try future bypass", as_of_date="2027-12-31",
            now=datetime(2026, 11, 19, 13, 0, tzinfo=UTC),
        )

    # 4. Valid manual unlock on 11-18 re-anchors post-unlock risk peak: flat day 11-19 stays OK!
    st = unlock_risk_gate(
        ldir, reason="Reviewed -16% crash", operator="ZZ", as_of_date="2026-11-18",
        now=datetime(2026, 11, 19, 13, 0, tzinfo=UTC),
    )
    assert st["status"] == "OK" and st["restart_unit_nav"] == pytest.approx(0.84)
    r_flat = reconcile_ledger(ldir, as_of="2026-11-19", use_linked_paper_journal=False, price_fetcher=px_hard)
    assert r_flat["risk_status"] == "OK"
    assert r_flat["current_drawdown_pct"] == pytest.approx(-16.0)  # honest lifetime drawdown preserved!
    assert r_flat["risk_reference_drawdown_pct"] == pytest.approx(0.0)  # post-unlock ref is 0%!


def test_paper_reconciliation_catches_partial_fills_single_leg_switches_and_cli(tmp_path, capsys):
    """Reproduce Round-4 P1-2: 1-share QQQM stub and 1-share SGOV sell without VGIT buy MUST be caught!"""
    pj_path = _write_paper_journal(tmp_path / "journal.csv", [
        {"data_through": "2026-11-30", "next_session": "2026-12-01", "logged_before_open": True,
         "equity": 10000.0, "weight": 0.0, "next_open_signal": "BUY", "next_open_target_weight": 0.30,
         "sleeve_next_session": "tbills", "stop": False, "sleeve_data_warning": "", "alert": ""},
        {"data_through": "2026-12-01", "next_session": "2026-12-02", "logged_before_open": True,
         "equity": 10050.0, "weight": 0.30, "next_open_signal": "HOLD", "next_open_target_weight": "",
         "sleeve_next_session": "treasury", "stop": False, "sleeve_data_warning": "", "alert": ""},
    ])
    ldir = tmp_path / "partial_cli"
    assert live_swing_ledger.main([
        "--ledger-dir", str(ldir), "--json", "init",
        "--equity", "QQQM", "--paper-journal", str(pj_path),
    ]) == 0
    append_event(ldir, date="2026-11-30", event="DEPOSIT", amount=10_000.0, external_id="d1")
    append_event(ldir, date="2026-11-30", event="BUY", symbol="SGOV", shares=99, price=100.0, external_id="s0")
    # Partial fill stub: buy only 1 QQQM (2% vs 30% target) on 12-01, and sell 1 SGOV without buying VGIT on 12-02!
    append_event(ldir, date="2026-12-01", event="BUY", symbol="QQQM", shares=1, price=200.0, external_id="q1")
    append_event(ldir, date="2026-12-02", event="SELL", symbol="SGOV", shares=1, price=100.0, external_id="s1")

    fetcher = _mock_fetcher({
        "SGOV": [("2026-11-30", 100.0, 100.0), ("2026-12-01", 100.0, 100.0), ("2026-12-02", 100.0, 100.0)],
        "QQQM": [("2026-11-30", 200.0, 200.0), ("2026-12-01", 200.0, 200.0), ("2026-12-02", 200.0, 200.0)],
    })
    res = reconcile_ledger(ldir, as_of="2026-12-02", price_fetcher=fetcher)
    pc = res["paper_reconciliation"]
    assert len(pc["unmatched_paper_signals"]) == 1
    assert pc["unmatched_paper_signals"][0]["reason"] == "partial_fill_weight_drift"
    assert len(pc["unmatched_paper_sleeve_switches"]) == 1
    assert pc["unmatched_paper_sleeve_switches"][0]["bought_new"] is False
    assert "unmatched_paper_signals:1" in res["alerts"]
    assert "unmatched_paper_sleeve_switches:1" in res["alerts"]

    capsys.readouterr()
    assert live_swing_ledger.main(["--ledger-dir", str(ldir), "--json", "events"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 4
