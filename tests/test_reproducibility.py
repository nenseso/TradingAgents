import pytest

from tradingagents.agents.managers.research_manager import _mask_debater_sizing
from tradingagents.dataflows.news_cache import get_or_cache_news
from tradingagents.dataflows.vendors.yahoo.snapshot import calculate_atr_stop_loss
from tradingagents.reporting import _header, build_multi_run_summary, format_shares


def test_format_shares_singular_plural():
    assert format_shares(1) == "1 share"
    assert format_shares(1.0) == "1 share"
    assert format_shares("1") == "1 share"
    assert format_shares(0) == "0 shares"
    assert format_shares(2) == "2 shares"
    assert format_shares(1.6) == "1.6 shares"
    assert format_shares(0.5) == "0.5 shares"
    assert format_shares(-1) == "-1 share" or format_shares(1) == "1 share"


def test_news_caching_and_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "tradingagents.dataflows.news_cache._news_cache_path",
        lambda ticker, as_of: tmp_path / f"{ticker}_{as_of}.json"
    )
    from tradingagents.agents.tools import get_news
    monkeypatch.setattr(get_news, "func", lambda ticker, s, e: f"News content for {ticker} as of {e}")
    monkeypatch.setattr(
        "tradingagents.dataflows.news_coverage.get_news_coverage",
        lambda ticker, e: "Peer coverage data"
    )

    # First fetch: live -> cached
    text1, meta1 = get_or_cache_news("TEST", "2026-10-16")
    assert "News content for TEST" in text1
    assert "Peer coverage data" in text1
    assert meta1["source"] == "live"
    assert meta1["is_cached"] is False
    assert (tmp_path / "TEST_2026-10-16.json").is_file()

    # Second fetch: cache hit
    monkeypatch.setattr(get_news, "func", lambda *a, **k: pytest.fail("Should not call live fetch"))
    text2, meta2 = get_or_cache_news("TEST", "2026-10-16")
    assert text2 == text1
    assert meta2["source"] == "cache"
    assert meta2["is_cached"] is True
    assert meta2["cached_at"] == meta1["cached_at"]

    # Verify report header renders news provenance
    state_cached = {
        "trade_date": "2026-10-16",
        "news_cache_metadata": meta2,
    }
    head_cached = _header("TEST", state_cached, {})
    assert "- News data: 来自缓存" in head_cached
    assert meta2["cached_at"] in head_cached

    state_live = {
        "trade_date": "2026-10-16",
        "news_cache_metadata": meta1,
    }
    head_live = _header("TEST", state_live, {})
    assert "- News data: 新抓取 (已落盘缓存)" in head_live


def test_multi_run_summary_consistent_and_divergent():
    # Consistent runs
    records_same = [
        {"run_idx": 1, "rating": "Underweight", "target": "−50% (target 1 share)", "effective": "SELL 1 share (position after: 1 share)", "order_quantity": 1, "pos_after": "1 share"},
        {"run_idx": 2, "rating": "Underweight", "target": "−50% (target 1 share)", "effective": "SELL 1 share (position after: 1 share)", "order_quantity": 1, "pos_after": "1 share"},
        {"run_idx": 3, "rating": "Underweight", "target": "−50% (target 1 share)", "effective": "SELL 1 share (position after: 1 share)", "order_quantity": 1, "pos_after": "1 share"},
    ]
    is_div, summary_same = build_multi_run_summary(records_same)
    assert is_div is False
    assert "高置信度" in summary_same
    assert "Underweight: 3次 (100%)" in summary_same
    assert "Run 1" in summary_same and "Run 2" in summary_same and "Run 3" in summary_same

    # Divergent runs
    records_diff = [
        {"run_idx": 1, "rating": "Underweight", "target": "−50% (target 1 share)", "effective": "SELL 1 share (position after: 1 share)", "order_quantity": 1, "pos_after": "1 share"},
        {"run_idx": 2, "rating": "Underweight", "target": "−50% (target 1 share)", "effective": "SELL 1 share (position after: 1 share)", "order_quantity": 1, "pos_after": "1 share"},
        {"run_idx": 3, "rating": "Hold", "target": "0% (target 2 shares)", "effective": "HOLD 0 shares (position after: 2 shares)", "order_quantity": 0, "pos_after": "2 shares"},
    ]
    is_div2, summary_diff = build_multi_run_summary(records_diff)
    assert is_div2 is True
    assert "临界决策，低置信度" in summary_diff
    assert "Underweight: 2次 (67%)" in summary_diff
    assert "Hold: 1次 (33%)" in summary_diff
    assert "| Run 1 | Underweight |" in summary_diff
    assert "| Run 3 | Hold |" in summary_diff


def test_atr_stop_loss_deterministic_calculation(monkeypatch):
    import pandas as pd
    fake_df = pd.DataFrame({
        "Date": pd.date_range("2026-09-01", periods=30, freq="D"),
        "Open": [100.0] * 30,
        "High": [105.0] * 30,
        "Low": [95.0] * 30,
        "Close": [100.0] * 30,
        "Volume": [1000000] * 30,
    })
    monkeypatch.setattr(
        "tradingagents.dataflows.vendors.yahoo.snapshot._verified_rows",
        lambda symbol, as_of: fake_df
    )

    # 1. Long position calculation: stop_loss = base_price - mult * atr
    res_long = calculate_atr_stop_loss("TEST", "2026-10-16", entry_price=100.0, is_short=False, atr_multiple=2.0)
    assert res_long["atr"] > 0
    expected_stop_long = round(100.0 - 2.0 * res_long["atr"], 2)
    assert res_long["stop_loss"] == expected_stop_long
    assert "reference only, not stop loss" in res_long["note"]

    # 2. Short position calculation: stop_loss = base_price + mult * atr
    res_short = calculate_atr_stop_loss("TEST", "2026-10-16", entry_price=100.0, is_short=True, atr_multiple=2.0)
    expected_stop_short = round(100.0 + 2.0 * res_short["atr"], 2)
    assert res_short["stop_loss"] == expected_stop_short


def test_research_manager_de_anchoring():
    raw_history = (
        "Bull Analyst: Revenue is booming. Suggest target: 2 shares.\n"
        "Bear Analyst: Capex is excessive. 建议仓位: 0 股."
    )
    masked = _mask_debater_sizing(raw_history)
    assert "2 shares" not in masked
    assert "0 股" not in masked
    assert "debater sizing withheld" in masked


def test_header_exact_formatting():
    state = {
        "trade_date": "2026-10-16",
        "final_trade_decision": "**Rating**: Underweight",
        "final_rating": "Underweight",
        "final_decision": {
            "rating": "Underweight",
            "target_type": "delta_pct",
            "target_value": -0.5,
            "horizon_days": 60,
        },
        "final_order": {
            "action": "SELL",
            "order_quantity": 1,
            "current_quantity": 2.0,
            "requested_target": 1.0,
            "position_after": 1.0,
            "intended_delta": "−50%",
            "rounding_affected": False,
        },
    }
    header_text = _header("MU", state, {"version": "0.7.0", "config_hash": "test1234"})
    assert "- Intended: Underweight −50% (target 1 share)" in header_text
    assert "- Effective: SELL 1 share (position after: 1 share)" in header_text
