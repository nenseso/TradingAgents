import pandas as pd

from tests.decision_fixtures import sampled_benchmark
from tradingagents.agents.decision_contract import calibrate_numerical_consistency
from tradingagents.agents.schemas import Scenario
from tradingagents.dataflows.vendors.yahoo.snapshot import (
    build_verified_market_snapshot,
    is_intraday_session,
)
from tradingagents.execution import compute_actionable_rungs


def test_compute_actionable_rungs_integer_shares():
    # 2 shares, price $900, cash $10,000
    rungs = compute_actionable_rungs(2.0, current_price=900.0, cash=10000.0)
    assert "可执行离散交易档位" in rungs
    assert "当前持仓: 2 股" in rungs
    assert "清仓 (Sell All): target_shares=0 (delta=-2股, delta_pct=-100.0%)" in rungs
    assert "减仓 1 股: target_shares=1 (delta=-1股, delta_pct=-50.0%)" in rungs
    assert "维持现状 (Hold): target_shares=2" in rungs
    assert "加仓 1 股" in rungs


def test_calibrate_numerical_consistency_divergence():
    scenarios = [
        Scenario(name="bull", probability=0.3, price_low=1100, price_high=1200, assumptions="AI demand"),
        Scenario(name="base", probability=0.5, price_low=850, price_high=1100, assumptions="Stable"),
        Scenario(name="bear", probability=0.2, price_low=750, price_high=850, assumptions="Downturn"),
    ]
    # Weighted historical sample price: 0.3*1150 + 0.5*1000 + 0.2*800 = 345 + 500 + 160 = 1005.0
    # Expected return vs reference 900.0: 1005 / 900 - 1 = +11.67%
    text_with_mismatch = "根据综合评估，期望收益为 25.5%，我们维持看多。"
    calibrated, notes = calibrate_numerical_consistency(
        text_with_mismatch,
        reference_price=900.0,
        scenarios=scenarios,
        benchmark_expected_return=sampled_benchmark(900, [1150, 1000, 800], {"ticker": "DTB3", "expected_return": .05}),
    )
    # One note is the base interval excluding the reference price; the other
    # records the divergent return, which the body now shows as the code value.
    assert any("25.50%" in n and "11.67%" in n for n in notes)
    assert "数值一致性校准" in calibrated
    assert "期望收益为 11.67%" in calibrated
    assert "25.5%" not in calibrated.split("> [!NOTE]")[0]
    assert "期望收益: 11.67%" in calibrated
    assert "超额收益: 6.67 个百分点" in calibrated


def test_calibrate_numerical_consistency_match_no_note():
    scenarios = [
        Scenario(name="bull", probability=0.3, price_low=1100, price_high=1200, assumptions="AI demand"),
        Scenario(name="base", probability=0.5, price_low=850, price_high=1100, assumptions="Stable"),
        Scenario(name="bear", probability=0.2, price_low=750, price_high=850, assumptions="Downturn"),
    ]
    text_accurate = "根据综合情景分析，期望收益为 11.67%，表现良好。"
    calibrated, notes = calibrate_numerical_consistency(
        text_accurate,
        reference_price=900.0,
        scenarios=scenarios,
        benchmark_expected_return=sampled_benchmark(900, [1150, 1000, 800], {"ticker": "DTB3", "expected_return": .05}),
    )
    # The matching claim produces no divergence note and is left untouched.
    assert not any("不一致" in n or "正负号" in n for n in notes)
    assert text_accurate in calibrated


def test_intraday_snapshot_tagging(monkeypatch):
    df = pd.DataFrame([
        {"Date": "2026-10-15", "Open": 100, "High": 105, "Low": 99, "Close": 104, "Volume": 1000000},
        {"Date": "2026-10-16", "Open": 104, "High": 106, "Low": 103, "Close": 105, "Volume": 1000000},
    ])
    # Historical date 2026-10-16
    assert not is_intraday_session(df, "2026-10-16")
    from tradingagents.dataflows.vendors.yahoo import snapshot
    monkeypatch.setattr(snapshot, "load_ohlcv", lambda symbol, as_of, **k: df.copy())
    snap = build_verified_market_snapshot("TEST", "2026-10-16")
    # For historical runs, session is COMPLETED
    assert "COMPLETED" in snap
