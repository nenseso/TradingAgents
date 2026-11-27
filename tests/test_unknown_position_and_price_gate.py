"""T15: an unknown position is not 0, held stocks get the prior, no price stops the run, track fields.

Fictional tickers (ACME, ACMEETF) and fictional prices throughout; nothing reaches the network.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from tradingagents import benchmark
from tradingagents.agents.decision_contract import decision_instructions
from tradingagents.agents.managers import portfolio_manager as pm
from tradingagents.agents.rating import align_rating_to_position
from tradingagents.agents.schemas import (
    PortfolioDecisionContract,
    PortfolioRating,
    Scenario,
    TargetType,
)
from tradingagents.agents.structured import StructuredParseError
from tradingagents.dataflows.config import run_config

pytestmark = pytest.mark.unit

AS_OF = "2026-10-21"
HORIZON = 60
FRED_OBS = {"observations": [{"date": "2026-10-20", "value": "3.00"}]}
ZERO_RULE = "当前标的持仓为 0"
UNKNOWN_RULE = "持仓未提供"
ZERO_GUARD = "Zero position, shorting not allowed"


def _closes(seed=0, years=12):
    """A fictional random-walk close series ending on AS_OF."""
    index = pd.bdate_range(end=AS_OF, periods=252 * years)
    steps = np.random.default_rng(seed).normal(0.0003, 0.01, len(index))
    return pd.Series(100.0 * np.exp(np.cumsum(steps)), index=index)


def _fetch(*_args, **_kwargs):
    return _closes()


def _estimate(position, *, etf=False, lang="zh-CN", fetch=_fetch):
    with patch("tradingagents.dataflows.vendors.fred._request", return_value=FRED_OBS), \
         patch("tradingagents.agents.context.is_etf_instrument", return_value=etf), \
         patch.object(benchmark, "get_latest_etf_scenario_estimate", return_value=None):
        return benchmark.benchmark_estimate(
            AS_OF, {"evaluation_horizon_days": HORIZON, "output_language": lang},
            fetch_closes=fetch, target_ticker="ACMEETF" if etf else "ACME", current_position=position,
        )


# --- A-1 rating alignment ------------------------------------------------------------------


@pytest.mark.parametrize("rating", ["Sell", "Underweight"])
def test_unknown_position_keeps_a_bearish_rating(rating):
    assert align_rating_to_position(rating, None, False) == rating
    assert align_rating_to_position(rating, 0, False) == "Hold"


# --- A-2 decision instructions -------------------------------------------------------------

BASELINE = json.loads(
    (Path(__file__).parent / "fixtures" / "t15_decision_instructions_baseline.json").read_text()
)["cases"]


def _instructions(state, config):
    with run_config(dict(config, output_language=state["output_language"])):
        return decision_instructions(state)


@pytest.mark.parametrize("case", BASELINE)
def test_known_position_instructions_match_text_generated_on_baseline(case):
    text = _instructions(case["state"], case["config"])
    assert text == case["expected"]
    assert UNKNOWN_RULE not in text
    assert (ZERO_RULE in text) == (case["state"]["current_position_quantity"] == 0)


@pytest.mark.parametrize("lang", ["en", "zh-CN"])
def test_unknown_position_instructions_say_not_supplied_instead_of_zero(lang):
    case = BASELINE[0]
    text = _instructions(dict(case["state"], current_position_quantity=None, output_language=lang), case["config"])
    assert ZERO_RULE not in text
    assert "【持仓未提供】：本次运行没有提供账户持仓。不得假设当前持仓为 0，也不得假设已持有。" in text
    assert "不要输出 shares" in text


# --- A-3 / A-4 Portfolio Manager -----------------------------------------------------------


def _pm_state(quantity):
    return {
        "company_of_interest": "ACME", "trade_date": AS_OF, "asset_type": "stock",
        "instrument_context": "Fictional ACME context", "output_language": "en",
        "current_position_quantity": quantity,
        "benchmark_estimate": {"expected_return": 0.007},
        "research_target": {}, "investment_plan": "RM Plan", "trader_investment_plan": "Trader Plan",
        "risk_debate_state": {
            "history": "", "aggressive_history": "", "conservative_history": "", "neutral_history": "",
            "current_aggressive_response": "", "current_conservative_response": "",
            "current_neutral_response": "", "count": 1,
        },
    }


def _pm_prompt(monkeypatch, quantity):
    prompts = []

    def capture(bound, prompt, *args, **kwargs):
        prompts.append(prompt)
        raise StructuredParseError("mocked prompt capture")

    monkeypatch.setattr(pm, "parse_required", capture)
    with run_config({"execution": {"allow_short": False}}):
        pm.create_portfolio_manager(MagicMock())(_pm_state(quantity))
    return prompts[0][0].content


def test_pm_prompt_has_no_zero_position_guard_when_position_is_unknown(monkeypatch):
    assert ZERO_GUARD not in _pm_prompt(monkeypatch, None)
    assert ZERO_GUARD in _pm_prompt(monkeypatch, 0)


def test_pm_publishes_underweight_with_no_order_when_position_is_unknown():
    decision = PortfolioDecisionContract(
        rating=PortfolioRating.UNDERWEIGHT, target_type=TargetType.WEIGHT, target_value=0.0, horizon_days=HORIZON,
        one_line_reason="Fictional downside", executive_summary="Summary", investment_thesis="Thesis",
        scenarios=[
            Scenario(name="bull", probability=0.2, price_low=110.0, price_high=120.0, assumptions="up"),
            Scenario(name="base", probability=0.4, price_low=95.0, price_high=110.0, assumptions="flat"),
            Scenario(name="bear", probability=0.4, price_low=80.0, price_high=95.0, assumptions="down"),
        ],
        reference_price=100.0,
    )
    with run_config({"execution": {"allow_short": False}}), \
         patch.object(pm, "parse_required", return_value=decision):
        out = pm.create_portfolio_manager(MagicMock())(_pm_state(None))
    assert out["final_rating"] == "Underweight"
    assert out["final_order"]["action"] == "NO_TRADE"
    assert out["final_order"]["order_quantity"] == 0
    assert "Rating aligned to executable action" not in out["final_trade_decision"]


# --- A-5 ETF cash benchmark ----------------------------------------------------------------


@pytest.mark.parametrize("lang,unknown_word", [("zh-CN", "未提供"), ("en", "not supplied")])
def test_etf_with_unknown_position_keeps_cash_but_does_not_say_zero(lang, unknown_word):
    result = _estimate(None, etf=True, lang=lang)
    assert result["primary_benchmark_type"] == "cash"
    assert result["ticker"] == "DTB3"
    assert result["position_unknown"] is True
    text = benchmark.render_benchmark(result)
    # The mandated English line says "do not assume it is 0", so check the old claim, not bare "is 0".
    assert "仓位为 0" not in text and "Current position of ACMEETF is 0" not in text
    assert unknown_word in text


@pytest.mark.parametrize("lang", ["en", "zh-CN"])
def test_etf_with_zero_position_renders_as_before(lang):
    result = _estimate(0, etf=True, lang=lang)
    assert result["primary_benchmark_type"] == "cash"
    assert result["position_unknown"] is False
    legacy = {key: value for key, value in result.items() if key != "position_unknown"}
    assert benchmark.render_benchmark(result) == benchmark.render_benchmark(legacy)


# --- B held stock gets the same prior and percentiles ------------------------------------------


@pytest.mark.parametrize("lang,prior_line", [("zh-CN", "历史同类技术状态先验"), ("en", "Historical same-state prior")])
def test_held_stock_gets_prior_and_percentiles_with_cash_primary(lang, prior_line):
    result = _estimate(3, lang=lang)
    assert result["state_prior"] is not None
    assert result["target_historical_percentiles"] is not None
    assert result["ticker"] == "DTB3"
    assert result["benchmark_type"] == "cash"
    assert result["is_held_position"] is True
    assert "equity_index_reference" not in result
    assert prior_line in benchmark.render_benchmark(result)


@pytest.mark.parametrize("other", [0, None], ids=["flat", "not-supplied"])
def test_held_and_flat_stock_share_the_same_prior(other):
    held, flat = _estimate(3), _estimate(other)
    assert held["state_prior"] is not None
    assert held["state_prior"] == flat["state_prior"]
    assert held["target_historical_percentiles"] == flat["target_historical_percentiles"]


def test_held_stock_keeps_cash_primary_when_prices_fail():
    def down(*_args, **_kwargs):
        raise ConnectionError("fictional price feed down")

    result = _estimate(3, fetch=down)
    assert result["ticker"] == "DTB3"
    assert result["benchmark_type"] == "cash"
    assert result["expected_return"] == pytest.approx(0.03 * HORIZON / 252)
    assert result["state_prior"] is None
    assert result["target_historical_percentiles"] is None


# --- C no reference price stops the run -----------------------------------------------------


def _bare_graph(tmp_path):
    from tradingagents.graph.propagation import Propagator
    from tradingagents.graph.trading_graph import TradingAgentsGraph
    from tradingagents.memory import TradingMemoryLog

    graph = object.__new__(TradingAgentsGraph)
    graph.config = {"memory_log_path": str(tmp_path / "m.md"), "results_dir": str(tmp_path),
                    "max_debate_rounds": 1, "max_risk_discuss_rounds": 1}
    graph.memory_log = TradingMemoryLog(graph.config)
    graph.propagator = Propagator()
    graph._resuming = False
    graph.selected_analysts = ["market"]
    graph.resolve_instrument_context = lambda t, a="stock", d=None: ""
    return graph


def _reference(price):
    from tradingagents.dataflows.reference_price import ReferencePrice

    return ReferencePrice(ticker="ACME", price=price, price_date="2026-10-20", session_status="closed",
                          source="fictional close", expected_session="2026-10-20")


@pytest.fixture
def priced(monkeypatch):
    """Serve a chosen fictional reference price and record benchmark calls."""
    from tradingagents.dataflows import reference_price

    def no_adjusted_prices(*args, **kwargs):
        raise ValueError("Fictional adjusted closes unavailable")

    monkeypatch.setattr("tradingagents.dataflows.adjusted_series.load_adjusted_series", no_adjusted_prices)

    calls = []
    real_estimate = benchmark.benchmark_estimate

    def set_price(price):
        monkeypatch.setattr(reference_price, "get_reference_price", lambda *a, **k: _reference(price))

    def estimate(*args, **kwargs):
        calls.append(args)
        return real_estimate(*args, **{**kwargs, "fetch_closes": _fetch})

    monkeypatch.setattr(benchmark, "benchmark_estimate", estimate)
    monkeypatch.setattr("tradingagents.dataflows.vendors.fred._request", lambda *a, **k: FRED_OBS)
    monkeypatch.setattr("tradingagents.agents.context.is_etf_instrument", lambda *a, **k: False)
    return set_price, calls


@pytest.mark.parametrize("price", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_no_usable_reference_price_stops_before_the_benchmark(tmp_path, priced, price):
    set_price, calls = priced
    set_price(price)
    with pytest.raises(ValueError, match=r"No reference price for ACME on 2026-10-21: .*Check the ticker symbol"):
        _bare_graph(tmp_path).create_run_state("ACME", AS_OF)
    assert calls == []


def test_no_reference_price_stops_a_run_before_any_model_call_or_record(tmp_path, priced):
    set_price, calls = priced
    set_price(None)
    graph = _bare_graph(tmp_path)
    invoked, recorded = [], []
    graph.graph = type("G", (), {"invoke": lambda self, *a, **k: invoked.append(a)})()
    graph.record_decision = lambda *a, **k: recorded.append(a)
    with pytest.raises(ValueError, match="ACME"):
        graph._run_graph("ACME", AS_OF)
    assert invoked == recorded == calls == []


def test_a_valid_reference_price_reaches_the_state_unchanged(tmp_path, priced):
    set_price, calls = priced
    set_price(123.45)
    state = _bare_graph(tmp_path).create_run_state("ACME", AS_OF)
    assert state["reference_price"] == state["current_price"] == 123.45
    assert state["reference_price_info"] == _reference(123.45).as_dict()
    assert "123.45" in state["instrument_context"]
    assert len(calls) == 1


# --- D track record fields ----------------------------------------------------------------------


def _track_row(tmp_path, monkeypatch, **state):
    from tradingagents.dataflows.vendors.yahoo import ohlcv
    from tradingagents.track_record import read_records

    graph = _bare_graph(tmp_path)
    monkeypatch.setattr(ohlcv, "load_ohlcv", lambda *a, **k: pd.DataFrame({"Date": [AS_OF], "Close": [100.0]}))
    graph._record_track("ACME", AS_OF, {"run_id": "fictional-run", "final_rating": "Hold",
                                        "final_order": {"action": "NO_TRADE"}, **state})
    return read_records(tmp_path / "runs" / "track_record.jsonl")[-1]


@pytest.mark.parametrize("quantity", [None, 0, 0.0, 38.0])
def test_track_row_records_the_position_as_given(tmp_path, monkeypatch, quantity):
    row = _track_row(tmp_path, monkeypatch, current_position_quantity=quantity)
    assert "current_quantity" in row and "research_rating" in row and "trader_rating" in row
    assert row["current_quantity"] == quantity
    assert (row["current_quantity"] is None) == (quantity is None)


def test_track_row_keeps_the_upstream_ratings_beside_the_final_hold(tmp_path, monkeypatch):
    row = _track_row(tmp_path, monkeypatch, current_position_quantity=0,
                     research_target={"rating": "Underweight"}, trader_order={"rating": "Underweight"},
                     investment_plan="**Rating**: Buy", trader_investment_plan="**Rating**: Buy")
    assert row["research_rating"] == row["trader_rating"] == "Underweight"
    assert row["rating"] == "Hold"


def test_track_row_reads_upstream_ratings_from_text_and_never_defaults_to_hold(tmp_path, monkeypatch):
    from_text = _track_row(tmp_path, monkeypatch, investment_plan="**Rating**: Underweight\n\nFictional plan",
                           trader_order=None, trader_investment_plan="**Rating**: Sell\n\nFictional proposal")
    assert from_text["research_rating"] == "Underweight"
    assert from_text["trader_rating"] == "Sell"
    unreadable = _track_row(tmp_path, monkeypatch, run_id="fictional-run-2", research_target={},
                            investment_plan="PARSE_ERROR\n\n**Parse Error**: fictional failure",
                            trader_investment_plan="Hold or Sell, the evidence is mixed.")
    assert unreadable["research_rating"] is None
    assert unreadable["trader_rating"] is None
