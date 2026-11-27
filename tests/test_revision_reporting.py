import pytest

from tradingagents.reporting import write_report_tree


def test_report_head_has_parse_error_and_no_hold_order(tmp_path):
    state = {
        "trade_date": "2026-10-19",
        "final_trade_decision": "**Rating**: PARSE_ERROR",
        "final_rating": "PARSE_ERROR",
        "final_parse_error": "bad json",
        "final_order": {
            "action": "NO_TRADE",
            "order_quantity": 0,
            "executable": False,
            "explanation": "PARSE_ERROR: no executable decision",
        },
        "portfolio_valuation_context": "Total assets: 1000; MU weight: 20%",
        "benchmark_estimate": {
            "ticker": "QQQ",
            "horizon_days": 60,
            "expected_return": 0.04,
            "source": "configuration: benchmark_expected_return",
        },
    }
    path = write_report_tree(
        state,
        "MU",
        tmp_path,
        settings={"version": "0.8.0", "config_hash": "abc", "analysts": []},
        html=False,
    )
    text = path.read_text()
    assert "PARSE_ERROR" in text and "NO_TRADE" in text
    assert "Total assets: 1000" in text and "QQQ" in text


def test_track_record_action_quantity_and_typed_target_match_final_order(tmp_path, monkeypatch):
    import pandas as pd

    from tradingagents.dataflows.vendors.yahoo import ohlcv
    from tradingagents.graph.trading_graph import TradingAgentsGraph
    from tradingagents.track_record import read_records

    graph = object.__new__(TradingAgentsGraph)
    graph.config = {"results_dir": str(tmp_path), "evaluation_horizon_days": 60}
    graph.selected_analysts = []
    monkeypatch.setattr(
        ohlcv, "load_ohlcv", lambda *a: pd.DataFrame({"Date": ["2025-01-02"], "Close": [100]})
    )
    state = {
        "run_id": "actual-test-run",
        "final_rating": "Underweight",
        "final_decision": {
            "rating": "Underweight",
            "target_type": "delta_pct",
            "target_value": -0.25,
            "horizon_days": 60,
        },
        "final_order": {
            "action": "HOLD",
            "order_quantity": 0,
            "rounding_affected": True,
            "intended_delta": "−25%",
            "effective_action": "HOLD 0 shares",
        },
    }
    graph._record_track("ABC", "2025-01-02", state)
    row = read_records(tmp_path / "runs/track_record.jsonl")[0]
    assert row["action"] == "HOLD" and row["order_quantity"] == 0
    assert row["target"] == {"target_type": "delta_pct", "target_value": -0.25}
    assert row["horizon_days"] == 60 and row["status"] == "OK"
    assert row["intended_delta"] == "−25%"
    assert row["effective_action"] == "HOLD 0 shares"


def test_parse_error_is_not_scored_or_in_rating_distribution():
    from tradingagents.track_record import evaluate

    record = {
        "ticker": "ABC",
        "as_of_date": "2025-01-01",
        "rating": "PARSE_ERROR",
        "status": "PARSE_ERROR",
    }
    result = evaluate(
        [record], lambda *a: (_ for _ in ()).throw(AssertionError("should not fetch")), "2025-01-02"
    )
    assert result["by_rating"] == {} and result["rating_distribution"] == {}
    assert result["records"][0]["forward_returns"]["5"]["status"] == "not_scored"


def test_run_settings_add_code_identity_after_config_hash_without_changing_reports(tmp_path, monkeypatch):
    from tradingagents.graph.trading_graph import TradingAgentsGraph
    from tradingagents.track_record import config_hash

    monkeypatch.setattr('tradingagents.track_record.code_hash', lambda: 'package123456789')
    monkeypatch.setattr('tradingagents.track_record.code_commit', lambda: 'abc123-dirty')
    graph = object.__new__(TradingAgentsGraph)
    graph.config, graph.selected_analysts = {}, []
    settings = graph.run_settings()
    assert settings['code_hash'] == 'package123456789' and settings['code_commit'] == 'abc123-dirty'
    old_settings = {k: v for k, v in settings.items() if k not in {'code_hash', 'code_commit'}}
    assert settings['config_hash'] == config_hash({k: v for k, v in old_settings.items() if k != 'config_hash'})
    state = {'trade_date': '2025-01-02', 'final_rating': 'Hold'}
    old_report = write_report_tree(state, 'ABC', tmp_path / 'old', settings=old_settings)
    new_report = write_report_tree(state, 'ABC', tmp_path / 'new', settings=settings)
    assert old_report.read_text() == new_report.read_text()
    assert (old_report.parent / 'complete_report.html').read_text() == (new_report.parent / 'complete_report.html').read_text()


def test_graph_caches_code_identity_before_initializing_clients(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from tradingagents import track_record
    from tradingagents.default_config import DEFAULT_CONFIG
    from tradingagents.graph import trading_graph

    source = tmp_path / 'module.py'
    source.write_bytes(b'original')
    monkeypatch.setattr(track_record, '__file__', str(source))
    description = {'value': 'startup-dirty'}
    monkeypatch.setattr(track_record.subprocess, 'run',
                        lambda *a, **k: SimpleNamespace(stdout=description['value']))

    def client(*args, **kwargs):
        assert track_record.code_hash.cache_info().currsize == 1
        assert track_record.code_commit.cache_info().currsize == 1
        source.write_bytes(b'edited during initialization')
        description['value'] = 'after-startup-dirty'
        return MagicMock()

    monkeypatch.setattr(trading_graph, 'create_tier_client', client)
    monkeypatch.setattr(trading_graph, 'set_config', lambda cfg: None)
    for name in ('TradingMemoryLog', 'GraphSetup', 'Reflector'):
        monkeypatch.setattr(trading_graph, name, MagicMock())
    track_record.code_hash.cache_clear()
    track_record.code_commit.cache_clear()
    try:
        graph = trading_graph.TradingAgentsGraph(config={
            **DEFAULT_CONFIG, 'data_cache_dir': str(tmp_path / 'cache'), 'results_dir': str(tmp_path / 'results')})
        settings = graph.run_settings()
        assert settings['code_hash'] == hashlib.sha256(b'module.py\0original\0').hexdigest()[:16]
        assert settings['code_commit'] == 'startup-dirty'
    finally:
        track_record.code_hash.cache_clear()
        track_record.code_commit.cache_clear()


@pytest.mark.parametrize('missing', [None, 'reference', 'scenarios', 'cash', 'invalid', 'parse'])
def test_track_record_keeps_only_scenario_inputs_and_computed_forecasts(tmp_path, monkeypatch, missing):
    from tradingagents.graph.trading_graph import TradingAgentsGraph
    from tradingagents.track_record import read_records

    monkeypatch.setattr('tradingagents.track_record.code_hash', lambda: 'package123456789')
    monkeypatch.setattr('tradingagents.track_record.code_commit', lambda: None)
    graph = object.__new__(TradingAgentsGraph)
    graph.config, graph.selected_analysts = {'results_dir': str(tmp_path)}, []
    scenarios = [{'name': name, 'probability': probability, 'price_low': low, 'price_high': high,
                  'assumptions': 'Do not persist this text'}
                 for name, probability, low, high in [('bull', .25, 115, 140), ('base', .5, 85, 115), ('bear', .25, 60, 85)]]
    decision = {'rating': 'Hold', 'reference_price': 100, 'scenarios': scenarios}
    benchmark = {'risk_free_rate': {'annual_yield': .04, 'horizon_yield': .01},
                 'state_prior': {'returns': [.3, 0, -.3]}}
    state = {'final_decision': decision, 'benchmark_estimate': benchmark,
             'portfolio_valuation': {'positions': [{'ticker': 'ABC', 'price': 100, 'source': 'test'}]}}
    if missing == 'reference':
        decision.pop('reference_price')
    elif missing == 'scenarios':
        decision.pop('scenarios')
    elif missing == 'cash':
        benchmark['risk_free_rate']['horizon_yield'] = None
    elif missing == 'invalid':
        scenarios[0]['price_high'] = None
    elif missing == 'parse':
        state['final_parse_error'] = 'invalid structured decision'
    graph._record_track('ABC', '2025-01-02', state)
    row = read_records(tmp_path / 'runs/track_record.jsonl')[0]
    forecast = row['forecast']
    assert row['code_hash'] == 'package123456789' and row['code_commit'] is None
    assert forecast['reference_price'] == (None if missing == 'reference' else 100)
    assert forecast['scenarios'] == [{k: s[k] for k in ('name', 'probability', 'price_low', 'price_high')}
                                     for s in decision.get('scenarios', [])]
    assert 'assumptions' not in str(forecast)
    assert forecast['expected_return'] == (0 if missing in (None, 'cash') else None)
    assert forecast['excess_vs_cash'] == (-.01 if missing is None else None)
