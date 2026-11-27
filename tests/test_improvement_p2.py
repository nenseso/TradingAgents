from unittest.mock import patch

from tradingagents.dataflows.vendors import fred, polymarket
from tradingagents.default_config import build_default_config


def test_inflation_is_same_month_yoy_not_window_growth():
    observations = [{'date':'2024-06-01', 'value':'200'}, {'date':'2025-06-01','value':'210'},
                    {'date':'2025-07-01','value':'220'}]
    def request(path, params):
        return {'seriess':[{'title':'Consumer price index', 'units':'Index'}]} if path == 'series' else {'observations':observations}
    with patch.object(fred, '_request', side_effect=request), patch.object(fred, '_fred_today', return_value='2025-08-01'):
        text = fred.get_macro_data('cpi', '2025-08-01', 90)
    assert '5.00% YoY (2025-06-01)' in text
    assert '2025-07-01 | 220' not in text
    assert 'Change from' not in text


def test_illiquid_prediction_market_is_reference_only():
    market = {'question':'event?', 'outcomes':'["Yes","No"]', 'outcomePrices':'["0.7","0.3"]',
              'volumeNum': 500, 'endDate':'2099-01-01'}
    with patch.object(polymarket, '_request', return_value={'events':[{'markets':[market]}]}):
        text = polymarket.get_prediction_markets('event')
    assert '$500 volume' in text and 'REFERENCE ONLY' in text and 'cannot enter conclusions' in text


def test_default_language_and_benchmark(monkeypatch):
    monkeypatch.delenv('TRADINGAGENTS_OUTPUT_LANGUAGE', raising=False)
    monkeypatch.delenv('TRADINGAGENTS_BENCHMARK_TICKER', raising=False)
    cfg = build_default_config()
    assert cfg['output_language'] == 'zh-CN' and cfg['benchmark_ticker'] == 'QQQ'
