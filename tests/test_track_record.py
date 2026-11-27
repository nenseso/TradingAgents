
import pandas as pd
import pytest

from tradingagents.agents.schemas import PortfolioDecision
from tradingagents.track_record import append_record, evaluate, forward_returns, read_records


def prices(count=70):
    return pd.Series(range(100, 100 + count), index=pd.bdate_range('2025-01-01', periods=count))


def test_forward_returns_use_first_close_after_decision_and_wait_for_full_window():
    series = prices()
    result = forward_returns({'as_of_date': '2025-01-01'}, series, series, '2025-12-31')
    assert result['5']['entry_date'] == '2025-01-02'
    assert result['5']['return'] == pytest.approx(106 / 101 - 1)
    assert result['5']['excess_return'] == 0
    early = forward_returns({'as_of_date': '2025-01-01'}, series, series, '2025-01-06')
    assert early['5']['status'] == 'pending'


def test_missing_history_and_empty_log_are_valid_results(tmp_path):
    assert evaluate([], lambda *args: prices(), '2025-01-01')['records'] == []
    path = tmp_path / 'record.jsonl'
    row = {'run_id': 'one', 'ticker': 'ABC', 'as_of_date': '2025-01-01', 'rating': 'Buy'}
    append_record(path, row)
    append_record(path, row)
    assert len(read_records(path)) == 1
    result = evaluate([row], lambda *a: prices(2), '2025-01-02')
    assert result['records'][0]['forward_returns']['60']['status'] == 'pending'


def test_scenario_probability_validation():
    with pytest.raises(ValueError, match='probabilities'):
        PortfolioDecision(rating='Hold', executive_summary='x', investment_thesis='y',
                          scenarios=[{'name': name, 'probability': .5, 'price_low': 10,
                                      'price_high': 20, 'assumptions': 'x'}
                                     for name in ('bull', 'base', 'bear')])


def test_dashboard_section_is_idempotent_and_escaped(tmp_path):
    from tradingagents.track_record import update_summary_html
    path = tmp_path / 'summary.html'
    path.write_text('<html><body><p>existing table</p></body></html>')
    result = {'as_of_date':'2025-01-01', 'records':[{'ticker':'<script>', 'as_of_date':'2025-01-01',
              'rating':'Buy', 'action':'BUY', 'forward_returns':{'5':{'status':'pending'}}}]}
    assert update_summary_html(path, result)
    assert update_summary_html(path, result)
    text = path.read_text()
    assert text.count('id="track-record"') == 1
    assert 'existing table' in text and '&lt;script&gt;' in text


def test_scoreboard_scores_ratings_against_model_free_baselines(monkeypatch):
    from tradingagents.track_record import scoreboard
    monkeypatch.setattr('tradingagents.benchmark.historical_state_prior', lambda closes, horizon: {'returns': [0.05]})
    monkeypatch.setattr('tradingagents.benchmark._get_dtb3_rate', lambda day, horizon: {'annual_yield': 0.04})
    rows =[{'ticker': 'A', 'as_of_date': '2025-01-01', 'rating': 'Buy'},
            {'ticker': 'A', 'as_of_date': '2025-01-01', 'rating': 'Buy'},  # a rerun that agrees counts once
            {'ticker': 'A', 'as_of_date': '2025-01-01', 'rating': 'Sell'},  # a rerun that flips
            {'ticker': 'B', 'as_of_date': '2025-01-02', 'rating': 'Hold'},
            {'ticker': 'B', 'as_of_date': '2025-01-02', 'rating': 'PARSE_ERROR'}]
    board = scoreboard(rows, lambda ticker: prices(120), '2025-12-31')
    assert board['calls'] == 3 and board['skipped'] == 0 and board['reruns'] == {'dates': 1, 'flipped': 1}
    twenty = board['horizons']['20']
    cash = 0.04 * 20 / 252
    long_only = (2 * (121 / 101 - 1 - cash) + 122 / 102 - 1 - cash) / 3
    assert twenty['positions'] == {1: 1, -1: 1, 0: 1}
    assert twenty['mean']['system'] == pytest.approx(0)  # Buy and Sell on A cancel, Hold earns nothing
    assert twenty['mean']['same_tilt'] == pytest.approx(0)  # the average position is flat
    assert twenty['mean']['always_long'] == pytest.approx(long_only)
    assert twenty['mean']['prior_only'] == pytest.approx(long_only)  # the patched prior beats cash, so it is long
    assert twenty['edge']['always_long'] == {'mean': pytest.approx(-long_only), 'dates': 2, 't': None}
    assert scoreboard(rows, lambda ticker: prices(2), '2025-01-03')['horizons']['60']['calls'] == 0
    monkeypatch.setattr('tradingagents.benchmark._get_dtb3_rate', lambda day, horizon: {'annual_yield': None})
    unscored = scoreboard(rows, lambda ticker: prices(120), '2025-12-31')  # no cash rate, so no call is scored
    assert unscored['calls'] == 0 and unscored['skipped'] == 3


def test_code_hash_covers_sorted_relative_paths_and_contents_once_per_process(tmp_path, monkeypatch):
    import hashlib

    from tradingagents import track_record

    root = tmp_path / 'package'
    root.mkdir()
    (root / 'b.py').write_bytes(b'second')
    (root / 'a.py').write_bytes(b'first')
    (root / 'ignored.txt').write_text('ignored')
    monkeypatch.setattr(track_record, '__file__', str(root / 'track_record.py'))
    track_record.code_hash.cache_clear()
    try:
        initial = track_record.code_hash()
        assert initial == hashlib.sha256(b'a.py\0first\0b.py\0second\0').hexdigest()[:16]
        (root / 'a.py').write_bytes(b'changed')
        assert track_record.code_hash() == initial
        track_record.code_hash.cache_clear()
        changed = track_record.code_hash()
        assert changed != initial
        (root / 'a.py').rename(root / 'c.py')
        track_record.code_hash.cache_clear()
        assert track_record.code_hash() != changed
        other_root = tmp_path / 'other'
        root.rename(other_root)
        monkeypatch.setattr(track_record, '__file__', str(other_root / 'track_record.py'))
        relocated = track_record.code_hash()
        track_record.code_hash.cache_clear()
        assert track_record.code_hash() == relocated
    finally:
        track_record.code_hash.cache_clear()


@pytest.mark.parametrize('failure', ['missing', 'not_repo', 'timeout', None])
def test_code_commit_is_best_effort_and_cached(monkeypatch, failure):
    import subprocess
    from types import SimpleNamespace

    from tradingagents import track_record

    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        if failure == 'missing':
            raise FileNotFoundError('git')
        if failure == 'not_repo':
            raise subprocess.CalledProcessError(128, args)
        if failure == 'timeout':
            raise subprocess.TimeoutExpired(args, kwargs['timeout'])
        return SimpleNamespace(stdout='abc123-dirty\n')

    monkeypatch.setattr(track_record.subprocess, 'run', run)
    track_record.code_commit.cache_clear()
    try:
        expected = None if failure else 'abc123-dirty'
        assert track_record.code_commit() == expected
        assert track_record.code_commit() == expected
        assert len(calls) == 1
        assert calls[0][0] == ['git', 'describe', '--always', '--dirty']
        assert calls[0][1]['timeout'] > 0 and calls[0][1]['check']
    finally:
        track_record.code_commit.cache_clear()


def test_scoreboard_versions_keep_order_local_deduplication_and_shared_fetches(monkeypatch):
    from collections import Counter

    from scripts.scoreboard import render
    from tradingagents.track_record import scoreboard

    fetched, rates = Counter(), Counter()

    def fetch(ticker):
        fetched[ticker] += 1
        return prices(120)

    def rate(day, horizon):
        rates[day] += 1
        return {'annual_yield': 0.04}

    monkeypatch.setattr('tradingagents.benchmark._get_dtb3_rate', rate)
    monkeypatch.setattr('tradingagents.benchmark.historical_state_prior', lambda *a: None)
    row = {'ticker': 'A', 'as_of_date': '2025-01-01', 'rating': 'Buy'}
    rows = [dict(row, code_hash='bbbbbbbb12345678', code_commit='second', forecast={'excess_vs_cash': .1}),
            dict(row, rating='Sell'),
            dict(row, code_hash='aaaaaaaa12345678', code_commit='first', forecast={'excess_vs_cash': .2}),
            dict(row, code_hash='bbbbbbbb12345678', forecast={'excess_vs_cash': .3}),
            dict(row, code_hash='aaaaaaaa12345678', rating='Sell', forecast={'excess_vs_cash': .4}),
            dict(row, ticker='B', code_hash='pending1', as_of_date='2026-01-01')]
    board = scoreboard(rows, fetch, '2025-12-31')
    assert fetched == {'A': 1, 'B': 1} and rates == {'2025-01-01': 1, '2026-01-01': 1}
    versions = board['versions']
    assert [v['code_hash'] for v in versions] == ['bbbbbbbb12345678', None, 'aaaaaaaa12345678', 'pending1']
    assert board['calls'] == 3 and board['reruns'] == {'dates': 1, 'flipped': 1}
    assert [v['calls'] for v in versions] == [1, 1, 2, 1]
    assert versions[0]['reruns'] == {'dates': 1, 'flipped': 0}
    assert versions[2]['reruns'] == {'dates': 1, 'flipped': 1}
    assert versions[0]['forecast']['reruns'] == {'groups': 1, 'median_range': pytest.approx(.2)}
    assert versions[2]['forecast']['reruns'] == {'groups': 1, 'median_range': pytest.approx(.2)}
    text = render(board)
    assert 'second / bbbbbbbb；决策日 2025-01-01 至 2025-01-01；1 次判断' in text
    assert '未记录代码版本' in text
    assert '还没有哪个决策日有 5 只以上到期标的' in text
    assert text.split('## 提交信息不可用 / pending1')[1].split('\n- ')[0].strip().endswith('还没有到期的判断。')
    assert '| 做法 |' not in text.split('## 提交信息不可用 / pending1')[1]


def test_pending_version_shows_rating_reruns_and_forecast_dispersion(monkeypatch):
    from scripts.scoreboard import render
    from tradingagents.track_record import scoreboard

    monkeypatch.setattr('tradingagents.benchmark.historical_state_prior', lambda *a: None)
    row = {'ticker': 'QQQ', 'as_of_date': '2025-01-01', 'code_hash': 'pending1',
           'benchmark_estimate': {'risk_free_rate': {'annual_yield': 0}}}
    rows = [dict(row, rating='Buy', forecast={'excess_vs_cash': .01}),
            dict(row, rating='Sell', forecast={'excess_vs_cash': .03})]
    board = scoreboard(rows, lambda ticker: prices(2), '2025-01-02')
    section = render(board).split('## 提交信息不可用 / pending1')[1].split('\n- 每次判断')[0]
    assert '重跑过 1 组，其中 1 组评级前后不一致' in section
    assert '重跑离散度：1 组，预期超额收益极差的中位数 2.00 个百分点' in section
    assert '还没有到期的判断。' in section
    assert '| 做法 |' not in section and '排序相关' not in section


@pytest.mark.parametrize('missing', ['prices', 'cash'])
def test_scoreboard_caches_unavailable_data_across_versions(monkeypatch, missing):
    from tradingagents.track_record import scoreboard

    fetched, rates = [], []

    def fetch(ticker):
        fetched.append(ticker)
        raise ValueError('no price')

    def rate(day, horizon):
        rates.append(day)
        return {'annual_yield': None if missing == 'cash' else .04}

    monkeypatch.setattr('tradingagents.benchmark._get_dtb3_rate', rate)
    rows = [{'ticker': 'A', 'as_of_date': '2025-01-01', 'rating': rating, 'code_hash': version}
            for version in ('old', 'new') for rating in ('Buy', 'Sell')]
    board = scoreboard(rows, fetch, '2025-12-31')
    assert board['calls'] == 0 and board['skipped'] == 2
    assert rates == ['2025-01-01']
    assert fetched == ([] if missing == 'cash' else ['A'])


def test_forecast_quality_averages_reruns_ranks_ties_and_uses_daily_t(monkeypatch):
    from math import sqrt
    from statistics import mean, stdev

    from scripts.scoreboard import render
    from tradingagents.track_record import scoreboard

    monkeypatch.setattr('tradingagents.benchmark._get_dtb3_rate', lambda *a: {'annual_yield': .04})
    monkeypatch.setattr('tradingagents.benchmark.historical_state_prior', lambda *a: None)
    rows = []
    for day, ranks in zip(('2025-01-01', '2025-01-02', '2025-01-03'),
                          ((1, 1, 3, 4, 5), (1, 2, 3, 5, 4), (5, 4, 3, 2, 1)), strict=True):
        for ticker, rank in enumerate(ranks, 1):
            rows.append({'ticker': str(ticker), 'as_of_date': day, 'rating': 'Buy', 'code_hash': 'abc12345',
                         'forecast': {'excess_vs_cash': rank / 100}})
    rows[0]['forecast']['excess_vs_cash'] = 0
    rows.append(dict(rows[0], forecast={'excess_vs_cash': .02}))
    # Four usable forecasts plus missing values must not become a qualifying date.
    rows.extend(dict(rows[i], as_of_date='2025-01-06') for i in range(4))
    rows.append(dict(rows[4], as_of_date='2025-01-06', forecast={'excess_vs_cash': None}))

    def fetch(ticker):
        return pd.Series([100 + int(ticker) * i for i in range(120)], index=prices(120).index)

    board = scoreboard(rows, fetch, '2025-12-31')
    forecast = board['versions'][0]['forecast']
    correlations = [sqrt(.95), .9, -1]
    for horizon in ('20', '60'):
        assert forecast['horizons'][horizon] == {
            'mean': pytest.approx(mean(correlations)), 'dates': 3, 'eligible_dates': 3,
            't': pytest.approx(mean(correlations) / (stdev(correlations) / sqrt(3)))}
    assert forecast['reruns'] == {'groups': 1, 'median_range': pytest.approx(.02)}
    assert '极差的中位数 2.00 个百分点' in render(board)
    assert 't 值 +0.45' in render(board)
    two_days = scoreboard([r for r in rows if r['as_of_date'] < '2025-01-03'], fetch, '2025-12-31')
    assert two_days['versions'][0]['forecast']['horizons']['20']['t'] is None


@pytest.mark.parametrize('constant', ['expected', 'actual'])
def test_forecast_quality_keeps_constant_correlation_undefined(monkeypatch, constant):
    from scripts.scoreboard import render
    from tradingagents.track_record import scoreboard

    monkeypatch.setattr('tradingagents.benchmark._get_dtb3_rate', lambda *a: {'annual_yield': 0})
    monkeypatch.setattr('tradingagents.benchmark.historical_state_prior', lambda *a: None)
    rows = [{'ticker': str(i), 'as_of_date': '2025-01-01', 'rating': 'Buy',
             'forecast': {'excess_vs_cash': 0 if constant == 'expected' else i / 100}}
            for i in range(1, 6)]

    def fetch(ticker):
        slope = 1 if constant == 'actual' else int(ticker)
        return pd.Series([100 + slope * i for i in range(120)], index=prices(120).index)

    board = scoreboard(rows, fetch, '2025-12-31')
    quality = board['versions'][0]['forecast']['horizons']['20']
    assert quality == {'mean': None, 'dates': 0, 'eligible_dates': 1, 't': None}
    assert '预期或实际收益没有差异，无法计算相关系数' in render(board)


def test_manually_constructed_legacy_record_still_scores_without_forecast(monkeypatch):
    from scripts.scoreboard import render
    from tradingagents.track_record import scoreboard

    monkeypatch.setattr('tradingagents.benchmark.historical_state_prior', lambda *a: None)
    row = {'ticker': 'OLD', 'as_of_date': '2025-01-01', 'rating': 'Buy',
           'benchmark_estimate': {'risk_free_rate': {'annual_yield': 0}}}
    board = scoreboard([row], lambda ticker: prices(120), '2025-12-31')
    assert board['calls'] == 1 and board['skipped'] == 0
    assert board['horizons']['20']['mean']['system'] == pytest.approx(121 / 101 - 1)
    version = board['versions'][0]
    assert version['code_hash'] is None and version['horizons'] == board['horizons']
    assert version['forecast']['horizons']['20']['mean'] is None
    assert '未记录代码版本' in render(board)
