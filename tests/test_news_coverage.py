from datetime import datetime

from tradingagents.dataflows.news_coverage import get_news_coverage


def test_news_scan_filters_future_and_undated_and_has_two_windows(monkeypatch):
    from tradingagents.dataflows import news_coverage
    rows = [{'title': 'Customer contract', 'summary': 'Sourced detail', 'pub_date': datetime(2025, 1, 1),
             'publisher': 'Wire', 'link': 'https://example.com/one', 'relevance': 1},
            {'title': 'Future loan', 'summary': 'future', 'pub_date': datetime(2025, 3, 1),
             'publisher': 'Wire', 'link': 'https://example.com/two'},
            {'title': 'Undated', 'summary': 'unknown', 'pub_date': None}]
    monkeypatch.setattr(news_coverage, '_fetch_articles', lambda *a: (rows, []))
    monkeypatch.setattr(news_coverage, '_body', lambda *a: (_ for _ in ()).throw(AssertionError('historical body')))
    text = get_news_coverage('ABC', '2025-01-15', ['DEF'])
    assert 'Recent 7 days' in text and 'Major-event scan 60 days' in text
    assert 'Sourced detail' in text and 'Wire' in text
    assert 'Future loan' not in text and 'Undated' not in text
