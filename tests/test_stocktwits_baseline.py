from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError

from tradingagents.dataflows.vendors import stocktwits


def test_baseline_is_not_invented_when_history_is_unavailable():
    assert "unavailable" in stocktwits.sentiment_baseline_summary(.5).lower()


def test_extreme_own_baseline_is_labeled_contrarian_only():
    out = stocktwits.sentiment_baseline_summary(.95, [.1, .2, .3, .4, .5])
    assert "possible contrarian signal" in out


def test_http_diagnostics_include_response_body_prefix():
    def fail(*a, **k):
        raise HTTPError("url", 429, "rate limited", {}, BytesIO(b"rate limited body"))
    with patch.object(stocktwits.time, "sleep"), patch.object(stocktwits, "urlopen", side_effect=fail):
        out = stocktwits.fetch_stocktwits_messages("NVDA", timeout=.01)
    assert "status=429" in out and "rate limited" in out
