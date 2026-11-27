"""Reddit OAuth, RSS and public HTML parsing, including unavailable sources."""

from __future__ import annotations

import http.client
import json
from unittest.mock import patch
from urllib.error import HTTPError

import pytest
from requests import Response

from tradingagents.dataflows.vendors import reddit

_SAMPLE_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>NVDA earnings beat, stock pops</title>
    <published>2026-05-20T14:30:00+00:00</published>
    <content type="html">&lt;!-- SC_OFF --&gt;&lt;div class="md"&gt;&lt;p&gt;Great &lt;b&gt;quarter&lt;/b&gt; for NVDA&amp;#39;s datacenter unit.&lt;/p&gt;&lt;/div&gt;&lt;!-- SC_ON --&gt;</content>
  </entry>
  <entry>
    <title>Is NVDA overvalued?</title>
    <published>2026-05-19T09:00:00Z</published>
    <content type="html">&lt;p&gt;Forward P/E discussion&lt;/p&gt;</content>
  </entry>
</feed>
"""


def _resp(read_fn):
    """A minimal context-manager response whose read() runs ``read_fn``."""
    class _Resp:
        def __enter__(self_inner):
            return self_inner

        def __exit__(self_inner, *a):
            return False

        def read(self_inner, size=-1):
            data = read_fn()
            return data if size is None or size < 0 else data[:size]
    return _Resp()


def _atom_resp():
    return _resp(lambda: _SAMPLE_ATOM.encode("utf-8"))


def _raise(exc):
    def _r():
        raise exc
    return _resp(_r)


def _json_response(payload=None, status=200):
    response = Response()
    response.status_code = status
    response._content = json.dumps(payload).encode()
    response._content_consumed = True
    return response


@pytest.fixture
def reddit_env(monkeypatch):
    for key in ("REDDIT_ACCESS_TOKEN", "REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_USER_AGENT"):
        monkeypatch.delenv(key, raising=False)
    return monkeypatch


def test_oauth_search_uses_app_token_and_retains_partial_results(reddit_env):
    reddit_env.setenv("REDDIT_CLIENT_ID", "test-id")
    reddit_env.setenv("REDDIT_CLIENT_SECRET", "test-secret")
    reddit_env.setenv("REDDIT_USER_AGENT", "python:tradingagents-test:1.0 (by /u/test)")
    official = {"data": {"children": [{"data": {
        "title": "GOOGL Cloud discussion", "selftext": "Cloud revenue came up.",
        "created_utc": reddit._iso_to_timestamp("2026-11-18T21:00:00Z"),
    }}, {"data": {"title": "GOOGL later post", "created_utc": reddit._iso_to_timestamp("2026-11-21T21:00:00Z")}}]}}
    with patch.object(reddit.requests, "post", return_value=_json_response({"access_token": "test-token"})) as token, \
         patch.object(reddit.requests, "get", side_effect=[_json_response(official), _json_response(status=403)]) as search, \
         patch.object(reddit, "_fetch_subreddit_rss") as rss:
        text = reddit.fetch_reddit_posts("GOOGL", ("stocks", "investing"), start_date="2026-11-13",
                                         end_date="2026-11-20", require_oauth=True)

    assert token.call_args.args == ("https://www.reddit.com/api/v1/access_token",)
    assert token.call_args.kwargs["data"] == {"grant_type": "client_credentials"}
    assert token.call_args.kwargs["auth"] == ("test-id", "test-secret")
    assert [call.args[0] for call in search.call_args_list] == [
        "https://oauth.reddit.com/r/stocks/search", "https://oauth.reddit.com/r/investing/search",
    ]
    assert search.call_args.kwargs["headers"]["Authorization"] == "Bearer test-token"
    assert search.call_args.kwargs["params"]["q"] == "GOOGL"
    assert search.call_args.kwargs["allow_redirects"] is False
    rss.assert_not_called()
    assert "official Data API (OAuth)" in text and "GOOGL Cloud discussion" in text
    assert "GOOGL later post" not in text
    assert "r/investing: <unavailable: Reddit Data API HTTP 403>" in text
    assert "test-token" not in text and "test-secret" not in text


def test_oauth_can_use_existing_token_and_stops_on_rate_limit(reddit_env):
    reddit_env.setenv("REDDIT_ACCESS_TOKEN", "test-token")
    reddit_env.setenv("REDDIT_USER_AGENT", "python:tradingagents-test:1.0 (by /u/test)")
    with patch.object(reddit.requests, "post") as token, \
         patch.object(reddit.requests, "get", return_value=_json_response(status=429)) as search:
        text = reddit.fetch_reddit_posts("GOOGL", ("stocks", "investing"))
    token.assert_not_called()
    search.assert_called_once()
    assert "r/stocks: <unavailable: Reddit Data API HTTP 429>" in text
    assert "request skipped after HTTP 429" in text and "no posts" not in text


def test_oauth_only_check_reports_missing_credentials_without_fetching(reddit_env):
    with patch.object(reddit.requests, "post") as token, patch.object(reddit, "_fetch_subreddit_rss") as rss:
        text = reddit.fetch_reddit_posts("GOOGL", require_oauth=True)
    token.assert_not_called()
    rss.assert_not_called()
    assert "Reddit unavailable" in text and "REDDIT_CLIENT_ID" in text


_SAMPLE_HTML = """
<html><body>
<search-telemetry-tracker data-testid="search-sdui-post" data-thingid="t3_abc123">
  <a href="/r/stocks/comments/abc123/acme_cloud/?tracking=1" data-testid="post-title-text">ACME <b>Cloud</b> &amp; growth</a>
  <faceplate-timeago ts="2026-05-20T14:30:00Z"></faceplate-timeago>
  <div data-testid="post-body">Demand <span>looks strong.</span><script>ignore me</script></div>
</search-telemetry-tracker>
<shreddit-post post-title="ACME earnings" permalink="/r/investing/comments/def456/acme_earnings/"
               created-timestamp="2026-05-19T09:00:00+00:00">
  <div slot="text-body">Margin discussion</div>
</shreddit-post>
</body></html>
"""


def test_public_html_fallback_reaches_formatter_and_keeps_date_filter(reddit_env):
    with patch.object(reddit, "_fetch_subreddit_rss", return_value=None), \
         patch.object(reddit, "urlopen", return_value=_resp(lambda: _SAMPLE_HTML.encode())) as fetch:
        out = reddit.fetch_reddit_posts("ACME", ("stocks", "investing"),
                                        start_date="2026-05-20", end_date="2026-05-20")
    fetch.assert_called_once()
    request = fetch.call_args.args[0]
    assert request.full_url.startswith("https://www.reddit.com/r/stocks+investing/search/?")
    assert "q=ACME" in request.full_url and "t=week" in request.full_url
    assert "public HTML search" in out and "coverage may be incomplete" in out
    assert "ACME Cloud & growth" in out and "Demand looks strong." in out
    assert "https://www.reddit.com/r/stocks/comments/abc123/acme_cloud/" in out
    assert "ACME earnings" not in out and "ignore me" not in out
    assert "tracking=1" not in out
    assert "r/investing: <no posts" not in out


def test_public_html_parses_classic_cards_and_deduplicates():
    card = """<div class="search-result search-result-link">
        <a class="search-title" href="https://old.reddit.com/r/stocks/comments/abc123/acme/">ACME earnings</a>
        <time datetime="2026-05-20T14:30:00Z"></time>
        <div class="search-result-body"><p>Cloud demand</p></div>
    </div>"""
    with patch.object(reddit, "urlopen", return_value=_resp(lambda: (card * 2).encode())):
        posts = reddit._fetch_subreddit_web("ACME", "stocks", 100, 5)
    assert len(posts) == 1
    assert posts[0]["subreddit"] == "stocks" and posts[0]["selftext"] == "Cloud demand"


@pytest.mark.parametrize("visible_title", ["ACME & Cloud", ""])
def test_nested_search_cards_keep_one_title(visible_title):
    # Live search cards repeat the title in an accessibility overlay.
    card = f"""<search-telemetry-tracker data-testid="search-sdui-post">
        <search-telemetry-tracker><h2>
          <a data-testid="post-title" href="/r/stocks/comments/abc123/acme/">
            <faceplate-screen-reader-content>ACME &amp; Cloud</faceplate-screen-reader-content>
          </a>
        </h2></search-telemetry-tracker>
        <faceplate-timeago ts="2026-05-20T14:30:00.123000+0000">
          <time datetime="2026-05-20T14:30:00.123Z">1 day ago</time>
        </faceplate-timeago>
        <a data-testid="post-title-text" href="/r/stocks/comments/abc123/acme/">{visible_title}</a>
    </search-telemetry-tracker>"""
    with patch.object(reddit, "urlopen", return_value=_resp(lambda: card.encode())):
        posts = reddit._fetch_subreddit_web("ACME", "stocks", 100, 5)
    assert len(posts) == 1
    assert posts[0]["title"] == "ACME & Cloud"
    assert posts[0]["created_utc"] == reddit._iso_to_timestamp("2026-05-20T14:30:00.123Z")


def test_post_page_recognizes_article_body_without_slot():
    card = """<shreddit-post post-title="ACME earnings"
        permalink="/r/stocks/comments/abc123/acme/" created-timestamp="2026-05-20T14:30:00Z">
        <div><div property="schema:articleBody"><p>Cloud &amp; margins</p></div></div>
    </shreddit-post>"""
    parser = reddit._SearchPage()
    parser.feed(card)
    parser.close()
    assert parser.posts[0]["title"] == "ACME earnings"
    assert parser.posts[0]["selftext"] == "Cloud & margins"


@pytest.mark.parametrize("page", [
    '<html><body>You have been blocked by network security</body></html>',
    '<html><body><main id="app"></main><script>loadResults()</script></body></html>',
    _SAMPLE_HTML.replace('ts="2026-05-20T14:30:00Z"', ''),
    _SAMPLE_HTML.replace('/r/stocks/comments/abc123/acme_cloud/?tracking=1', 'https://example.com/comments/abc123/'),
    _SAMPLE_HTML.replace('</search-telemetry-tracker>', ''),
])
def test_unknown_or_incomplete_html_is_unavailable(page, reddit_env):
    with patch.object(reddit, "_fetch_subreddit_rss", return_value=None), \
         patch.object(reddit, "urlopen", return_value=_resp(lambda: page.encode())):
        out = reddit.fetch_reddit_posts("ACME", ("stocks",))
    assert "Reddit unavailable" in out and "public HTML search ValueError" in out
    assert "no posts" not in out and "ACME Cloud" not in out


@pytest.mark.parametrize("status", [403, 429])
def test_public_html_access_errors_are_unavailable_and_not_retried(status, reddit_env):
    error = HTTPError("url", status, "Blocked", {}, None)
    with patch.object(reddit, "_fetch_subreddit_rss", return_value=None), \
         patch.object(reddit, "urlopen", side_effect=error) as fetch:
        out = reddit.fetch_reddit_posts("ACME", ("stocks",))
    fetch.assert_called_once()
    assert f"public HTML search HTTP {status}" in out and "no posts" not in out


def test_explicit_empty_html_search_is_reported_as_empty(reddit_env):
    page = b'<main><div data-testid="no-search-results">No results found</div></main>'
    with patch.object(reddit, "_fetch_subreddit_rss", return_value=None), \
         patch.object(reddit, "urlopen", return_value=_resp(lambda: page)):
        out = reddit.fetch_reddit_posts("ACME", ("stocks",))
    assert "no Reddit posts found" in out and "unavailable" not in out


def test_public_html_preserves_screening_and_does_not_invent_counts(reddit_env):
    def screen(texts):
        assert len(texts) == 2
        return [False, True], "Screened sample"

    with patch.object(reddit, "_fetch_subreddit_rss", return_value=None), \
         patch.object(reddit, "urlopen", return_value=_resp(lambda: _SAMPLE_HTML.encode())):
        out = reddit.fetch_reddit_posts("ACME", ("stocks", "investing"), screen=screen)
    assert out.startswith("Screened sample")
    assert "ACME earnings" in out and "ACME Cloud" not in out
    assert "r/stocks: <no posts about ACME after screening>" in out
    assert "score" not in out and "↑" not in out


def test_html_fallback_is_not_fetched_after_a_successful_rss_request(reddit_env):
    with patch.object(reddit, "_fetch_subreddit_rss", return_value=[]), \
         patch.object(reddit, "_fetch_subreddit_web") as web:
        reddit.fetch_reddit_posts("ACME", ("stocks",))
    web.assert_not_called()


@pytest.mark.unit
class TestIsoToTimestamp:
    def test_parses_offset_and_z(self):
        assert reddit._iso_to_timestamp("2026-05-20T14:30:00+00:00") > 0
        assert reddit._iso_to_timestamp("2026-05-19T09:00:00Z") > 0

    def test_none_and_garbage_return_none(self):
        assert reddit._iso_to_timestamp(None) is None
        assert reddit._iso_to_timestamp("not-a-date") is None


@pytest.mark.unit
class TestStripHtml:
    def test_extracts_between_sc_markers_and_unescapes(self):
        raw = "<!-- SC_OFF --><div class=\"md\"><p>Great <b>quarter</b> &amp; more</p></div><!-- SC_ON -->"
        assert reddit._strip_html(raw) == "Great quarter & more"

    def test_empty(self):
        assert reddit._strip_html("") == ""


@pytest.mark.unit
class TestRssParsing:
    def test_parses_atom_entries(self):
        with patch.object(reddit, "urlopen", return_value=_atom_resp()):
            posts = reddit._fetch_subreddit_rss("NVDA", "stocks", limit=5, timeout=5.0)
        assert len(posts) == 2
        assert posts[0]["title"] == "NVDA earnings beat, stock pops"
        assert posts[0]["created_utc"] > 0
        assert "datacenter unit" in posts[0]["selftext"]
        assert posts[0]["subreddit"] == "stocks"

    def test_malformed_xml_reports_unavailable(self):
        with patch.object(reddit, "urlopen", return_value=_resp(lambda: b"<<not xml>>")):
            assert reddit._fetch_subreddit_rss("NVDA", "stocks", 5, 5.0) is None


@pytest.mark.unit
class TestRss429Backoff:
    def test_429_then_success_retries_once(self):
        err = HTTPError("url", 429, "Too Many Requests", {}, None)
        with patch.object(reddit, "urlopen", side_effect=[err, _atom_resp()]) as op, \
             patch.object(reddit.time, "sleep") as slept:
            posts = reddit._fetch_subreddit_rss("NVDA", "stocks", 5, 5.0)
        assert op.call_count == 2          # original + exactly one retry
        slept.assert_called_once()         # backed off before retrying
        assert len(posts) == 2

    def test_429_twice_gives_up_after_one_retry(self):
        err = HTTPError("url", 429, "Too Many Requests", {}, None)
        with patch.object(reddit, "urlopen", side_effect=[err, err]) as op, \
             patch.object(reddit.time, "sleep"):
            posts = reddit._fetch_subreddit_rss("NVDA", "stocks", 5, 5.0)
        assert op.call_count == 2          # one retry, then gives up cleanly
        assert posts is None

    def test_retry_after_header_is_honoured(self):
        err = HTTPError("url", 429, "Too Many Requests", {"Retry-After": "12"}, None)
        with patch.object(reddit, "urlopen", side_effect=[err, _atom_resp()]), \
             patch.object(reddit.time, "sleep") as slept:
            reddit._fetch_subreddit_rss("NVDA", "stocks", 5, 5.0)
        slept.assert_called_once_with(12.0)

    def test_retry_after_zero_is_honoured_not_treated_as_absent(self):
        # A valid "Retry-After: 0" means retry at once; it must not fall through
        # to the fallback wait (the earlier `or 5.0` bug turned 0 into 5s).
        err = HTTPError("url", 429, "Too Many Requests", {"Retry-After": "0"}, None)
        with patch.object(reddit, "urlopen", side_effect=[err, _atom_resp()]), \
             patch.object(reddit.time, "sleep") as slept:
            reddit._fetch_subreddit_rss("NVDA", "stocks", 5, 5.0)
        slept.assert_called_once_with(0.0)

    def test_headerless_429_fallback_is_jittered(self):
        # No Retry-After -> our own ~5s fallback, jittered so concurrent runs
        # don't retry in lockstep (kept within a tight band).
        err = HTTPError("url", 429, "Too Many Requests", {}, None)
        with patch.object(reddit, "urlopen", side_effect=[err, _atom_resp()]), \
             patch.object(reddit.time, "sleep") as slept:
            reddit._fetch_subreddit_rss("NVDA", "stocks", 5, 5.0)
        slept.assert_called_once()
        (wait,), _ = slept.call_args
        assert 48.0 <= wait <= 72.0  # 60s +/-20% jitter


@pytest.mark.unit
class TestChunkedTransferErrorsHandled:
    """IncompleteRead/RemoteDisconnected come from http.client and are NOT
    OSErrors, so they were previously uncaught and crashed the pipeline (#1024)."""

    def test_rss_incomplete_read_reports_unavailable(self):
        with patch.object(reddit, "urlopen", return_value=_raise(http.client.IncompleteRead(b""))):
            assert reddit._fetch_subreddit_rss("NVDA", "stocks", 5, 5.0) is None

    def test_oversized_rss_feed_is_refused_not_parsed(self):
        # A hostile/misbehaving endpoint streaming an unbounded body must not be
        # read into memory before parsing; overflow degrades to an empty feed.
        big = _resp(lambda: b"x" * 100)
        with patch.object(reddit, "_MAX_FEED_BYTES", 10), \
             patch.object(reddit, "urlopen", return_value=big):
            assert reddit._fetch_subreddit_rss("NVDA", "stocks", 5, 5.0) is None


@pytest.mark.unit
class TestFormatterHandlesRssPosts:
    def test_rss_posts_omit_fake_counts_and_note_source(self):
        rss_posts = [{
            "title": "NVDA pops", "score": None, "num_comments": None,
            "created_utc": reddit._iso_to_timestamp("2026-05-20T14:30:00Z"),
            "selftext": "great quarter", "source": "rss",
        }]
        with patch.object(reddit, "_fetch_subreddit_rss", return_value=rss_posts):
            out = reddit.fetch_reddit_posts("NVDA", subreddits=("stocks",))
        assert "↑" not in out  # RSS has no scores; none are invented
        assert "NVDA pops" in out
        assert "great quarter" in out


@pytest.mark.unit
class TestCryptoSearchTerm:
    """A crypto pair (BTC-USD) barely matches Reddit text; search the base (#1113)."""

    def _captured_ticker(self, ticker):
        seen = {}

        def fake_fetch(t, subs, limit, timeout, **kwargs):
            seen["ticker"] = t
            return []

        with patch.object(reddit, "_fetch_subreddit_rss", side_effect=fake_fetch):
            reddit.fetch_reddit_posts(ticker, subreddits=("stocks",))
        return seen["ticker"]

    def test_crypto_pair_searches_base(self):
        assert self._captured_ticker("BTC-USD") == "BTC"

    def test_equity_passes_through(self):
        assert self._captured_ticker("NVDA") == "NVDA"


@pytest.mark.unit
class TestOneRequestForAllSubreddits:
    """Reddit's anonymous RSS allows about one request per minute per IP, so a
    request per subreddit spent a back-off on nearly every run. One combined
    feed (``r/a+b+c``) carries each entry's subreddit, so nothing is lost."""

    def _post(self, sub, title="NVDA pops"):
        return {"title": title, "score": None, "num_comments": None,
                "created_utc": reddit._iso_to_timestamp("2026-05-20T14:30:00Z"),
                "selftext": "", "source": "rss", "subreddit": sub}

    def test_all_subreddits_share_one_request(self):
        calls = []

        def record(t, subs, limit, timeout):
            calls.append((subs, limit))
            return []

        with patch.object(reddit, "_fetch_subreddit_rss", side_effect=record):
            reddit.fetch_reddit_posts("NVDA", subreddits=("a", "b", "c"), limit_per_sub=5)
        # One full page, so a busy subreddit cannot crowd the others out.
        assert calls == [("a+b+c", reddit._FEED_PAGE)]

    def test_posts_are_grouped_back_by_subreddit(self):
        posts = [self._post("b", "FROM B"), self._post("a", "FROM A")]
        with patch.object(reddit, "_fetch_subreddit_rss", return_value=posts):
            out = reddit.fetch_reddit_posts("NVDA", subreddits=("a", "b"))
        assert out.index("r/a") < out.index("FROM A") < out.index("r/b") < out.index("FROM B")

    def test_failed_request_is_unavailable_not_silence(self):
        # #1295: a throttled fetch must not read as "no posts found".
        with patch.object(reddit, "_fetch_subreddit_rss", return_value=None):
            out = reddit.fetch_reddit_posts("NVDA", subreddits=("a", "b"))
        assert "Reddit unavailable" in out
        assert "no Reddit posts found" not in out

    def test_genuine_empty_still_reports_no_posts(self):
        with patch.object(reddit, "_fetch_subreddit_rss", return_value=[]):
            out = reddit.fetch_reddit_posts("NVDA", subreddits=("a", "b"))
        assert "no Reddit posts found" in out
        assert "unavailable" not in out

    def test_subreddit_with_no_posts_is_listed_when_others_have_some(self):
        with patch.object(reddit, "_fetch_subreddit_rss", return_value=[self._post("a")]):
            out = reddit.fetch_reddit_posts("NVDA", subreddits=("a", "b"))
        assert "r/b: <no posts found" in out


@pytest.mark.unit
def test_posts_from_an_unrequested_or_unnamed_subreddit_are_not_dropped():
    posts = [
        {"title": "ELSEWHERE", "created_utc": None, "selftext": "", "subreddit": "options"},
        {"title": "NO LABEL", "created_utc": None, "selftext": "", "subreddit": ""},
    ]
    with patch.object(reddit, "_fetch_subreddit_rss", return_value=posts):
        out = reddit.fetch_reddit_posts("NVDA", subreddits=("a", "b"))
    assert "ELSEWHERE" in out and "r/options" in out
    assert "NO LABEL" in out


@pytest.mark.unit
def test_each_subreddit_keeps_its_own_quota():
    busy = [{"title": f"A{i}", "created_utc": None, "selftext": "", "subreddit": "a"} for i in range(9)]
    quiet = [{"title": "B0", "created_utc": None, "selftext": "", "subreddit": "b"}]
    with patch.object(reddit, "_fetch_subreddit_rss", return_value=busy + quiet):
        out = reddit.fetch_reddit_posts("NVDA", subreddits=("a", "b"), limit_per_sub=3)
    assert "A0" in out and "A2" in out and "A3" not in out  # capped per subreddit
    assert "B0" in out                                        # not crowded out


@pytest.mark.unit
def test_empty_subreddit_on_a_full_page_is_not_called_empty():
    # A full page may have cut a quieter subreddit's posts off, so its absence
    # from the page is not evidence of no posts.
    full = [{"title": f"A{i}", "created_utc": None, "selftext": "", "subreddit": "a"}
            for i in range(reddit._FEED_PAGE)]
    with patch.object(reddit, "_fetch_subreddit_rss", return_value=full):
        out = reddit.fetch_reddit_posts("NVDA", subreddits=("a", "b"))
    assert "r/b: <no posts found" not in out
    assert f"newest {reddit._FEED_PAGE}" in out


def _screen_out(*dropped):
    """A screen that drops posts whose text starts with one of ``dropped``."""
    def screen(texts):
        return [not t.startswith(dropped) for t in texts], "Screened: note"
    return screen


@pytest.mark.unit
def test_screened_out_posts_free_their_subreddit_slots():
    posts = [{"title": t, "created_utc": None, "selftext": "", "subreddit": "a"}
             for t in ("SPAM1", "SPAM2", "A1", "A2")]
    with patch.object(reddit, "_fetch_subreddit_rss", return_value=posts):
        out = reddit.fetch_reddit_posts("NVDA", subreddits=("a",), limit_per_sub=2,
                                        screen=_screen_out("SPAM"))
    assert out.startswith("Screened: note")
    assert "A1" in out and "A2" in out and "SPAM" not in out


@pytest.mark.unit
def test_a_subreddit_emptied_by_screening_is_not_called_empty():
    posts = [{"title": "SPAM", "created_utc": None, "selftext": "", "subreddit": "b"},
             {"title": "A1", "created_utc": None, "selftext": "", "subreddit": "a"}]
    with patch.object(reddit, "_fetch_subreddit_rss", return_value=posts):
        out = reddit.fetch_reddit_posts("NVDA", subreddits=("a", "b"), screen=_screen_out("SPAM"))
    assert "r/b: <no posts about NVDA after screening>" in out


@pytest.mark.unit
def test_an_unavailable_screen_keeps_every_post_and_says_so():
    posts = [{"title": "A1", "created_utc": None, "selftext": "", "subreddit": "a"}]

    def unavailable(texts):
        return [True] * len(texts), "<Jev screening unavailable (HTTP 529); posts are unscreened>"

    with patch.object(reddit, "_fetch_subreddit_rss", return_value=posts):
        screened = reddit.fetch_reddit_posts("NVDA", subreddits=("a", "b"), screen=unavailable)
        plain = reddit.fetch_reddit_posts("NVDA", subreddits=("a", "b"))
    assert screened == "<Jev screening unavailable (HTTP 529); posts are unscreened>\n\n" + plain


@pytest.mark.unit
@pytest.mark.parametrize("ticker, expected", [
    ("NVDA", ("wallstreetbets", "stocks", "investing")),
    ("GOLD", ("wallstreetbets", "stocks", "investing")),
    ("BTC-USD", ("Bitcoin", "CryptoCurrency", "CryptoMarkets")),
    ("ETH-USD", ("ethereum", "CryptoCurrency", "CryptoMarkets")),
    ("SOL-USD", ("solana", "CryptoCurrency", "CryptoMarkets")),
    ("DOGE-USD", ("CryptoCurrency", "CryptoMarkets")),
    ("GC=F", ("Gold", "Commodities", "FuturesTrading")),
    ("XAUUSD+", ("Gold", "Commodities", "FuturesTrading")),
    ("SI=F", ("Silverbugs", "Commodities", "FuturesTrading")),
    ("CL=F", ("Commodities", "FuturesTrading")),
    ("NG=F", ("Commodities", "FuturesTrading")),
    ("ES=F", ("FuturesTrading",)),
])
def test_a_crypto_ticker_is_searched_in_crypto_communities(ticker, expected):
    assert reddit.subreddits_for(ticker) == expected


@pytest.mark.unit
@pytest.mark.parametrize("ticker, expected", [
    ("NVDA", "NVDA"),
    ("GOLD", "GOLD"),
    ("BTC-USD", "BTC"),
    ("GC=F", "gold"),
    ("XAUUSD", "gold"),
    ("SI=F", "silver"),
    ("CL=F", "oil"),
    ("NG=F", "natural gas"),
    ("ES=F", "ES"),
])
def test_search_query_translates_crypto_and_futures(ticker, expected):
    assert reddit.search_query_for(ticker) == expected


@pytest.mark.unit
def test_a_crypto_pair_is_fetched_from_its_communities_in_one_request():
    with patch.object(reddit, "_fetch_subreddit_rss", return_value=[]) as fetch:
        out = reddit.fetch_reddit_posts("ETH-USD")
    fetch.assert_called_once()
    query, subs = fetch.call_args.args[:2]
    assert (query, subs) == ("ETH", "ethereum+CryptoCurrency+CryptoMarkets")
    assert "r/wallstreetbets" not in out


@pytest.mark.unit
def test_a_commodity_future_is_fetched_from_commodity_communities():
    with patch.object(reddit, "_fetch_subreddit_rss", return_value=[]) as fetch:
        out = reddit.fetch_reddit_posts("GC=F")
    fetch.assert_called_once()
    query, subs = fetch.call_args.args[:2]
    assert (query, subs) == ("gold", "Gold+Commodities+FuturesTrading")
    assert "r/wallstreetbets" not in out
