"""Persistent browser routing, profile ownership and partial Reddit failures."""

import sys
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

from tradingagents.dataflows.files import locked
from tradingagents.dataflows.vendors import reddit, reddit_browser


@pytest.fixture(autouse=True)
def browser_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("TRADINGAGENTS_REDDIT_BROWSER_ENABLED", "true")
    monkeypatch.setenv("TRADINGAGENTS_REDDIT_BROWSER_PROFILE_DIR", str(tmp_path / "profile"))
    for key in ("REDDIT_CLIENT_ID", "REDDIT_CLIENT_SECRET", "REDDIT_ACCESS_TOKEN", "REDDIT_USER_AGENT"):
        monkeypatch.delenv(key, raising=False)


@pytest.fixture
def playwright_stub(monkeypatch):
    api = ModuleType("playwright.sync_api")
    api.Error = type("PlaywrightError", (Exception,), {})
    api.sync_playwright = MagicMock()
    package = ModuleType("playwright")
    package.sync_api = api
    monkeypatch.setitem(sys.modules, "playwright", package)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", api)
    return api


def _post(title="ACME cloud"):
    return {"title": title, "selftext": "Cloud margins", "subreddit": "stocks",
            "created_utc": reddit._iso_to_timestamp("2026-05-20T14:30:00Z"),
            "url": "https://www.reddit.com/r/stocks/comments/abc123/acme/"}


def test_normal_entry_point_selects_browser_and_preserves_partial_results():
    with patch.object(reddit_browser, "fetch_browser_posts", return_value=(
        [_post()], {"investing": "HTTP 403; refresh login"},
    )) as fetch, patch.object(reddit, "_oauth_headers") as oauth, \
         patch.object(reddit, "_fetch_subreddit_rss") as rss, \
         patch.object(reddit, "_fetch_subreddit_web") as web:
        out = reddit.fetch_reddit_posts("ACME", ("stocks", "investing"),
                                        start_date="2026-05-19", end_date="2026-05-20")
    fetch.assert_called_once_with("ACME", ["stocks", "investing"], 5, 10.0, "2026-05-19", "2026-05-20")
    oauth.assert_not_called()
    rss.assert_not_called()
    web.assert_not_called()
    assert "persistent Chrome browser" in out and "ACME cloud" in out
    assert "body excerpt: Cloud margins" in out and "link: https://www.reddit.com/" in out
    assert "r/investing: <unavailable: Reddit browser HTTP 403" in out


def test_explicit_oauth_verification_does_not_use_enabled_browser():
    with patch.object(reddit_browser, "fetch_browser_posts") as fetch:
        out = reddit.fetch_reddit_posts("ACME", require_oauth=True)
    fetch.assert_not_called()
    assert "official Data API (OAuth)" in out and "REDDIT_CLIENT_ID" in out


def test_missing_optional_dependency_is_unavailable(monkeypatch):
    monkeypatch.setitem(sys.modules, "playwright.sync_api", None)
    out = reddit.fetch_reddit_posts("ACME", ("stocks",))
    assert "Reddit unavailable" in out and "reddit-browser" in out
    assert "no posts" not in out


def test_profile_lock_prevents_simultaneous_chrome_launch(playwright_stub):
    profile = reddit_browser.browser_profile_dir()
    profile.mkdir()
    with locked(profile, wait=False) as acquired:
        assert acquired
        out = reddit.fetch_reddit_posts("ACME", ("stocks",))
    assert "profile is busy" in out and "no posts" not in out
    playwright_stub.sync_playwright.assert_not_called()


def test_browser_context_reuses_profile_and_releases_it_after_error(playwright_stub):
    driver = playwright_stub.sync_playwright.return_value.__enter__.return_value
    context = driver.chromium.launch_persistent_context.return_value
    with reddit_browser._browser_context(5) as first:
        assert first is context
    with pytest.raises(ValueError, match="failed read"), reddit_browser._browser_context(5):
        raise ValueError("failed read")
    assert context.close.call_count == 2
    assert driver.chromium.launch_persistent_context.call_count == 2
    for call in driver.chromium.launch_persistent_context.call_args_list:
        assert call.args == (str(reddit_browser.browser_profile_dir()),)
        assert call.kwargs["channel"] == "chrome"
        assert call.kwargs["ignore_default_args"] == ["--use-mock-keychain", "--password-store=basic"]
    with locked(reddit_browser.browser_profile_dir(), wait=False) as acquired:
        assert acquired


def test_collector_keeps_titles_when_body_or_another_subreddit_fails(playwright_stub):
    context = MagicMock()
    with patch.object(reddit_browser, "_browser_context") as manager, \
         patch.object(reddit_browser, "_search_posts", side_effect=[[_post()], ValueError("HTTP 403")]), \
         patch.object(reddit_browser, "_post_body", side_effect=ValueError("HTTP 403")):
        manager.return_value.__enter__.return_value = context
        posts, unavailable = reddit_browser.fetch_browser_posts("ACME", ["stocks", "investing"], 5, 10)
    assert posts[0]["title"] == "ACME cloud"
    assert "body unavailable" in posts[0]["selftext"]
    assert unavailable == {"investing": "HTTP 403"}


def test_browser_does_not_read_bodies_outside_analysis_window(playwright_stub):
    with patch.object(reddit_browser, "_browser_context"), \
         patch.object(reddit_browser, "_search_posts", return_value=[_post()]), \
         patch.object(reddit_browser, "_post_body") as body:
        reddit_browser.fetch_browser_posts("ACME", ["stocks"], 5, 10, "2024-01-01", "2024-01-08")
    body.assert_not_called()


def test_search_parses_rendered_html_and_accepts_explicit_empty():
    page = MagicMock()
    page.url = "https://www.reddit.com/r/stocks/search/"
    page.goto.return_value.status = 200
    page.locator.return_value.count.return_value = 1
    page.locator.return_value.evaluate_all.return_value = """
      <search-telemetry-tracker data-testid="search-sdui-post">
        <a data-testid="post-title-text" href="/r/stocks/comments/abc123/acme/">ACME cloud</a>
        <faceplate-timeago ts="2026-05-20T14:30:00Z"></faceplate-timeago>
      </search-telemetry-tracker>"""
    assert reddit_browser._search_posts(page, "ACME", "stocks")[0]["title"] == "ACME cloud"
    page.locator.return_value.count.return_value = 0
    assert reddit_browser._search_posts(page, "ACME", "stocks") == []


def test_post_body_links_and_timestamps_do_not_replace_post_identity():
    card = """<shreddit-post post-title="ACME cloud"
        permalink="/r/stocks/comments/abc123/acme/" created-timestamp="2026-05-20T14:30:00Z">
      <div property="schema:articleBody"><p>See
        <a href="/r/stocks/comments/def456/other/">the earlier discussion</a>.
        <time datetime="2026-05-19T14:30:00Z">yesterday</time>
      </p></div>
    </shreddit-post>"""
    parsed = reddit_browser._parse_cards(card)
    assert parsed[0]["url"] == _post()["url"]
    assert parsed[0]["created_utc"] == _post()["created_utc"]
    assert "earlier discussion" in parsed[0]["selftext"]


def test_login_uses_ordinary_chrome_before_verifying_saved_session():
    process = MagicMock()
    process.poll.return_value = None
    with patch.object(reddit_browser, "_chrome_executable", return_value="/installed/chrome"), \
         patch.object(reddit_browser.subprocess, "Popen", return_value=process) as spawn, \
         patch.object(reddit_browser, "_browser_context") as verify, \
         patch.object(reddit_browser, "_goto"), \
         patch("builtins.input") as user_input:
        def completed_login(_prompt):
            verify.assert_not_called()
            return ""

        user_input.side_effect = completed_login
        reddit_browser.login()
    arguments = spawn.call_args.args[0]
    assert arguments[0] == "/installed/chrome"
    assert f"--user-data-dir={reddit_browser.browser_profile_dir()}" in arguments
    assert not any("remote-debugging" in argument or "automation" in argument for argument in arguments)
    process.terminate.assert_called_once()
    process.wait.assert_called_once_with(timeout=30)
    verify.assert_called_once()
