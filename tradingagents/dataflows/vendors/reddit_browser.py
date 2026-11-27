"""Reddit collection using a persistent, separately signed-in Chrome profile."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from contextlib import contextmanager, suppress
from pathlib import Path
from urllib.parse import quote, urlsplit

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.files import locked
from tradingagents.dataflows.vendors.reddit import (
    _FEED_PAGE,
    _MAX_FEED_BYTES,
    _WEB_SEARCH,
    _search_qs,
    _SearchPage,
    _within_window,
)

_CARDS = 'search-telemetry-tracker[data-testid="search-sdui-post"]'
_EMPTY = '[data-testid="no-search-results"], .search-noresults'
_LOGIN_COMMAND = "python -m tradingagents.dataflows.vendors.reddit_browser --login"
_SIGNED_IN = """() => !!document.querySelector('#expand-user-drawer-button')
    && !document.querySelector('#login-button')
    && !!document.querySelector('a[href*="/user/"][href$="/communities"]')"""


def browser_profile_dir() -> Path:
    configured = os.environ.get("TRADINGAGENTS_REDDIT_BROWSER_PROFILE_DIR", "").strip()
    return Path(configured).expanduser() if configured else Path(get_config()["data_cache_dir"]) / "reddit-browser"


@contextmanager
def _browser_context(timeout: float):
    try:
        from playwright.sync_api import Error as PlaywrightError, sync_playwright
    except ImportError as exc:
        raise ValueError('Install browser support with pip install ".[reddit-browser]"') from exc

    profile = browser_profile_dir()
    profile.mkdir(parents=True, exist_ok=True, mode=0o700)
    with locked(profile, wait=False) as acquired:
        if not acquired:
            raise ValueError("Reddit browser profile is busy; retry when the other collection finishes")
        try:
            with sync_playwright() as playwright:
                context = playwright.chromium.launch_persistent_context(
                    str(profile), channel="chrome", headless=False,
                    # Keep the same OS credential store used by interactive Chrome.
                    ignore_default_args=["--use-mock-keychain", "--password-store=basic"],
                    timeout=max(1.0, timeout) * 1000,
                )
                context.set_default_timeout(max(1.0, timeout) * 1000)
                try:
                    yield context
                finally:
                    with suppress(PlaywrightError):
                        context.close()
        except PlaywrightError as exc:
            raise ValueError("Chrome session failed; check Chrome installation and close other uses of this profile") from exc


def _goto(page, url: str):
    response = page.goto(url, wait_until="domcontentloaded")
    if response is None:
        raise ValueError("Reddit returned no page response")
    if response.status >= 400:
        raise ValueError(f"HTTP {response.status}; refresh browser login with {_LOGIN_COMMAND}")
    if urlsplit(page.url).hostname != "www.reddit.com":
        raise ValueError(f"Reddit redirected away from the requested page; run {_LOGIN_COMMAND}")


def _parse_cards(content: str) -> list[dict]:
    if len(content.encode("utf-8")) > _MAX_FEED_BYTES:
        raise ValueError("Reddit browser page is too large")
    parser = _SearchPage()
    parser.feed(content)
    parser.close()
    if parser._current is not None or not parser.posts:
        raise ValueError("Reddit browser page has incomplete or unrecognized post cards")
    return list({post["url"]: post for post in parser.posts}.values())[:_FEED_PAGE]


def _search_posts(page, ticker: str, sub: str) -> list[dict]:
    _goto(page, _WEB_SEARCH.format(sub=quote(sub, safe=""), qs=_search_qs(ticker, _FEED_PAGE)))
    page.locator(f"{_CARDS}, {_EMPTY}").first.wait_for(state="attached")
    if not page.locator(_CARDS).count():
        return []
    content = page.locator(_CARDS).evaluate_all("cards => cards.map(card => card.outerHTML).join('\\n')")
    return [post for post in _parse_cards(content) if post["subreddit"].lower() == sub.lower()]


def _post_body(page, post: dict) -> str:
    _goto(page, post["url"])
    post_id = urlsplit(post["url"]).path.split("/")[4]
    card = page.locator(f"shreddit-post#t3_{post_id}")
    card.wait_for(state="attached")
    parsed = _parse_cards(card.evaluate("card => card.outerHTML"))
    if len(parsed) != 1 or parsed[0]["url"] != post["url"]:
        raise ValueError("Reddit returned a different post")
    return parsed[0]["selftext"]


def fetch_browser_posts(
    ticker: str,
    subreddits: list[str],
    limit_per_sub: int,
    timeout: float,
    start_date: str | None = None,
    end_date: str | None = None,
) -> tuple[list[dict], dict[str, str]]:
    from playwright.sync_api import Error as PlaywrightError

    posts, unavailable = [], {}
    with _browser_context(timeout) as context:
        search_page = context.new_page()
        detail_page = context.new_page()
        for sub in subreddits:
            try:
                found = _search_posts(search_page, ticker, sub)
            except (PlaywrightError, ValueError) as exc:
                unavailable[sub.lower()] = str(exc) if isinstance(exc, ValueError) else f"Page did not load; run {_LOGIN_COMMAND}"
                continue
            for post in _within_window(found, start_date, end_date)[:limit_per_sub]:
                try:
                    post["selftext"] = _post_body(detail_page, post)
                except (PlaywrightError, ValueError):
                    post["selftext"] = "<body unavailable: browser could not read this post>"
            posts.extend(found)
    return posts, unavailable


def _chrome_executable() -> str:
    candidates = [
        shutil.which("google-chrome"), shutil.which("chrome"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        str(Path(os.getenv("PROGRAMFILES", "")) / "Google/Chrome/Application/chrome.exe"),
        str(Path(os.getenv("LOCALAPPDATA", "")) / "Google/Chrome/Application/chrome.exe"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise ValueError("Google Chrome is not installed")


def login() -> None:
    profile = browser_profile_dir()
    profile.mkdir(parents=True, exist_ok=True, mode=0o700)
    with locked(profile, wait=False) as acquired:
        if not acquired:
            raise ValueError("Reddit browser profile is busy; close its other session first")
        # Google sign-in requires an ordinary interactive Chrome window.
        process = subprocess.Popen([
            _chrome_executable(), f"--user-data-dir={profile}", "--no-first-run",
            "--no-default-browser-check", "https://www.reddit.com/login/",
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            input("请在新打开的普通 Chrome 窗口登录 Reddit。完成后回到终端按回车保存。\n")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)
    with _browser_context(30.0) as context:
        page = context.new_page()
        _goto(page, "https://www.reddit.com/")
        page.wait_for_function(_SIGNED_IN, timeout=30_000)
    print("Reddit 登录状态已保存在 TradingAgents 专用 Chrome 配置中。", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticker", nargs="?")
    parser.add_argument("--login", action="store_true", help="Log in once using the persistent Chrome window")
    args = parser.parse_args()
    try:
        if args.login:
            login()
        elif args.ticker:
            from tradingagents.dataflows.vendors.reddit import fetch_reddit_posts

            os.environ["TRADINGAGENTS_REDDIT_BROWSER_ENABLED"] = "true"
            print(fetch_reddit_posts(args.ticker))
        else:
            parser.error("provide a ticker or --login")
    except KeyboardInterrupt:
        parser.exit(130, "Reddit browser setup cancelled.\n")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Reddit browser setup failed: {exc}\n")


if __name__ == "__main__":
    main()
