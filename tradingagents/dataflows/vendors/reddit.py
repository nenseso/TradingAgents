"""Reddit search fetcher for ticker-specific discussion posts.

An enabled persistent Chrome browser reuses its saved login. Otherwise, uses
Reddit's OAuth Data API when credentials are configured. Unconfigured clients
try the public Atom/RSS feed, then the public HTML search page.
On an RSS 429 we back off once, honouring ``Retry-After``.

A fetch that fails is reported as ``<unavailable>``, never as "no posts found":
the two are different claims, and passing a rate-limited fetch off as silence
hands the sentiment analyst a signal that was never observed (#1295).

Returns formatted plaintext blocks ready for prompt injection, including a
placeholder when the source is unavailable.
"""

from __future__ import annotations

import html
import http.client
import json
import logging
import os
import random
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urljoin, urlsplit
from urllib.request import Request, urlopen

import requests

from tradingagents.dataflows.date_window import coverage_gap, in_window
from tradingagents.dataflows.symbols import crypto_base, futures_root

logger = logging.getLogger(__name__)


def _within_window(posts, start_date, end_date):
    """Keep only posts published in [start_date, end_date] (look-ahead safe).

    No window (both None) leaves the list untouched for live callers. A post with
    no ``created_utc`` epoch is dropped in a historical window (#1220).
    """
    if not (start_date and end_date):
        return posts
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    return [p for p in posts if in_window(_posted_at(p), start_dt, end_dt)]


def _posted_at(post) -> datetime | None:
    """A post's ``created_utc`` epoch as a UTC datetime, or None when missing."""
    ts = post.get("created_utc")
    return datetime.fromtimestamp(ts, tz=UTC) if ts else None


def _coverage_dates(posts) -> list:
    """Dates that bound the feed's coverage. The search is limited to the last
    week (``t=week``), so the lookback start bounds it even when nothing came
    back; a full page may have cut older matches off, so then only the posts
    themselves do."""
    dates = [_posted_at(p) for p in posts]
    if len(posts) < _FEED_PAGE:
        dates.append(datetime.now(UTC) - _SEARCH_LOOKBACK)
    return dates


_RSS = "https://www.reddit.com/r/{sub}/search.rss?{qs}"
_WEB_SEARCH = "https://www.reddit.com/r/{sub}/search/?{qs}"
_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
_API_SEARCH = "https://oauth.reddit.com/r/{sub}/search"
# Identify the application on anonymous requests.
_UA = "tradingagents/0.2 (+https://github.com/TauricResearch/TradingAgents)"
_ATOM_NS = {"atom": "http://www.w3.org/2005/Atom"}

# Default subreddits ordered roughly by signal density for ticker-specific
# discussion. wallstreetbets has the most volume but most noise; stocks /
# investing trend more measured. Caller can override.
DEFAULT_SUBREDDITS = ("wallstreetbets", "stocks", "investing")

# Crypto is discussed in crypto communities, where a coin's own subreddit carries
# most of it; the stock subreddits above barely mention it.
CRYPTO_SUBREDDITS = ("CryptoCurrency", "CryptoMarkets")
_COIN_SUBREDDITS = {"BTC": "Bitcoin", "ETH": "ethereum", "SOL": "solana"}

# Commodity and index futures reach us as Yahoo ``<ROOT>=F`` symbols (e.g.
# ``GC=F``) that almost nobody types on Reddit. Search the underlying market's
# plain name (or contract root) in commodity/futures communities instead.
COMMODITY_SUBREDDITS = ("Commodities", "FuturesTrading")
FUTURES_SUBREDDITS = ("FuturesTrading",)
_COMMODITY_FUTURES: dict[str, tuple[str, tuple[str, ...]]] = {
    "GC": ("gold", ("Gold",) + COMMODITY_SUBREDDITS),
    "SI": ("silver", ("Silverbugs",) + COMMODITY_SUBREDDITS),
    "PL": ("platinum", COMMODITY_SUBREDDITS),
    "PA": ("palladium", COMMODITY_SUBREDDITS),
    "HG": ("copper", COMMODITY_SUBREDDITS),
    "CL": ("oil", COMMODITY_SUBREDDITS),
    "BZ": ("oil", COMMODITY_SUBREDDITS),
    "NG": ("natural gas", COMMODITY_SUBREDDITS),
}


def subreddits_for(ticker: str) -> tuple[str, ...]:
    """The subreddits searched for ``ticker``: crypto communities for a crypto
    pair, commodity/futures communities for a futures contract, and the default
    stock communities otherwise."""
    base = crypto_base(ticker)
    if base:
        coin = _COIN_SUBREDDITS.get(base)
        return ((coin,) if coin else ()) + CRYPTO_SUBREDDITS
    root = futures_root(ticker)
    if root:
        if root in _COMMODITY_FUTURES:
            return _COMMODITY_FUTURES[root][1]
        return FUTURES_SUBREDDITS
    return DEFAULT_SUBREDDITS


def search_query_for(ticker: str) -> str:
    """The Reddit search query used for ``ticker``.

    Yahoo-formatted crypto pairs (``BTC-USD``) and futures (``GC=F``) rarely
    appear verbatim in Reddit posts; translate them to the asset term people
    actually write while leaving equities and ETFs untouched.
    """
    base = crypto_base(ticker)
    if base:
        return base
    root = futures_root(ticker)
    if root:
        if root in _COMMODITY_FUTURES:
            return _COMMODITY_FUTURES[root][0]
        return root
    return ticker

# Reddit's maximum page size. A week of posts for a ticker across the default
# subreddits fits well inside one page, which keeps a high-volume subreddit from
# crowding the others out of a combined search.
_FEED_PAGE = 100
_SCREEN_CHARS = 1000   # of a post's title and body sent for screening


_SEARCH_LOOKBACK = timedelta(days=7)  # matches t=week below


def _search_qs(ticker: str, limit: int) -> str:
    return urlencode({
        "q": ticker,
        "restrict_sr": "on",
        "sort": "new",
        "t": "week",  # last 7 days
        "limit": limit,
    })


def _iso_to_timestamp(iso_str: str | None) -> float | None:
    """Parse an Atom ``published`` timestamp to a UTC epoch, or None."""
    if not iso_str:
        return None
    try:
        normalized = iso_str[:-1] + "+00:00" if iso_str.endswith("Z") else iso_str
        return datetime.fromisoformat(normalized).timestamp()
    except (ValueError, TypeError):
        return None


def _strip_html(content: str) -> str:
    """Reduce the HTML body Reddit embeds in an Atom entry to plain text."""
    if not content:
        return ""
    # Reddit wraps the real selftext between SC_OFF / SC_ON markers.
    if "<!-- SC_OFF -->" in content and "<!-- SC_ON -->" in content:
        content = content.split("<!-- SC_OFF -->")[1].split("<!-- SC_ON -->")[0]
    text = re.sub(r"<[^>]+>", " ", content)
    return " ".join(html.unescape(text).split())


# Headerless-429 backoff when Reddit gives no Retry-After. Measured against
# /r/{sub}/search.rss, a retry still 429s at 8s, 10s and 30s of spacing and
# succeeds at 60s, so a shorter wait spends the one retry on a request that
# cannot succeed (#1295). Jittered so several analyses sharing an IP don't
# retry in lockstep and re-collide on the limit.
_RETRY_FALLBACK_SECONDS = 60.0


def _jitter(seconds: float, frac: float = 0.2) -> float:
    """Return ``seconds`` with +/-``frac`` random jitter, to desynchronize
    concurrent runs pacing against the same per-IP limit."""
    return seconds * (1.0 + random.uniform(-frac, frac))


def _retry_after_seconds(exc: HTTPError) -> float | None:
    """Seconds to wait from a 429's ``Retry-After`` header, capped at 60s.

    The cap matches ``_RETRY_FALLBACK_SECONDS``: honouring less than we would
    wait on our own would spend the one retry on a request we already know is
    too early.

    Returns ``None`` only when the header is absent or unparseable; a valid
    ``Retry-After: 0`` returns ``0.0`` (retry at once), not ``None``.
    """
    try:
        val = exc.headers.get("Retry-After") if getattr(exc, "headers", None) else None
        return min(float(val), 60.0) if val is not None else None
    except (ValueError, TypeError, AttributeError):
        return None


# Reddit search feeds are small (a page of results); cap the read so a
# compromised or misbehaving endpoint can't stream an unbounded body into
# memory before we parse it. Overflow raises http.client.HTTPException, which
# both fetch paths already treat as a failed fetch (degrade to empty / RSS).
_MAX_FEED_BYTES = 5 * 1024 * 1024


def _read_capped(resp) -> bytes:
    """Read a response body bounded to ``_MAX_FEED_BYTES``, raising on overflow."""
    data = resp.read(_MAX_FEED_BYTES + 1)
    if len(data) > _MAX_FEED_BYTES:
        raise http.client.HTTPException(
            f"Reddit feed exceeded {_MAX_FEED_BYTES} bytes; refusing to parse"
        )
    return data


def _api_json(response: requests.Response) -> dict:
    with response:
        if not 200 <= response.status_code < 300:
            raise requests.HTTPError(response=response)
        body = bytearray()
        for chunk in response.iter_content(65536):
            if len(body) + len(chunk) > _MAX_FEED_BYTES:
                raise ValueError("Reddit API response too large")
            body.extend(chunk)
        payload = json.loads(body)
        if not isinstance(payload, dict):
            raise ValueError("Invalid Reddit API response")
        return payload


def _api_error(exc: Exception) -> str:
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__


def _oauth_headers(timeout: float, *, required: bool) -> dict[str, str] | None:
    token = os.environ.get("REDDIT_ACCESS_TOKEN", "").strip()
    client_id = os.environ.get("REDDIT_CLIENT_ID", "").strip()
    secret = os.environ.get("REDDIT_CLIENT_SECRET", "").strip()
    if not (token or client_id or secret) and not required:
        return None
    if not token and not (client_id and secret):
        raise ValueError("configure REDDIT_ACCESS_TOKEN or both REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET")
    user_agent = os.environ.get("REDDIT_USER_AGENT", "").strip()
    if not user_agent:
        raise ValueError("configure REDDIT_USER_AGENT for the approved Reddit app")
    headers = {"User-Agent": user_agent}
    if not token:
        try:
            payload = _api_json(requests.post(
                _TOKEN_URL, auth=(client_id, secret), data={"grant_type": "client_credentials"},
                headers=headers, timeout=timeout, allow_redirects=False, stream=True,
            ))
        except (requests.RequestException, ValueError) as exc:
            raise ValueError(f"token request failed ({_api_error(exc)})") from exc
        token = payload.get("access_token")
        if not isinstance(token, str) or not token.strip():
            raise ValueError("token request returned no access token")
    return {**headers, "Authorization": f"Bearer {token}"}


def _api_search(ticker: str, sub: str, headers: dict[str, str], timeout: float) -> list[dict]:
    payload = _api_json(requests.get(
        _API_SEARCH.format(sub=quote(sub, safe="")), headers=headers,
        params={"q": ticker, "restrict_sr": "true", "sort": "new", "t": "week",
                "limit": _FEED_PAGE, "raw_json": 1},
        timeout=timeout, allow_redirects=False, stream=True,
    ))
    listing = payload.get("data")
    if not isinstance(listing, dict) or not isinstance(listing.get("children"), list):
        raise ValueError("Invalid Reddit search listing")
    posts = []
    for child in listing["children"][:_FEED_PAGE]:
        item = child.get("data") if isinstance(child, dict) else None
        if not isinstance(item, dict) or not isinstance(item.get("title"), str):
            raise ValueError("Invalid Reddit post")
        try:
            created = float(item["created_utc"])
            datetime.fromtimestamp(created, tz=UTC)
        except (KeyError, TypeError, ValueError, OSError, OverflowError):
            created = None
        posts.append({
            "title": item["title"],
            "selftext": item["selftext"] if isinstance(item.get("selftext"), str) else "",
            "created_utc": created,
            "subreddit": sub,
        })
    return posts


def _fetch_subreddit_rss(
    ticker: str,
    sub: str,
    limit: int,
    timeout: float,
    _retry: bool = True,
) -> list[dict] | None:
    """Default path: parse the public Atom search feed for a subreddit.

    ``sub`` may be one subreddit or several joined with ``+``. On a 429 (Reddit's
    per-IP rate limit) we back off once — honouring ``Retry-After`` when
    present — before giving up, so a transient burst doesn't blank the feed.

    Returns ``[]`` when the search ran and matched nothing, and ``None`` when
    the fetch itself failed. The caller must keep these apart: rendering a
    failed fetch as "no posts found" hands the sentiment analyst an absence of
    discussion that was never observed (#1295).
    """
    url = _RSS.format(sub=sub, qs=_search_qs(ticker, limit))
    req = Request(url, headers={"User-Agent": _UA})
    try:
        with urlopen(req, timeout=timeout) as resp:
            root = ET.fromstring(_read_capped(resp))
    except HTTPError as exc:
        if exc.code == 429 and _retry:
            # Honour a server-supplied Retry-After exactly (including 0); jitter
            # only our own fallback so concurrent runs don't retry in lockstep.
            retry_after = _retry_after_seconds(exc)
            wait = retry_after if retry_after is not None else _jitter(_RETRY_FALLBACK_SECONDS)
            logger.warning(
                "Reddit RSS 429 for r/%s · %s — backing off %.1fs then retrying once",
                sub, ticker, wait,
            )
            time.sleep(wait)
            return _fetch_subreddit_rss(ticker, sub, limit, timeout, _retry=False)
        logger.warning("Reddit RSS fetch failed for r/%s · %s: %s", sub, ticker, exc)
        return None
    except (OSError, http.client.HTTPException, ET.ParseError) as exc:
        # OSError covers URLError/TimeoutError/connection resets; HTTPException
        # covers chunked-transfer errors (IncompleteRead/BadStatusLine, #1024).
        logger.warning("Reddit RSS fetch failed for r/%s · %s: %s", sub, ticker, exc)
        return None

    posts = []
    for entry in root.findall("atom:entry", _ATOM_NS)[:limit]:
        title_el = entry.find("atom:title", _ATOM_NS)
        published_el = entry.find("atom:published", _ATOM_NS)
        content_el = entry.find("atom:content", _ATOM_NS)
        category_el = entry.find("atom:category", _ATOM_NS)
        posts.append({
            "title": (title_el.text if title_el is not None else "") or "",
            "created_utc": _iso_to_timestamp(
                published_el.text if published_el is not None else None
            ),
            "selftext": _strip_html(content_el.text if content_el is not None else ""),
            # A combined feed names each entry's subreddit; a single-subreddit
            # feed may omit it, and then it can only be that one.
            "subreddit": category_el.get("term") if category_el is not None
            else (sub if "+" not in sub else ""),
        })
    return posts


class _SearchPage(HTMLParser):
    """Extract post cards from server-rendered Reddit search HTML."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.posts = []
        self.empty = False
        self._stack = []
        self._current = None
        self._root = 0

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        classes = (attrs.get("class") or "").split()
        test_id = attrs.get("data-testid")
        if test_id == "no-search-results" or "search-noresults" in classes:
            self.empty = True
        is_post = (
            tag == "shreddit-post"
            or (tag == "search-telemetry-tracker" and test_id in {"search-sdui-post", "search-post"})
            or "search-result-link" in classes
        )
        if is_post and self._current is None:
            self._root = len(self._stack)
            self._current = {
                "title": attrs.get("post-title") or "",
                "created_utc": _iso_to_timestamp(attrs.get("created-timestamp")),
                "url": attrs.get("permalink") or "",
                "title_parts": [], "fallback_title_parts": [], "body_parts": [],
            }
        field = None
        if self._current is not None:
            timestamp = attrs.get("datetime") or attrs.get("ts")
            if tag in {"time", "faceplate-timeago"} and timestamp and self._current["created_utc"] is None:
                self._current["created_utc"] = _iso_to_timestamp(timestamp)
            if (tag == "a" and "/comments/" in (attrs.get("href") or "")
                    and (not self._current["url"] or test_id in {"post-title", "post-title-text"} or "search-title" in classes)):
                self._current["url"] = attrs["href"]
            if test_id == "post-title":
                field = "fallback_title_parts"
            elif test_id == "post-title-text" or "search-title" in classes or attrs.get("slot") == "title":
                field = "title_parts"
            elif (test_id == "post-body" or attrs.get("slot") == "text-body"
                  or attrs.get("property") == "schema:articleBody" or "search-result-body" in classes):
                field = "body_parts"
        if tag not in {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}:
            self._stack.append((tag, field))

    def handle_data(self, data):
        if self._current is None:
            return
        nodes = self._stack[self._root:]
        if any(tag in {"script", "style"} for tag, _ in nodes):
            return
        for field in {field for _, field in nodes if field}:
            self._current[field].append(data)

    def handle_endtag(self, tag):
        index = next((i for i in range(len(self._stack) - 1, -1, -1)
                      if self._stack[i][0] == tag), None)
        if index is None:
            return
        if self._current is not None and index < self._root:
            raise ValueError("Reddit HTML post card is not closed")
        if self._current is not None and index == self._root:
            post = self._current
            self._current = None
            title = post["title"] or " ".join(post["title_parts"] or post["fallback_title_parts"])
            url = urlsplit(urljoin("https://www.reddit.com", post["url"]))
            match = re.match(r"^/r/([A-Za-z0-9_]+)/comments/[a-z0-9]+(?:/|$)", url.path)
            if (url.scheme != "https" or url.netloc not in {"reddit.com", "www.reddit.com", "old.reddit.com"}
                    or not match or not title.strip() or post["created_utc"] is None):
                raise ValueError("Reddit HTML post metadata is incomplete")
            self.posts.append({
                "title": " ".join(title.split()),
                "selftext": " ".join(" ".join(post["body_parts"]).split()),
                "created_utc": post["created_utc"],
                "subreddit": match[1],
                "url": f"https://www.reddit.com{url.path}",
            })
        del self._stack[index:]


def _fetch_subreddit_web(ticker: str, sub: str, limit: int, timeout: float) -> list[dict]:
    """Read one public search page, raising on blocked or unrecognized HTML."""
    url = _WEB_SEARCH.format(sub=quote(sub, safe="+"), qs=_search_qs(ticker, limit))
    req = Request(url, headers={"User-Agent": _UA, "Accept": "text/html"})
    with urlopen(req, timeout=timeout) as resp:
        content = _read_capped(resp).decode("utf-8", errors="replace")
    parser = _SearchPage()
    parser.feed(content)
    parser.close()
    if parser._current is not None or (not parser.posts and not parser.empty):
        raise ValueError("Reddit HTML has no recognizable search results (blocked or changed layout)")
    # A repeated card can occur in both a preview and the result list.
    return list({post["url"]: post for post in parser.posts}.values())[:limit]


def fetch_reddit_posts(
    ticker: str,
    subreddits: Iterable[str] | None = None,
    *,
    limit_per_sub: int = 5,
    timeout: float = 10.0,
    start_date: str | None = None,
    end_date: str | None = None,
    screen=None,
    require_oauth: bool = False,
) -> str:
    """Fetch recent Reddit posts mentioning ``ticker`` across finance
    subreddits (by default ``subreddits_for(ticker)``) and return them as a
    formatted plaintext block.

    OAuth searches each subreddit independently so a failed community does not
    erase the others. Anonymous RSS uses one combined feed to limit requests,
    falling back to one public HTML search page when the feed fails.
    Set ``require_oauth`` to verify the official API without a public RSS request.

    When ``start_date``/``end_date`` (yyyy-mm-dd) are given, posts are trimmed to
    that window so a historical run does not leak current discussion into a
    backtest (#1220).

    ``screen``, when given, takes each post's title and body and returns a keep
    flag per post and a note line that heads the block. It runs before the
    per-subreddit cut, so the posts it keeps fill the slots.
    """
    subreddits = list(subreddits or subreddits_for(ticker))
    # Crypto pairs (BTC-USD) and Yahoo futures (GC=F) rarely match Reddit text
    # verbatim; search the asset term people actually use instead.
    ticker = search_query_for(ticker)
    label = ", ".join(f"r/{s}" for s in subreddits)
    use_browser = not require_oauth and os.getenv("TRADINGAGENTS_REDDIT_BROWSER_ENABLED", "").lower() in {"true", "1", "yes"}
    try:
        headers = None if use_browser else _oauth_headers(timeout, required=require_oauth)
    except ValueError as exc:
        return f"<Reddit unavailable: official Data API (OAuth), {exc}>"
    unavailable = {}
    source = ""
    web_results = False
    failure_source = "Reddit Data API"
    if use_browser:
        try:
            from tradingagents.dataflows.vendors.reddit_browser import fetch_browser_posts

            fetched, unavailable = fetch_browser_posts(
                ticker, subreddits, limit_per_sub, timeout, start_date, end_date,
            )
        except ImportError:
            return '<Reddit unavailable: install browser support with pip install ".[reddit-browser]">'
        except (OSError, ValueError) as exc:
            return f"<Reddit unavailable: persistent Chrome browser, {exc}>"
        source = "Reddit source: persistent Chrome browser (saved session); one page per subreddit, coverage may be incomplete."
        failure_source = "Reddit browser"
        web_results = True
    elif headers is None:
        fetched = _fetch_subreddit_rss(ticker, "+".join(subreddits), _FEED_PAGE, timeout)
        if fetched is None:
            try:
                fetched = _fetch_subreddit_web(ticker, "+".join(subreddits), _FEED_PAGE, timeout)
            except (OSError, http.client.HTTPException, ValueError) as exc:
                error = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
                logger.warning("Reddit public HTML fetch failed: %s", error)
                return (f"<Reddit unavailable: public RSS fetch failed; public HTML search {error} "
                        f"({label}); this is not an absence of discussion>")
            source = "Reddit source: public HTML search; one page of results, coverage may be incomplete."
            web_results = True
    else:
        source = "Reddit source: official Data API (OAuth)."
        fetched = []
        stop_error = None
        for sub in subreddits:
            if stop_error:
                unavailable[sub.lower()] = f"request skipped after {stop_error}"
                continue
            try:
                fetched.extend(_api_search(ticker, sub, headers, timeout))
            except (requests.RequestException, ValueError) as exc:
                error = _api_error(exc)
                unavailable[sub.lower()] = error
                if error in {"HTTP 401", "HTTP 429"}:
                    stop_error = error

    window = bool(start_date and end_date)
    posts = _within_window(fetched, start_date, end_date)
    if not posts:
        gap = window and coverage_gap(
            [_posted_at(p) for p in fetched] if web_results and fetched else _coverage_dates(fetched),
            start_date, end_date,
            "Reddit search", f"discussion of {ticker.upper()}",
        )
        if gap or not unavailable:
            period = f"within {start_date}..{end_date}" if window else "in the past 7 days"
            message = gap or f"<no Reddit posts found mentioning {ticker.upper()} across {label} {period}>"
            failures = [f"r/{sub}: <unavailable: {failure_source} {unavailable[sub.lower()]}>"
                        for sub in subreddits if sub.lower() in unavailable]
            return "\n\n".join(part for part in [source, message, *failures] if part)

    def sub_of(p):
        return p.get("subreddit") or (subreddits[0] if len(subreddits) == 1 else "unknown")

    note, screened_out = "", set()
    if screen and posts:
        keep, note = screen([f"{p.get('title') or ''}\n{p.get('selftext') or ''}"[:_SCREEN_CHARS]
                             for p in posts])
        screened_out = {sub_of(p).lower() for p, kept in zip(posts, keep, strict=True) if not kept}
        posts = [p for p, kept in zip(posts, keep, strict=True) if kept]

    # Group by the subreddit each entry names, in the requested order. Nothing
    # is dropped: an unlabelled post from a one-subreddit request belongs to it,
    # and any other name gets its own block.
    by_sub = {s.lower(): (s, []) for s in subreddits}
    for p in posts:
        by_sub.setdefault(sub_of(p).lower(), (sub_of(p), []))[1].append(p)

    page_full = headers is None and (len(fetched) >= _FEED_PAGE or (web_results and bool(fetched)))
    page_size = len(fetched) if web_results else _FEED_PAGE
    blocks = [source] if source else []
    for sub, sub_posts in by_sub.values():
        if not sub_posts:
            if sub.lower() in unavailable:
                blocks.append(f"r/{sub}: <unavailable: {failure_source} {unavailable[sub.lower()]}>")
            elif sub.lower() in screened_out:
                blocks.append(f"r/{sub}: <no posts about {ticker.upper()} after screening>")
            else:
                blocks.append(
                    f"r/{sub}: <not among the newest {page_size} matches across {label}>"
                    if page_full else f"r/{sub}: <no posts found mentioning {ticker.upper()}>"
                )
            continue
        sub_posts = sub_posts[:limit_per_sub]  # the feed is newest-first
        lines = [f"r/{sub} — {len(sub_posts)} recent posts mentioning {ticker.upper()}:"]
        for p in sub_posts:
            title = (p.get("title") or "").replace("\n", " ").strip()
            created = p.get("created_utc")
            created_str = time.strftime("%Y-%m-%d", time.gmtime(created)) if created else "?"
            selftext = (p.get("selftext") or "").replace("\n", " ").strip()
            if len(selftext) > 240:
                selftext = selftext[:240] + "…"
            lines.append(
                f"  [{created_str}] {title}"
                + (f"\n    body excerpt: {selftext}" if selftext else "")
                + (f"\n    link: {p['url']}" if p.get("url") else "")
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(([note] if note else []) + blocks)
