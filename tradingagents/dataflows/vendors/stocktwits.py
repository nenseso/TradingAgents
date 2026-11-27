"""StockTwits public symbol-stream fetcher.

StockTwits exposes a per-symbol message stream at
``api.stocktwits.com/api/2/streams/symbol/{ticker}.json`` that requires no
API key, no OAuth, and no registration. Each message includes a
user-labeled sentiment field (``Bullish``/``Bearish``/null), the message
body, timestamp, and posting user.

The function is deliberately self-contained: short timeout, graceful
degradation on any HTTP or parse failure, and a string return type so
the calling agent gets a uniform interface regardless of whether the
network call succeeded.
"""

from __future__ import annotations

import contextlib
import ctypes
import html
import http.client
import json
import logging
import os
import sys
import time
from datetime import datetime
from urllib.request import Request, urlopen

from tradingagents.dataflows.date_window import coverage_gap, in_window
from tradingagents.dataflows.symbols import crypto_base, futures_root

# On macOS with Python 3.13+, curl_cffi's native extension needs CoreFoundation pre-loaded
# to resolve _CFArrayAppendValue symbols in flat namespace.
if sys.platform == "darwin":
    with contextlib.suppress(Exception):
        ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
        )

try:
    from curl_cffi import requests as cffi_requests
except Exception:
    cffi_requests = None

_original_urlopen = urlopen


logger = logging.getLogger(__name__)

_API = "https://api.stocktwits.com/api/2/streams/symbol/{ticker}.json"
_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)


def _auth_headers(symbol: str) -> dict[str, str]:
    headers = {
        "User-Agent": _UA,
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": f"https://stocktwits.com/symbol/{symbol}",
    }
    token = os.getenv("STOCKTWITS_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _error_detail(exc, body: str = "") -> str:
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    detail = body[:300].replace("\n", " ")
    token = os.getenv("STOCKTWITS_TOKEN", "")
    if token:
        detail = detail.replace(token, "[redacted]")
    return f"status={status or 'unknown'} body={detail or type(exc).__name__}"


def sentiment_baseline_summary(current_ratio: float | None, history_ratios=None) -> str:
    """Interpret StockTwits against its own history when history is supplied."""
    if current_ratio is None:
        return "Baseline: unavailable (no labeled messages)."
    values = sorted(float(x) for x in (history_ratios or []) if 0 <= float(x) <= 1)
    if not values:
        return "Baseline: unavailable (StockTwits public stream has no 90/180-day history endpoint)."
    percentile = sum(value <= current_ratio for value in values) / len(values)
    note = "possible contrarian signal" if percentile <= 0.10 or percentile >= 0.90 else "within own historical range"
    return f"Baseline percentile: {percentile:.0%} ({note}; history samples={len(values)})."


def _created_at(message) -> datetime | None:
    """Parse a message's ISO 8601 ``created_at``; None when missing or malformed."""
    raw = message.get("created_at")
    if not raw:
        return None
    with contextlib.suppress(ValueError, TypeError):
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
    return None


def _within_window(messages, start_date, end_date):
    """Keep only messages published in [start_date, end_date] (look-ahead safe).

    No window (both None) leaves the list untouched for live callers. A message
    whose ``created_at`` (ISO 8601) is unparseable is dropped in a historical
    window, since we can't prove it isn't from after the as-of date (#1220).
    """
    if not (start_date and end_date):
        return messages
    start_dt = datetime.strptime(start_date, "%Y-%m-%d")
    end_dt = datetime.strptime(end_date, "%Y-%m-%d")
    return [m for m in messages if in_window(_created_at(m), start_dt, end_dt)]


def _body(message) -> str:
    """The message text; the API serves it HTML-escaped (``&amp;``, ``&#39;``)."""
    return html.unescape(message.get("body") or "")


def _stocktwits_symbol(ticker: str) -> str:
    """Map Yahoo crypto and futures symbols to StockTwits conventions.

    StockTwits lists crypto as ``<BASE>.X`` (Yahoo's ``BTC-USD`` 404s) and
    futures as ``<ROOT>_F`` (Yahoo's ``GC=F`` 404s). Other symbols pass
    through upper-cased.
    """
    base = crypto_base(ticker)
    if base:
        return f"{base}.X"
    root = futures_root(ticker)
    if root:
        return f"{root}_F"
    return ticker.strip().upper()


def fetch_stocktwits_messages(
    ticker: str,
    limit: int = 30,
    timeout: float = 10.0,
    start_date: str | None = None,
    end_date: str | None = None,
    screen=None,
) -> str:
    """Fetch recent StockTwits messages for ``ticker`` and return them as a
    formatted plaintext block ready for prompt injection.

    When ``start_date``/``end_date`` (yyyy-mm-dd) are given, messages are trimmed
    to that window, so a historical run never sees today's chatter (#1220). The
    public stream only serves recent messages, so a window it cannot reach is
    reported as unavailable rather than as silence.

    ``screen``, when given, takes the message bodies and returns a keep flag per
    message and a note line that heads the block.

    Returns a placeholder string when the endpoint is unreachable, the
    symbol has no messages, or the response shape is unexpected — the
    caller never has to special-case None or exceptions.
    """
    from tradingagents.dataflows.config import get_config
    if not get_config().get("stocktwits_enabled", True):
        return "<stocktwits unavailable: disabled by configuration>"
    symbol = _stocktwits_symbol(ticker)
    url = _API.format(ticker=symbol)
    data = None

    # Use curl_cffi with realistic browser headers & rotation to bypass Cloudflare WAF.
    # If a test patches stocktwits.urlopen, respect the mock and bypass curl_cffi.
    if cffi_requests is not None and urlopen is _original_urlopen:
        cffi_headers = {
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "en-US,en;q=0.9",
            "Origin": "https://stocktwits.com",
            "Referer": f"https://stocktwits.com/symbol/{symbol}",
            "Sec-Fetch-Dest": "empty",
            "Sec-Fetch-Mode": "cors",
            "Sec-Fetch-Site": "same-site",
        }
        token = os.getenv("STOCKTWITS_TOKEN", "").strip()
        if token:
            cffi_headers["Authorization"] = f"Bearer {token}"
        retries = max(1, int(os.getenv("STOCKTWITS_MAX_RETRIES") or get_config().get("stocktwits_max_retries", 3)))
        for attempt in range(retries):
            imp = ["chrome120", "chrome123", "safari17_0"][attempt % 3]
            try:
                resp = cffi_requests.get(
                    url, impersonate=imp, headers=cffi_headers, timeout=timeout
                )
                if resp.status_code == 200:
                    try:
                        data = resp.json()
                        break
                    except Exception:
                        logger.warning(
                            "StockTwits returned non-JSON response (likely Cloudflare challenge HTML) for %s",
                            ticker,
                        )
                elif resp.status_code in (403, 429):
                    logger.warning(
                        "StockTwits cffi fetch (%s) returned HTTP %s for %s, trying next impersonation",
                        imp,
                        resp.status_code,
                        ticker,
                    )
                    logger.warning("StockTwits response diagnostic for %s: status=%s body=%s",
                                   ticker, resp.status_code, _error_detail(resp, str(getattr(resp, "text", ""))))
                else:
                    logger.warning(
                        "StockTwits cffi fetch (%s) returned HTTP %s for %s",
                        imp,
                        resp.status_code,
                        ticker,
                    )
            except Exception as exc:
                logger.warning(
                    "StockTwits curl_cffi fetch (%s) failed for %s: %s",
                    imp,
                    ticker,
                    exc,
                )
            if data is None and attempt + 1 < retries:
                time.sleep(min(2 ** attempt, 4))

    # Fallback to standard urllib if curl_cffi unavailable, bypassed by test mock, or failed
    if data is None:
        retries = max(1, int(os.getenv("STOCKTWITS_MAX_RETRIES") or get_config().get("stocktwits_max_retries", 3)))
        for attempt in range(retries):
            req = Request(url, headers=_auth_headers(symbol))
            try:
                with urlopen(req, timeout=timeout) as resp:
                    raw = resp.read()
                    data = json.loads(raw)
                    break
            except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
                body = ""
                with contextlib.suppress(Exception):
                    body = exc.read(300).decode("utf-8", errors="replace") if hasattr(exc, "read") else ""
                detail = _error_detail(exc, body)
                logger.warning("StockTwits fetch failed for %s (attempt %d/%d): %s",
                               ticker, attempt + 1, retries, detail)
                if attempt + 1 < retries:
                    time.sleep(min(2 ** attempt, 4))
        if data is None:
            return f"<stocktwits unavailable: {detail}>"

    fetched = data.get("messages", []) if isinstance(data, dict) else []
    messages = _within_window(fetched, start_date, end_date)
    if not messages:
        if start_date and end_date:
            gap = coverage_gap(
                (_created_at(m) for m in fetched), start_date, end_date,
                "StockTwits", f"messages about ${ticker.upper()}",
            )
            return gap or (
                f"<no StockTwits messages for ${ticker.upper()} within "
                f"{start_date}..{end_date}>"
            )
        return f"<no StockTwits messages found for ${ticker.upper()}>"

    note = ""
    if screen:
        keep, note = screen([_body(m) for m in messages])
        screened = len(messages)
        messages = [m for m, kept in zip(messages, keep, strict=True) if kept]
        if not messages:
            return f"{note}\n\n<none of the {screened} StockTwits messages is about ${ticker.upper()}>"

    lines = []
    bullish = bearish = unlabeled = 0
    for m in messages[:limit]:
        created = m.get("created_at", "")
        user = (m.get("user") or {}).get("username", "?")
        entities = m.get("entities") or {}
        sentiment_obj = entities.get("sentiment") or {}
        sentiment = sentiment_obj.get("basic") if isinstance(sentiment_obj, dict) else None
        body = _body(m).replace("\n", " ").strip()
        if len(body) > 280:
            body = body[:280] + "…"

        if sentiment == "Bullish":
            bullish += 1
            tag = "Bullish"
        elif sentiment == "Bearish":
            bearish += 1
            tag = "Bearish"
        else:
            unlabeled += 1
            tag = "no-label"
        lines.append(f"[{created} · @{user} · {tag}] {body}")

    total = bullish + bearish + unlabeled
    bull_pct = round(100 * bullish / total) if total else 0
    bear_pct = round(100 * bearish / total) if total else 0
    summary = (
        f"Bullish: {bullish} ({bull_pct}%) · "
        f"Bearish: {bearish} ({bear_pct}%) · "
        f"Unlabeled: {unlabeled} · "
        f"Total: {total} most-recent messages"
    )
    from tradingagents.dataflows.config import get_config
    from tradingagents.dataflows.date_window import get_current_date
    from tradingagents.dataflows.social_baseline import observed_baseline
    if get_config().get("stocktwits_baseline_enabled", True):
        summary += "\n" + observed_baseline(ticker, end_date or get_current_date(), bullish, bearish)
    return (f"{note}\n\n" if note else "") + summary + "\n\n" + "\n".join(lines)
