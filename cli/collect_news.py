#!/usr/bin/env python3
"""Collect dated news into a TradingAgents news-cache file (version 3).

  ETF:   python scripts/collect_news.py QQQ 2026-11-11 --holdings NVDA,AAPL,MSFT --out DIR [--out DIR2]
  Stock: python scripts/collect_news.py NVDA 2026-08-05 --out DIR_A --out DIR_B
  Check: python scripts/collect_news.py --selftest

Writes <DIR>/news/<TICKER>_<DATE>.json with exclusive create (never overwrites); every --out gets
the identical text, so the a and b passes of a backtest cell see the same news.
Run it with the repository environment: .venv/bin/python scripts/collect_news.py ...

Fixed rules (identical for every ticker; README.md has the details):
  window   pubDate in [D-7 00:00 UTC, D+1 00:00 UTC); the stock layout's 60-day scan covers
           [D-60, D-7); historical runs also drop items whose text names a date after D
  sources  Google News RSS search (dated, publisher names) + Yahoo Finance RSS (summaries, latest only)
           + Federal Reserve press RSS (Monetary Policy) + the system's own SEC 8-K 48-hour block
           and 8-K Item 5.02 scan
  layouts  ETF: macro, ETF news, top-10 holdings. Stock: recent 7 days, qualifying one-line tail,
           large price moves, all 8-K filings, event-term scan, macro & market news
           Futures use the stock layout with the issuer filings and company event scan omitted.
  anchors  paired adjusted closes through D-1, benchmark from config; >=2.5 sample sd in either raw
           or beta-adjusted returns, top 5 days; fixed prior 250-session fit (minimum 120)
           market-led labels also require an extreme raw benchmark z in the same estimation window
           8-K reactions use New York acceptance time: before 16:00 on a session, else next session
  tail     remaining 7-day groups with >=1 finance outlet or >=3 outlets, ranked by outlet counts,
           then recency; fills remaining space after the complete move and 8-K sections
  archives --replay DIR is strictly offline for RSS and prices.csv; add --save-raw DIR2 to read
           DIR then DIR2, downloading only misses into DIR2 (SEC helpers use their own work cache)
  relevant the company name or ticker appears in the headline; an article is listed under one
           holding only (the one named first in the headline)
  rank     headlines sharing >=2 content words with a story's first headline form one story (exchange
           tags and billion/million ignored); stories rank by business outlets, all outlets, the
           system's _EVENT_TERMS hits, then recency
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]


def default_state_dir() -> Path:
    return Path(
        os.getenv("TRADINGAGENTS_NEWS_COLLECTOR_DIR")
        or (Path.home() / ".tradingagents" / "news-collector")
    ).expanduser()


DEFAULT_STATE_DIR = default_state_dir()
UA = "Mozilla/5.0 (compatible; news-collector)"  # generic client name, no personal details
GOOGLE = "https://news.google.com/rss/search?hl=en-US&gl=US&ceid=US:en&q="
YAHOO = "https://feeds.finance.yahoo.com/rss/2.0/headline?region=US&lang=en-US&s="
FED = "https://www.federalreserve.gov/feeds/press_all.xml"
MAX_CHARS = 40_000          # news_context_max_chars
NEWS_CACHE_VERSION = 3      # tradingagents/dataflows/news_cache.py
# 20 stock stories: one story reworded across outlets splits into small groups (GOOGL's TPU launch ranked 17-20)
MACRO_STORIES, ETF_STORIES, STOCK_STORIES, HOLDING_STORIES, MAJOR_STORIES = 10, 6, 20, 4, 10
# Google-side narrowing for the 60-day scan: word forms of the system's _EVENT_TERMS stems, in short groups
# (one ~230-char query made Google drop the after:/before: limits). The local filter is _EVENT_TERMS itself.
EVENT_QUERIES = ["(acquisition OR acquires OR merger OR contract OR partnership OR partner)",
                 "(guidance OR export OR regulator OR regulation OR regulatory OR launch OR launches)",
                 "(customer OR supply OR supplier OR funding OR financing OR loan OR guarantee)",
                 "(CEO OR executive OR management OR breakthrough)"]

# Headline aliases. Tickers not listed fall back to Yahoo's company name (yahoo_name); add one here
# (or pass --alias SYM=Name) when that name is poor, e.g. "Taiwan Semiconductor Manufacturing" misses "TSMC".
NAMES = {
    "NVDA": ["Nvidia"], "AAPL": ["Apple"], "MSFT": ["Microsoft"], "MU": ["Micron"],
    "AMZN": ["Amazon", "AWS"], "AMD": ["AMD", "Advanced Micro Devices"], "TSLA": ["Tesla"],
    "META": ["Meta Platforms", "Meta", "Facebook", "Instagram"], "GOOGL": ["Alphabet", "Google"],
    "GOOG": ["Alphabet", "Google"], "AVGO": ["Broadcom"], "COST": ["Costco"],
    "SPCX": ["SpaceX", "Space Exploration Technologies"], "MCD": ["McDonald's", "McDonalds"],
    "INTC": ["Intel"], "ORCL": ["Oracle"], "QQQ": ["QQQ", "Nasdaq-100", "Nasdaq 100"],
    "WMT": ["Walmart"], "NFLX": ["Netflix"], "PLTR": ["Palantir"], "CSCO": ["Cisco"], "ASML": ["ASML"],
    "TMUS": ["T-Mobile"], "LITE": ["Lumentum"], "CRWV": ["CoreWeave"],
    "GC=F": ["gold price", "gold prices", "gold futures", "spot gold", "COMEX gold",
             "gold falls", "gold rises", "XAU/USD", "XAUUSD"],
}
# Known non-company uses of a name, fixed up front (not tuned on results).
EXCLUDE = {"ORCL": re.compile(r"Oracle of Omaha", re.I),
           "AMZN": re.compile(r"rainforest|deforestation|Amazon (?:basin|river|region)|Brazilian Amazon", re.I),
           # added 2026-11-11 after it showed up in MCD's 60-day scan: MCD is also the Municipal Corporation of Delhi
           "MCD": re.compile(r"Delhi|Municipal Corporation", re.I)}
MIN_ARTICLES = 10  # live runs: fewer relevant articles than this for any entity means a source broke
MACRO_QUERIES = ['"Federal Reserve" OR FOMC OR Fed', "inflation OR CPI OR PPI OR PCE",
                 '"Treasury yields" OR "bond yields"', '"jobs report" OR payrolls OR unemployment',
                 '"stock market" OR "Wall Street" OR "S&P 500"', 'tariffs OR "oil prices" OR recession']
MACRO_TITLE = re.compile(r"\bFed\b|Federal Reserve|FOMC|inflation|\bCPI\b|\bPPI\b|\bPCE\b|Treasury|yield|"
                         r"\bjobs\b|payroll|unemployment|jobless|tariff|\boil\b|\bGDP\b|recession|"
                         r"rate (?:cut|hike)|stock market|Wall Street|S&P 500|\bDow\b|Nasdaq|futures", re.I)
STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "at", "by", "from", "as", "is",
    "are", "was", "were", "be", "been", "it", "its", "this", "that", "these", "those", "after", "before",
    "over", "under", "into", "out", "up", "down", "off", "than", "then", "new", "now", "not", "no", "but",
    "how", "why", "what", "who", "will", "can", "could", "would", "should", "may", "might", "has", "have",
    "had", "says", "said", "say", "amid", "ahead", "about", "more", "most", "less", "just", "stock",
    "stocks", "share", "shares", "market", "markets", "price", "investors", "investor", "buy", "sell",
    "today", "week", "year", "day", "here", "your", "you", "our", "their", "his", "her", "they", "analyst",
    "analysts", "report", "reports", "get", "gets", "big", "top", "best", "billion", "million",
    "trillion",
}
# Exchange tags such as "(NASDAQ:GOOG)", "(GOOG:NASDAQ)" or "(GOOGL)" carry no story content; left in,
# two of them alone were enough to group unrelated headlines.
_EXCH = r"(?:NASDAQ|NYSE|NYSEARCA|NYSEAMERICAN|AMEX|OTC\w*|TSX|LSE|CBOE|BATS)"
TICKER_TAG = re.compile(rf"\(?\b{_EXCH}\s*:\s*[A-Z][A-Z0-9.]*\)?|\(?\b[A-Z][A-Z0-9.]*\s*:\s*{_EXCH}\b\)?|\([A-Z]{{1,5}}\)")
# Business/financial outlets (substring of the publisher name). Stories rank by how many of these covered them,
# so widely syndicated shopping deals and local items do not outrank market news.
FINANCE_OUTLETS = re.compile(
    r"reuters|bloomberg|cnbc|wall street journal|\bwsj\b|financial times|barron|marketwatch|yahoo finance|"
    r"seeking alpha|benzinga|motley fool|investopedia|forbes|business insider|markets insider|associated press|"
    r"ap news|investor's business daily|investors\.com|barchart|zacks|tipranks|fortune|axios|new york times|"
    r"washington post|\bcnn\b|fox business|thestreet|24/7 wall st|morningstar|kiplinger|insider monkey|gurufocus|"
    r"investing\.com|nasdaq|the information|techcrunch|economist|nikkei|\bbbc\b|guardian|quartz|sherwood|"
    r"federal reserve", re.I)
BOILERPLATE = re.compile(r"[\w.+-]+@[\w-]+\.\w+|click here|subscribe|sign up", re.I)
MONTHS = "jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec"
_MON = {m: i + 1 for i, m in enumerate(MONTHS.split("|"))}


# ---------- fetching ----------
RAW: dict[str, Path | None] = {"save": None, "replay": None}
NETWORK_FETCHES = 0


def fetch(url: str) -> bytes:
    """Replay first, then the top-up archive; only a top-up miss may use the network."""
    global NETWORK_FETCHES
    name = hashlib.sha1(url.encode()).hexdigest() + ".xml"
    if RAW["replay"]:
        for directory in (RAW["replay"], RAW["save"]):
            if directory and (directory / name).is_file():
                return (directory / name).read_bytes()
        if not RAW["save"]:
            return (RAW["replay"] / name).read_bytes()
    import requests
    for attempt in range(3):  # transient 429/5xx/timeouts; a third failure stops the run
        try:
            NETWORK_FETCHES += 1
            resp = requests.get(url, headers={"User-Agent": UA}, timeout=30)
            resp.raise_for_status()
            break
        except requests.RequestException as exc:
            status = getattr(exc.response, "status_code", None)
            if attempt == 2 or (status is not None and status < 500 and status != 429):
                raise
            time.sleep(5 * (attempt + 1))
        finally:
            time.sleep(1.0)
    if RAW["save"]:
        (RAW["save"] / name).write_bytes(resp.content)
    return resp.content


def parse_rss(raw: bytes, kind: str) -> list[dict]:
    items = []
    for it in ET.fromstring(raw).iter("item"):
        # Line breaks in feed text become spaces so it can never start a Markdown line (a forged "## " section).
        title = " ".join(html.unescape(it.findtext("title") or "").splitlines()).strip()
        src = it.find("source")
        pub = " ".join((src.text or "").splitlines()).strip() if src is not None else ""
        if pub and title.endswith(" - " + pub):
            title = title[: -len(pub) - 3]
        summary = "" if kind == "google" else " ".join(
            html.unescape(re.sub(r"<[^>]+>", "", it.findtext("description") or "")).splitlines()).strip()
        if BOILERPLATE.search(summary) or norm(summary) == norm(title):
            summary = ""
        link = re.sub(r"\?utm_.*$", "", (it.findtext("link") or "").strip())
        if kind == "google":  # ~300-char opaque redirect; the full URL stays in the --save-raw feed
            link = "Google News redirect (not resolved; see saved raw feed)"
        items.append({"dt": parsedate_to_datetime(it.findtext("pubDate")).astimezone(UTC),
                      "title": title, "pub": pub, "link": link,
                      "summary": summary, "cat": it.findtext("category") or ""})
    return items


def google(query: str, start: date, end: date, split: bool) -> list[dict]:
    """Google News search for after:start before:end; a capped (100) result is re-queried day by day."""
    raw = fetch(GOOGLE + urllib.parse.quote(f"{query} after:{start} before:{end}"))
    items = parse_rss(raw, "google")
    if split and len(items) >= 100:
        for k in range(1, (end - start).days - 1):  # each window day, overlapping; merge() drops repeats
            day = start + timedelta(days=k)
            items += google(query, day - timedelta(days=1), day + timedelta(days=1), split=False)
    return items


def yahoo(symbol: str) -> list[dict]:
    try:
        return [{**i, "pub": ""} for i in parse_rss(fetch(YAHOO + urllib.parse.quote(symbol)), "yahoo")]
    except Exception as exc:  # Yahoo only adds summaries; Google is the main source
        print(f"warn: Yahoo RSS {symbol}: {exc}", file=sys.stderr)
        return []


# ---------- rules ----------
def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def alias_re(sym: str, names: list[str]) -> re.Pattern:
    # Company names start with a capital; commodity terms can appear in lowercase.
    capital = "" if sym == "GC=F" else r"(?=[A-Z])"
    aliases = "|".join(re.escape(name) for name in names)
    return re.compile(rf"\b{capital}(?i:{aliases})\b|\b{re.escape(sym)}\b")


_SUFFIX = re.compile(r"[\s,]+(?:&\s*Co\.?|Inc\.?|Incorporated|Corp\.?|Corporation|Company|Co\.?|Holdings?|Group|"
                     r"Ltd\.?|Limited|plc|PLC|N\.?V\.?|S\.?A\.?|AG|SE|LLC|L\.?P\.?|Class [A-Z]|\(The\))$")


def clean_company_name(name: str) -> str:
    """'Lumentum Holdings Inc.' -> 'Lumentum'; 'JPMorgan Chase & Co.' -> 'JPMorgan Chase'."""
    name = re.sub(r"^The\s+", "", name.strip())
    while (shorter := _SUFFIX.sub("", name)) != name:
        name = shorter
    return name


def yahoo_name(sym: str) -> str | None:
    """Headline name for a ticker missing from NAMES; goes through fetch(), so it is archived and replayed."""
    url = "https://query1.finance.yahoo.com/v1/finance/search?" + urllib.parse.urlencode(
        {"q": sym, "quotesCount": 5, "newsCount": 0})
    try:
        quotes = json.loads(fetch(url)).get("quotes", [])
    except Exception as exc:  # offline replay without an archived lookup, or Yahoo down
        print(f"warn: Yahoo name lookup for {sym} failed: {exc}", file=sys.stderr)
        return None
    q = next((q for q in quotes if q.get("symbol", "").upper() == sym), None)
    if not q:
        return None
    if q.get("quoteType") != "EQUITY":  # fund names ("Invesco QQQ Trust, Series 1") are not how headlines say it
        return sym
    return clean_company_name(q.get("longname") or q.get("shortname") or "") or None


def relevant(sym: str, title: str) -> bool:
    return bool(alias_re(sym, NAMES[sym]).search(title)) and not (sym in EXCLUDE and EXCLUDE[sym].search(title))


def dates_in(text: str) -> list[date]:
    found = []
    pats = [(r"\b(20\d\d)-(\d\d)-(\d\d)\b", "ymd"), (r"\b(20\d\d)(\d\d)(\d\d)T\d{4}", "ymd"),
            (rf"\b({MONTHS})[a-z]*\.? (\d{{1,2}}),? (20\d\d)\b", "mdy"),
            (rf"\b(\d{{1,2}}) ({MONTHS})[a-z]* (20\d\d)\b", "dmy"), (r"(20\d\d)年(\d{1,2})月(\d{1,2})日", "ymd"),
            (r"\b(\d{1,2})/(\d{1,2})/(20\d\d)\b", "mdy")]
    for pat, order in pats:
        for g in re.findall(pat, text, re.I):
            try:
                if order == "ymd":
                    found.append(date(int(g[0]), int(g[1]), int(g[2])))
                elif order == "mdy":
                    found.append(date(int(g[2]), int(g[0]) if g[0].isdigit() else _MON[g[0][:3].lower()], int(g[1])))
                else:
                    found.append(date(int(g[2]), _MON[g[1][:3].lower()], int(g[0])))
            except ValueError:
                pass
    return found


def in_range(items: list[dict], lo: date, hi: date, d: date, historical: bool) -> list[dict]:
    """Published in [lo 00:00 UTC, hi 00:00 UTC); historical runs also drop text naming a date after d."""
    def utc(x: date) -> datetime:
        return datetime(x.year, x.month, x.day, tzinfo=UTC)

    return [i for i in items if utc(lo) <= i["dt"] < utc(hi)
            and not (historical and any(x > d for x in dates_in(i["title"] + " " + i["summary"])))]


def in_window(items: list[dict], d: date, historical: bool) -> list[dict]:
    return in_range(items, d - timedelta(days=7), d + timedelta(days=1), d, historical)


def merge(google_items: list[dict], yahoo_items: list[dict]) -> list[dict]:
    """One row per headline: Google gives the publisher, Yahoo the summary and direct link."""
    rows: dict[str, dict] = {}
    for it in google_items + yahoo_items:
        k = norm(it["title"])
        if k in rows:
            r = rows[k]
            r["pub"] = r["pub"] or it["pub"]
            if it["summary"] and not r["summary"]:
                r["summary"], r["link"] = it["summary"], it["link"]
        else:
            rows[k] = dict(it)
    for r in rows.values():
        r["pub"] = r["pub"] or "Yahoo Finance (syndicated, original outlet not given)"
    return list(rows.values())


def words(title: str, drop: set[str]) -> set[str]:
    """Content words of a headline, with exchange tags such as (NASDAQ:GOOG) removed first."""
    text = TICKER_TAG.sub(" ", title).lower()
    return {w for w in re.findall(r"[a-z0-9]+", text) if len(w) > 2 and w not in STOP and w not in drop}


# shortcut: word overlap still merges distinct stories on one topic (GOOGL's Malaysia and Wyoming data centers)
# and splits rewordings of one story; a fix needs article text or embeddings, not more word rules.
def stories(items: list[dict], drop_words: set[str], event_terms: re.Pattern) -> list[list[dict]]:
    """Group headlines sharing >=2 content words with a story's first headline (no chaining);
    rank by business outlets, all outlets, event-term hits, recency."""
    toks = [words(it["title"], drop_words) for it in items]
    groups: list[list[int]] = []
    for i in sorted(range(len(items)), key=lambda i: (items[i]["dt"], items[i]["title"])):
        for g in groups:
            if len(toks[i] & toks[g[0]]) >= 2:
                g.append(i)
                break
        else:
            groups.append([i])
    out = [sorted((items[i] for i in g), reverse=True,
                  key=lambda r: (bool(FINANCE_OUTLETS.search(r["pub"])), bool(r["summary"]), r["dt"]))
           for g in groups]

    def key(m):
        hits = sum(len(event_terms.findall(r["title"] + " " + r["summary"])) for r in m)
        return (finance_outlets(m), outlets(m), hits > 0, max(r["dt"] for r in m))
    return sorted(out, key=key, reverse=True)


# ---------- stock price and filing anchors ----------
MOVE_Z_THRESHOLD = 2.5
MAX_MOVE_DAYS = 5
ESTIMATION_DAYS = 250
MIN_ESTIMATION_DAYS = 120
DOWN = re.compile(r"\b(?:falls?|fell|falling|drops?|dropped|plunges?|plunged|plunging|tumbles?|tumbled|"
                  r"sinks?|sank|sinking|slides?|slid|sliding|slumps?|slumped|declines?|declined|sell-?off|"
                  r"rout|crash(?:es|ed|ing)?|wipes?|wiped|wipeout|worst day)\b", re.I)  # noqa: FURB167
UP = re.compile(r"\b(?:jumps?|jumped|surges?|surged|soars?|soared|rall(?:y|ies|ied)|rises?|rose|rising|"
                r"climbs?|climbed|gains?|gained|spikes?|spiked|pops?|popped|record high|all-time high|"
                r"best day)\b", re.I)  # noqa: FURB167
# Official item captions: https://www.sec.gov/forms/form8-k.pdf
SEC_ITEMS = {
    "1.01": "Entry into a Material Definitive Agreement",
    "1.02": "Termination of a Material Definitive Agreement",
    "1.03": "Bankruptcy or Receivership",
    "1.04": "Mine Safety - Reporting of Shutdowns and Patterns of Violations",
    "1.05": "Material Cybersecurity Incidents",
    "2.01": "Completion of Acquisition or Disposition of Assets",
    "2.02": "Results of Operations and Financial Condition",
    "2.03": "Creation of a Direct Financial Obligation or an Obligation under an Off-Balance Sheet Arrangement of a Registrant",
    "2.04": "Triggering Events That Accelerate or Increase a Direct Financial Obligation or an Obligation under an Off-Balance Sheet Arrangement",
    "2.05": "Costs Associated with Exit or Disposal Activities",
    "2.06": "Material Impairments",
    "3.01": "Notice of Delisting or Failure to Satisfy a Continued Listing Rule or Standard; Transfer of Listing",
    "3.02": "Unregistered Sales of Equity Securities",
    "3.03": "Material Modification to Rights of Security Holders",
    "4.01": "Changes in Registrant's Certifying Accountant",
    "4.02": "Non-Reliance on Previously Issued Financial Statements or a Related Audit Report or Completed Interim Review",
    "5.01": "Changes in Control of Registrant",
    "5.02": "Departure of Directors or Certain Officers; Election of Directors; Appointment of Certain Officers; Compensatory Arrangements of Certain Officers",
    "5.03": "Amendments to Articles of Incorporation or Bylaws; Change in Fiscal Year",
    "5.04": "Temporary Suspension of Trading Under Registrant's Employee Benefit Plans",
    "5.05": "Amendments to the Registrant's Code of Ethics, or Waiver of a Provision of the Code of Ethics",
    "5.06": "Change in Shell Company Status",
    "5.07": "Submission of Matters to a Vote of Security Holders",
    "5.08": "Shareholder Director Nominations",
    "6.01": "ABS Informational and Computational Material",
    "6.02": "Change of Servicer or Trustee",
    "6.03": "Change in Credit Enhancement or Other External Support",
    "6.04": "Failure to Make a Required Distribution",
    "6.05": "Securities Act Updating Disclosure",
    "6.06": "Static Pool",
    "7.01": "Regulation FD Disclosure",
    "8.01": "Other Events",
    "9.01": "Financial Statements and Exhibits",
}


def load_prices(t, benchmark, d):
    """Adjusted closes and stock volume; a replay-only miss must never download."""
    global NETWORK_FETCHES
    import pandas as pd

    if RAW["replay"]:
        for directory in (RAW["replay"], RAW["save"]):
            if directory and (directory / "prices.csv").is_file():
                return pd.read_csv(directory / "prices.csv", index_col="date", parse_dates=True)
        if not RAW["save"]:
            raise FileNotFoundError("prices.csv missing from replay archive")
    import yfinance as yf

    NETWORK_FETCHES += 1
    data = yf.download([t, benchmark], start=str(d - timedelta(days=460)), end=str(d),
                       auto_adjust=True, progress=False)
    if data.empty:
        raise ValueError("price download returned no data")
    if isinstance(data.columns, pd.MultiIndex):
        frame = pd.DataFrame({"close": data["Close"][t], "benchmark_close": data["Close"][benchmark],
                              "volume": data["Volume"][t]})
    elif t == benchmark:
        frame = pd.DataFrame({"close": data["Close"], "benchmark_close": data["Close"], "volume": data["Volume"]})
    else:
        raise ValueError("price download did not return both symbols")
    frame.index = pd.to_datetime(frame.index).tz_localize(None).normalize()
    frame = frame.loc[frame.index.date < d].dropna(subset=["close", "benchmark_close"])
    if frame.empty:
        raise ValueError("price download has no paired closes before D")
    if RAW["save"]:
        frame.to_csv(RAW["save"] / "prices.csv", index_label="date")
    return frame


def price_moves(prices, d, days, same_benchmark=False):
    """Pure calculation: one estimation window shared by moves and filing reactions."""
    import numpy as np
    import pandas as pd

    frame = prices.copy()
    frame.index = pd.to_datetime(frame.index).tz_localize(None).normalize()
    frame = frame.loc[frame.index.date < d].sort_index().dropna(subset=["close", "benchmark_close"])
    if frame.index.has_duplicates or not np.isfinite(frame[["close", "benchmark_close"]]).all().all() \
            or (frame[["close", "benchmark_close"]] <= 0).any().any():
        return {"error": "invalid or duplicate paired closing prices"}
    returns = frame[["close", "benchmark_close"]].pct_change(fill_method=None).dropna()
    window = returns.loc[returns.index.date >= d - timedelta(days=days)]
    if window.empty:
        return {"error": "no paired returns in the detection window"}
    estimation = returns.loc[returns.index < window.index[0]].tail(ESTIMATION_DAYS)
    if len(estimation) < MIN_ESTIMATION_DAYS:
        return {"error": f"only {len(estimation)} estimation days; need at least {MIN_ESTIMATION_DAYS}"}
    raw_mean, raw_sd = estimation["close"].mean(), estimation["close"].std(ddof=1)
    if not np.isfinite(raw_sd) or raw_sd <= 0:
        return {"error": "estimation returns have no finite positive sample standard deviation"}
    scored = returns.rename(columns={"close": "return", "benchmark_close": "benchmark_return"}).copy()
    scored["z_raw"] = (scored["return"] - raw_mean) / raw_sd
    benchmark_mean = estimation["benchmark_close"].mean()
    benchmark_sd = estimation["benchmark_close"].std(ddof=1)
    scored["benchmark_z_raw"] = (scored["benchmark_return"] - benchmark_mean) / benchmark_sd if benchmark_sd > 0 else np.nan
    scored["z_res"] = np.nan
    alpha = beta = residual_sd = None
    if not same_benchmark:
        if benchmark_sd <= 0:
            return {"error": "benchmark estimation returns have zero sample standard deviation"}
        x = np.column_stack([np.ones(len(estimation)), estimation["benchmark_close"]])
        alpha, beta = np.linalg.lstsq(x, estimation["close"], rcond=None)[0]
        residual_sd = (estimation["close"] - alpha - beta * estimation["benchmark_close"]).std(ddof=1)
        if not np.isfinite(residual_sd) or residual_sd <= 0:
            return {"error": "estimation residuals have no finite positive sample standard deviation"}
        scored["z_res"] = (scored["return"] - alpha - beta * scored["benchmark_return"]) / residual_sd
    median_volume = frame.loc[estimation.index, "volume"].median()
    scored["volume_ratio"] = frame.loc[scored.index, "volume"] / median_volume if median_volume > 0 else np.nan
    scored["score"] = scored[["z_res", "z_raw"]].abs().max(axis=1)
    selected = scored.loc[(scored.index.date >= d - timedelta(days=days)) & (scored["score"] >= MOVE_Z_THRESHOLD)].sort_values("score", ascending=False, kind="stable").head(MAX_MOVE_DAYS)
    return {"error": None, "daily": scored, "moves": selected.sort_index(ascending=False),
            "trading_days": list(frame.index.date), "estimation_days": len(estimation),
            "estimation_start": estimation.index[0].date(), "estimation_end": estimation.index[-1].date(),
            "alpha": alpha, "beta": beta, "residual_sd": residual_sd, "raw_mean": raw_mean, "raw_sd": raw_sd}


def get_price_anchors(t, benchmark, d, days):
    try:
        result = price_moves(load_prices(t, benchmark, d), d, days, t == benchmark)
    except Exception as exc:  # noqa: BLE001 -- optional source failure must leave the news report usable
        result = {"error": str(exc)}
    if result["error"]:
        print(f"warn: prices {t}: {result['error']}", file=sys.stderr)
    return result


def accepted_utc(value):
    stamp = datetime.fromisoformat(value)
    return stamp.replace(tzinfo=UTC) if stamp.tzinfo is None else stamp.astimezone(UTC)


def filing_rows(data, d, days):
    """Pure point-in-time filter of EDGAR's parallel recent arrays, retaining acceptance times."""
    recent = data["filings"]["recent"]
    keys = ("form", "filingDate", "acceptanceDateTime", "items")
    if len({len(recent[k]) for k in keys}) != 1:
        raise ValueError("EDGAR recent filing arrays have inconsistent lengths")
    rows = []
    for form, filed, accepted, items in zip(*(recent[k] for k in keys), strict=True):
        if form != "8-K" or not str(d - timedelta(days=days)) <= filed <= str(d):
            continue
        stamp = accepted_utc(accepted)
        if stamp < datetime.combine(d + timedelta(days=1), datetime.min.time(), UTC):
            rows.append({"filed": filed, "accepted": stamp, "items": items})
    return sorted(rows, key=lambda r: (r["filed"], r["accepted"], r["items"]), reverse=True)


def get_8k_filings(t, d, days):
    if t.endswith("=F"):
        return None

    from tradingagents.dataflows.vendors import sec_edgar

    try:
        cik = sec_edgar.cik_for(t)
        if not cik:
            raise ValueError("no SEC CIK found")
        data = sec_edgar._cached_json(f"https://data.sec.gov/submissions/CIK{cik}.json",
                                      f"submissions_{cik}.json", max_age_seconds=3600 if d >= date.today() else None)
        return {"error": None, "rows": filing_rows(data, d, days)}
    except Exception as exc:  # noqa: BLE001 -- report the unavailable optional source without inventing filings
        print(f"warn: SEC 8-K filings {t}: {exc}", file=sys.stderr)
        return {"error": str(exc), "rows": []}


def reaction_day(accepted, trading_days):
    """Pure regular-close rule; only sessions present in the paired price data count."""
    local = accepted.astimezone(ZoneInfo("America/New_York"))
    sessions = sorted(trading_days)
    if local.date() in sessions and local.hour < 16:
        return local.date()
    return next((s for s in sessions if s > local.date()), None)


def move_stories(groups, change):
    direction = DOWN if change < 0 else UP
    chosen = groups[:1]
    if len(groups) > 1:
        chosen += [next((s for s in groups[1:] if any(direction.search(r["title"]) for r in s)), groups[1])]
    return [sorted(s, key=lambda r: not bool(direction.search(r["title"]))) for s in chosen]


def get_move_news(t, d, rows, anchors, event_terms, historical):
    result = {}
    if anchors["error"]:
        return result
    query = " OR ".join(f'"{n}"' for n in NAMES[t]) + ("" if t in NAMES[t] else f" OR {t}")
    for timestamp, move in anchors["moves"].iterrows():
        day = timestamp.date()
        lo, hi = day - timedelta(days=1), day + timedelta(days=1)
        try:
            got = rows
            if lo < d - timedelta(days=7):
                got = merge(google(query, day - timedelta(days=2), day + timedelta(days=2), split=False),
                            in_range(rows, lo, hi, d, historical))
            articles = [r for r in in_range(got, lo, hi, d, historical) if relevant(t, r["title"])]
            groups = stories(articles, set(norm(" ".join(NAMES[t] + [t])).split()), event_terms)
            result[day] = {"error": None, "groups": move_stories(groups, move["return"])}
        except Exception as exc:  # noqa: BLE001 -- a failed move-day query is explicitly unavailable
            print(f"warn: move-day news {t} {day}: {exc}", file=sys.stderr)
            result[day] = {"error": str(exc), "groups": []}
    return result


def z_text(value):
    import math

    return f"{value:+.1f} sd" if value is not None and math.isfinite(value) else "unavailable"


def move_heading(t, benchmark, day, move):
    import math

    volume = f"{move['volume_ratio']:.1f}x median" if math.isfinite(move["volume_ratio"]) else "unavailable"
    line = (f"### {day} | {t} {move['return']:+.1%} | beta-adjusted {z_text(move['z_res'])} | "
            f"raw {z_text(move['z_raw'])} | {benchmark} {move['benchmark_return']:+.1%} | volume {volume}")
    if abs(move["z_res"]) < MOVE_Z_THRESHOLD <= abs(move["z_raw"]) and abs(move["benchmark_z_raw"]) >= MOVE_Z_THRESHOLD:
        line += " | moved with the market"
    return line


def render_anchors(t, benchmark, days, anchors, news, filings):
    lines = [f"\n## Large price moves {days} days",
             (f"Days with max(|beta-adjusted z|, |raw z|) >= {MOVE_Z_THRESHOLD}, largest {MAX_MOVE_DAYS} only; "
             f"z uses sample standard deviations from the preceding {ESTIMATION_DAYS} trading days "
             f"before the detection window (minimum {MIN_ESTIMATION_DAYS})."),
             "The headlines are coverage published on the move day or the day before (UTC); they are not a confirmed cause."]
    if anchors["error"]:
        lines.append(f"Price data unavailable: {anchors['error']}")
    else:
        lines.append(f"Estimation: {anchors['estimation_start']} through {anchors['estimation_end']} "
                     f"({anchors['estimation_days']} trading days).")
        for timestamp, move in anchors["moves"].iterrows():
            day = timestamp.date()
            lines.append(move_heading(t, benchmark, day, move))
            if news[day]["error"]:
                lines.append(f"Dated articles unavailable: {news[day]['error']}")
            else:
                lines += [stock_item(s) for s in news[day]["groups"]] or ["No dated articles retrieved for this day."]
        if anchors["moves"].empty:
            lines.append("No trading day met the threshold.")
    if filings is None:
        return lines
    lines += [f"\n## SEC 8-K filings {days} days",
              ("Accepted before 16:00 America/New_York on a trading day: same-day reaction; otherwise the next "
              "trading day in the price data. Returns and z use the same estimation window as above.")]
    if filings["error"]:
        lines.append(f"SEC EDGAR unavailable: {filings['error']}")
    for row in filings["rows"]:
        codes = re.findall(r"\b\d+\.\d{2}\b", row["items"])
        items = "; ".join(code + (f" {SEC_ITEMS[code]}" if code in SEC_ITEMS else "") for code in codes) or "items unavailable"
        accepted = row["accepted"].astimezone(ZoneInfo("America/New_York"))
        if anchors["error"]:
            reaction = "reaction not computed (price data unavailable)"
        else:
            day = reaction_day(row["accepted"], anchors["trading_days"])
            if day is None:
                reaction = "reaction day not in price data yet"
            else:
                import pandas as pd

                timestamp = pd.Timestamp(day)
                if timestamp in anchors["daily"].index:
                    move = anchors["daily"].loc[timestamp]
                    reaction = (f"reaction {day} {t} {move['return']:+.1%} | beta-adjusted {z_text(move['z_res'])} | "
                                f"raw {z_text(move['z_raw'])}")
                else:
                    reaction = f"reaction {day} not computed (outside detection window)"
        lines.append(f"- {row['filed']} | SEC EDGAR Form 8-K | {items} | accepted {accepted:%Y-%m-%d %H:%M:%S %Z} | {reaction}")
    if not filings["error"] and not filings["rows"]:
        lines.append("No Form 8-K in this window.")
    return lines


def tail_stories(st, k):
    return sorted((s for s in st[k:] if finance_outlets(s) >= 1 or outlets(s) >= 3),
                  key=lambda s: (outlets(s), finance_outlets(s), max(r["dt"] for r in s)), reverse=True)


def tail_section(candidates, count):
    lines = ["\n## More stories, recent 7 days (one line each)",
             ("Further groups with at least 1 business/financial outlet or at least 3 outlets; "
             f"columns: date | outlet | headline | outlets (business/financial). Listed {count} of {len(candidates)}.")]
    lines += [f"- {s[0]['dt']:%Y-%m-%d} | {s[0]['pub']} | {s[0]['title']} | {outlets(s)} ({finance_outlets(s)})"
              for s in candidates[:count]]
    if not candidates:
        lines.append("No further stories met the condition.")
    return lines


# ---------- rendering ----------
def outlets(story: list[dict]) -> int:
    return len({r["pub"] for r in story})


def finance_outlets(story: list[dict]) -> int:
    return len({r["pub"] for r in story if FINANCE_OUTLETS.search(r["pub"])})


def coverage(story: list[dict]) -> str:
    return f"story covered by {outlets(story)} outlet(s) in window, {finance_outlets(story)} business/financial"


def etf_item(story: list[dict]) -> str:
    r = story[0]
    mode = "source summary" if r["summary"] else "headline only / 仅标题"
    lines = [f"### {r['title']} (source: {r['pub']})", f"Published: {r['dt']:%Y-%m-%d %H:%M} UTC",
             f"Content: {mode}; {coverage(story)}", f"Link: {r['link']}"]
    if r["summary"]:
        lines.append(r["summary"])
    lines += [f"Related headline: {o['dt']:%Y-%m-%d} | {o['pub']} | {o['title']}" for o in story[1:3]]
    return "\n".join(lines)


def stock_item(story: list[dict], scope: str = "company-related (source-tagged; classify relevance)") -> str:
    r = story[0]
    mode = "source summary" if r["summary"] else "headline only / 仅标题"
    lines = [f"- {r['dt']:%Y-%m-%d} | {r['pub']} | {scope} | {r['title']}",
             f"  Source: {r['link']}", f"  Content: {mode}; {coverage(story)}"]
    if r["summary"]:
        lines.append(f"  {r['summary']}")
    lines += [f"  Related headline: {o['dt']:%Y-%m-%d} | {o['pub']} | {o['title']}" for o in story[1:3]]
    return "\n".join(lines)


def provenance(d: date) -> str:
    return (f"Note: collected outside the TradingAgents pipeline from Google News search and Yahoo Finance RSS; "
            f"window {d - timedelta(days=7)} through {d} (UTC publication dates) unless a section states its own; "
            f"headlines as indexed at "
            f"collection time (later edits possible); stories ranked by distinct business/financial outlets, then all outlets. "
            f"Coverage is a sample, not proof of absence.")


def render_etf(t, d, macro, fed, etf, holdings, sec, k):
    start = d - timedelta(days=7)
    macro_txt = [etf_item([f]) for f in fed] + [etf_item(s) for s in macro[: max(0, MACRO_STORIES - len(fed))]]
    parts = [f"# Macro & Market News (as of {d}):\n{provenance(d)}\n## Global Market News, from {start} to {d}:\n\n"
             + ("\n\n".join(macro_txt) or "No macro news retrieved in this window."),
             f"# {t} ETF Market News:\n\n" + ("\n\n".join(etf_item(s) for s in etf[:ETF_STORIES]) or "No ETF-specific news retrieved in this window.")]
    blocks = []
    for sym, st in holdings.items():
        pieces = [sec[sym]] if sec.get(sym) else []
        if st:
            pieces.append("#### Media & Vendor News Coverage:\n" + "\n\n".join(etf_item(s) for s in st[:k]))
        if pieces:
            blocks.append(f"### Major Events for {sym} (Top Constituent):\n" + "\n\n".join(pieces))
    parts.append("# Top 10 Holdings Major Events & 48h Filings:\n" + ("\n\n".join(blocks) or "No specific constituent news."))
    return "\n\n".join(parts)


def render_stock(t, d, st, major, filings_502, macro, fed, sec, stats, k, benchmark, anchors, move_news, filings,
                 tail=None, tail_count=0):
    none = "No dated articles retrieved in this window; coverage unavailable or incomplete."
    lines = [f"# News coverage as of {d}", f"Entities: {t}", provenance(d), "\n## Recent 7 days"]
    lines += [stock_item(s) for s in st[:k]] or [none]
    if sec.get(t):
        lines += ["", sec[t]]
    if tail is not None:
        lines += tail_section(tail, tail_count)
    event_scan = stats["major_60d"]
    days = event_scan["days"]
    lines += render_anchors(t, benchmark, days, anchors, move_news, filings)
    if "articles" in event_scan:
        lo, hi = d - timedelta(days=days), d - timedelta(days=8)
        lines.append(f"\n## Major-event scan {days} days\n"
                     f"Window {lo} through {hi} (the recent 7 days are listed above); headlines naming {t} that match "
                     f"the system's event terms (financing, M&A, contracts, partners, guidance, export, regulation, "
                     f"launches, customers, supply, executives).")
        lines += [f"- {f} | SEC EDGAR Form 8-K Item 5.02 | company filing | Executive / management change filed (Item 5.02)"
                  for f in filings_502]
        lines += [stock_item(s) for s in major[:min(k, MAJOR_STORIES)]] or ([] if filings_502 else [none])
    lines.append(f"\n## Macro & market news, recent 7 days\n"
                 f"Federal Reserve monetary-policy releases and the most widely covered Fed, inflation, rates, jobs, "
                 f"trade and broad-market headlines; not specific to {t}.")
    lines += [stock_item([f], "macro / market") for f in fed]
    lines += [stock_item(s, "macro / market") for s in macro[: max(0, min(k, MACRO_STORIES) - len(fed))]] or \
             ([] if fed else [none])
    lines.append(f"\nCoverage metrics: articles_in_window={stats[t]['articles']}; stories={len(st)}; listed={min(k, len(st))}; "
                 f"with_summary={sum(bool(s[0]['summary']) for s in st[:k])}; "
                 f"major_event_articles={event_scan.get('articles', 'n/a')}; macro_articles={stats['macro']['articles']}."
                 f"; move_days={0 if anchors['error'] else len(anchors['moves'])}; filings_8k={len(filings['rows']) if filings is not None else 0}; "
                 f"tail_listed={tail_count}/{len(tail) if tail is not None else 0}")
    return "\n".join(lines)


# ---------- checks ----------
def validate(entry: dict, d: date, etf: bool) -> list[date]:
    """Format and hindsight checks; returns dates after D found inside 8-K filing blocks (point-in-time text)."""
    text = entry["content"]
    assert set(entry) >= {"ticker", "as_of_date", "cached_at", "version", "content"}, "missing keys"
    assert entry["version"] == NEWS_CACHE_VERSION and entry["as_of_date"] == str(d), "version/date"
    assert len(text) <= MAX_CHARS, f"content {len(text)} chars > {MAX_CHARS}"
    heads = ["# Macro & Market News (as of", "ETF Market News:", "# Top 10 Holdings Major Events"] if etf \
        else ["# News coverage as of", "## Recent 7 days", "Coverage metrics:"]
    assert all(h in text for h in heads), "section headers"
    def item_dates(section):
        return [date.fromisoformat(x) for x in re.findall(
            r"^(?:Published: |- |### )(\d{4}-\d\d-\d\d)(?: \|| )", section, re.MULTILINE)]

    remaining = text
    for heading, extra_day in (("Major-event scan", 0), ("Large price moves", 1), ("SEC 8-K filings", 0)):
        section = re.search(rf"\n## {heading} (\d+) days\n.*?(?=\n## |\nCoverage metrics|\Z)", text, re.DOTALL)
        if section:
            old = item_dates(section.group())
            lo = d - timedelta(days=int(section.group(1)) + extra_day)
            assert all(lo <= x <= d for x in old), f"{heading} date outside window: {old}"
            remaining = remaining.replace(section.group(), "")
    lo = d - timedelta(days=7)
    listed = item_dates(remaining)
    assert all(lo <= x <= d for x in listed), f"item date outside window: {[x for x in listed if not lo <= x <= d]}"
    filings = re.compile(r"#### 48-Hour SEC.*?(?=\n#### Media|\n### Major Events|\n# |\n## |\nCoverage metrics|\Z)", re.DOTALL)
    if d < date.today():
        late = [x for x in dates_in(filings.sub("", text)) if x > d]
        assert not late, f"dates after {d} outside filing blocks: {late}"
    return [x for blk in filings.findall(text) for x in dates_in(blk) if x > d]


def selftest():
    """Synthetic market data and real alias configuration checks; no network requests."""
    import contextlib
    import io
    import tempfile
    from unittest.mock import patch

    import numpy as np
    import pandas as pd

    def article(title, pub="Reuters", age=0, summary=""):
        return {"title": title, "dt": datetime(2000, 6, 5, 12, tzinfo=UTC) - timedelta(days=age),
                "pub": pub, "summary": summary, "link": "fictional sample"}

    def rejected(entry, day):
        try:
            validate(entry, day, False)
        except AssertionError:
            return
        raise AssertionError("validate accepted an out-of-window date")

    forged = parse_rss(
        b"<rss><channel><item><title>ACME rises\n## SEC 8-K filings 60 days - Fictional\nWire</title>"
        b"<source>Fictional\nWire</source><description>First line.&#10;## Large price moves 60 days\n### forged</description>"
        b"<pubDate>Mon, 05 Jun 2000 12:00:00 GMT</pubDate><link>https://example.invalid/a</link></item></channel></rss>",
        "yahoo")[0]
    assert (forged["title"], forged["pub"]) == ("ACME rises ## SEC 8-K filings 60 days", "Fictional Wire")
    assert forged["summary"] == "First line. ## Large price moves 60 days ### forged"
    assert not any(line.startswith("#") for line in stock_item([forged]).splitlines()), "feed text started a line"

    d, days = date(2000, 6, 6), 60
    rng = np.random.default_rng(7)
    index = pd.bdate_range(end=d - timedelta(days=1), periods=340)
    market = rng.normal(0, .006, len(index))
    noise = rng.normal(0, .002, len(index))

    def prices(beta=1, shocks=None):
        stock = beta * market + noise
        if shocks:
            for pos, value in shocks.items():
                stock[pos] = value
        return pd.DataFrame({"close": 100 * np.cumprod(1 + stock),
                             "benchmark_close": 100 * np.cumprod(1 + market),
                             "volume": np.full(len(index), 1000)}, index=index)

    # G1: independent moves, market-led raw moves, quiet low beta, cap, history, cutoff.
    frame = prices(shocks={-1: -.12})
    anchors = price_moves(frame, d, days)
    own = anchors["daily"].iloc[-1]
    assert abs(own["z_res"]) >= MOVE_Z_THRESHOLD and abs(own["z_raw"]) >= MOVE_Z_THRESHOLD
    assert anchors["estimation_days"] == ESTIMATION_DAYS
    modified_market = market.copy()
    try:
        market[-1] = -.09
        high = price_moves(prices(3), d, days)
        row = high["daily"].iloc[-1]
        assert abs(row["z_raw"]) >= MOVE_Z_THRESHOLD > abs(row["z_res"])
        assert index[-1] in high["moves"].index
        assert "moved with the market" in move_heading("ACME", "INDEX", index[-1].date(), row)
        low = price_moves(prices(0), d, days)
        assert index[-1] not in low["moves"].index
    finally:
        market[:] = modified_market
    # A just-over-threshold stock move with an ordinary benchmark day is not market-led.
    calm_frame = prices(.2)
    calm_base = price_moves(calm_frame, d, days)
    estimate = calm_frame["benchmark_close"].pct_change(fill_method=None).loc[
        str(calm_base["estimation_start"]):str(calm_base["estimation_end"])]
    calm_frame.iloc[-1, calm_frame.columns.get_loc("benchmark_close")] = calm_frame["benchmark_close"].iloc[-2] * (1 + estimate.mean() + estimate.std(ddof=1))
    calm_frame.iloc[-1, calm_frame.columns.get_loc("close")] = calm_frame["close"].iloc[-2] * (1 + calm_base["raw_mean"] + (MOVE_Z_THRESHOLD + .01) * calm_base["raw_sd"])
    calm = price_moves(calm_frame, d, days)
    row = calm["daily"].iloc[-1]
    assert abs(row["z_res"]) < MOVE_Z_THRESHOLD < row["z_raw"] < MOVE_Z_THRESHOLD + .02
    assert np.isclose(row["benchmark_z_raw"], 1) and index[-1] in calm["moves"].index
    assert "moved with the market" not in move_heading("ACME", "INDEX", index[-1].date(), row)
    many = price_moves(prices(shocks={-p: (-1) ** p * .15 for p in range(1, 9)}), d, days)
    assert len(many["moves"]) == MAX_MOVE_DAYS
    short = price_moves(frame.tail(145), d, days)
    assert "only" in short["error"] and "estimation days" in short["error"]
    partial = price_moves(frame.tail(210), d, days)
    assert not partial["error"] and MIN_ESTIMATION_DAYS <= partial["estimation_days"] < ESTIMATION_DAYS
    future = frame.copy()
    future.loc[pd.Timestamp(d)] = [1, 999, 99999]
    future.loc[pd.Timestamp(d + timedelta(days=1))] = [999, 1, 1]
    filtered = price_moves(future, d, days)
    pd.testing.assert_frame_equal(anchors["daily"], filtered["daily"])
    assert all(day < d for day in filtered["trading_days"])
    assert price_moves(frame, d, days, same_benchmark=True)["daily"]["z_res"].isna().all()

    # G2: New York close, weekends, DST/winter and no future session guessed.
    summer, winter = date(2000, 6, 5), date(2000, 1, 3)  # fictional Monday sessions
    for monday in (summer, winter):
        friday = monday - timedelta(days=3)
        sessions = [friday, monday, monday + timedelta(days=1)]
        for hour in (8, 12, 15):
            stamp = datetime.combine(monday, datetime.min.time(), ZoneInfo("America/New_York")).replace(hour=hour)
            assert reaction_day(stamp.astimezone(UTC), sessions) == monday
        close = datetime.combine(monday, datetime.min.time(), ZoneInfo("America/New_York")).replace(hour=16)
        assert reaction_day(close.astimezone(UTC), sessions) == monday + timedelta(days=1)
        assert reaction_day(close.replace(hour=17).astimezone(UTC), sessions) == monday + timedelta(days=1)
        friday_close = close - timedelta(days=3)
        assert reaction_day(friday_close.astimezone(UTC), sessions) == monday
        assert reaction_day(close.astimezone(UTC), [monday]) is None
    assert accepted_utc("2000-06-05T19:59:00Z").astimezone(ZoneInfo("America/New_York")).hour == 15
    assert accepted_utc("2000-01-03T20:59:00Z").astimezone(ZoneInfo("America/New_York")).hour == 15

    # G3: second story uses title direction only; stable group order, both signs and fallback.
    bullish = [article("Acme rallies on expansion"), article("Acme gains after upgrade", "Other")]
    neutral = [article("Acme appoints director", summary="stock falls and rises")]
    bearish = [article("Acme quarterly update", "Other"), article("Acme falls after results")]
    down = move_stories([bullish, neutral, bearish], -.1)
    assert down[0] == bullish and down[1][0]["title"] == "Acme falls after results"
    assert bearish[0]["title"] == "Acme quarterly update", "selection mutated the original story"
    up = move_stories([bearish, neutral, bullish], .1)
    assert up[0] == bearish and up[1] == bullish
    assert move_stories([neutral, bearish], .1) == [neutral, bearish]

    # G4: all qualifying tail groups, outlet/finance/recency order, budget and counts.
    finance = [article("Acme single finance", age=1)]
    triple = [article("Acme triple", f"Trade {i}", age=2) for i in range(3)]
    two = [article("Acme two", f"Trade {i}") for i in range(2)]
    combined = [article("Acme combined", pub) for pub in ("Reuters", "Trade 1", "Trade 2")]
    recent = [article("Acme latest finance")]
    ranked = [bullish, finance, triple, two, combined, recent]
    tail = tail_stories(ranked, 1)
    assert tail == [combined, triple, recent, finance]
    assert "Listed 2 of 4" in "\n".join(tail_section(tail, 2))
    assert "No further stories met the condition." in tail_section([], 0)

    # G5: lower boundaries in both new sections, tail checks, bounded SEC exemption.
    def doc(moved=None, filed=None, recent=None, extra=""):
        text = (f"# News coverage as of {d}\n## Recent 7 days\n"
                f"- {recent or d} | Fictional outlet | headline\n"
                f"#### 48-Hour SEC filings\nFiling text may name {d + timedelta(days=2)}.\n"
                f"\n## Large price moves {days} days\n### {moved or d - timedelta(days=days + 1)} | ACME\n"
                f"- {moved or d - timedelta(days=days + 1)} | Fictional outlet | headline\n"
                f"\n## SEC 8-K filings {days} days\n- {filed or d - timedelta(days=days)} | SEC EDGAR\n"
                f"\n## More stories, recent 7 days (one line each)\n{extra}\nCoverage metrics: x")
        return {"ticker": "ACME", "as_of_date": str(d), "cached_at": "", "version": NEWS_CACHE_VERSION, "content": text}
    assert validate(doc(), d, False) == [d + timedelta(days=2)]
    rejected(doc(moved=d - timedelta(days=days + 2)), d)
    rejected(doc(filed=d - timedelta(days=days + 1)), d)
    rejected(doc(recent=d - timedelta(days=8)), d)
    rejected(doc(extra=f"Text names {d + timedelta(days=1)} outside SEC block."), d)
    rejected(doc(extra=f"- {d - timedelta(days=8)} | P | old tail"), d)

    # Point-in-time SEC and news boundaries: cutoff is exclusive even on filing date D.
    data = {"filings": {"recent": {"form": ["8-K", "8-K", "8-K/A", "8-K", "8-K"],
             "filingDate": [str(d)] * 5,
             "acceptanceDateTime": [str(d) + "T23:59:59Z", str(d + timedelta(days=1)) + "T00:00:00Z",
                                    str(d) + "T10:00:00Z", str(d + timedelta(days=2)) + "T10:00:00Z",
                                    str(d) + "T10:00:00Z"],
             "items": ["2.02,9.01", "8.01", "5.02", "7.01", "99.99"]}}}
    filed = filing_rows(data, d, days)
    assert len(filed) == 2 and filed[0]["items"] == "2.02,9.01"
    assert [r["title"] for r in in_window([article("ok"), {**article("late"), "dt": datetime.combine(d + timedelta(days=1), datetime.min.time(), UTC)}], d, True)] == ["ok"]

    # G6: replay precedence, strict missing-file failure, top-up reuse, no sleeps offline.
    old_raw, old_count = RAW.copy(), NETWORK_FETCHES
    with tempfile.TemporaryDirectory() as tmp, patch("requests.get") as get, patch.object(time, "sleep") as sleep:
        first, second = Path(tmp) / "first", Path(tmp) / "second"
        first.mkdir()
        second.mkdir()
        try:
            RAW.update(replay=first, save=second)
            url = "https://example.invalid/fictional-feed"
            name = hashlib.sha1(url.encode()).hexdigest() + ".xml"
            (first / name).write_bytes(b"original")
            (second / name).write_bytes(b"topup")
            assert fetch(url) == b"original"
            (first / name).unlink()
            assert fetch(url) == b"topup"
            RAW["save"] = None
            try:
                fetch("https://example.invalid/missing")
            except FileNotFoundError:
                pass
            else:
                raise AssertionError("strict replay did not fail")
            missing = get_price_anchors("ACME", "INDEX", d, days)
            assert "prices.csv missing" in missing["error"]
            assert not get.called and not sleep.called
            RAW["save"] = second
            get.return_value.content = b"downloaded"
            assert fetch("https://example.invalid/new") == b"downloaded"
            assert fetch("https://example.invalid/new") == b"downloaded" and get.call_count == 1
            assert sleep.call_args.args == (1.0,)
            frame.to_csv(second / "prices.csv", index_label="date")
            pd.testing.assert_frame_equal(load_prices("ACME", "INDEX", d), frame.rename_axis("date"), check_freq=False, check_exact=False)
        finally:
            RAW.update(old_raw)
            globals()["NETWORK_FETCHES"] = old_count

    # File generation with optional-source failures and a constrained long-tail budget.
    if (REPO / "tradingagents").is_dir() and str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tradingagents.dataflows.vendors import sec_edgar

    with patch.object(sec_edgar, "cik_for", side_effect=RuntimeError("synthetic EDGAR failure")):
        failed_filings = get_8k_filings("ACME", d, days)
    assert "synthetic EDGAR failure" in failed_filings["error"]
    with patch.dict(NAMES, {"ACME": ["Acme"]}), patch("yfinance.download", side_effect=RuntimeError("synthetic download failure")), \
            patch.dict(RAW, {"replay": None, "save": None}):
        failed_prices = get_price_anchors("ACME", "INDEX", d, days)
    assert "synthetic download failure" in failed_prices["error"]
    globals()["NETWORK_FETCHES"] = old_count
    stats = {"ACME": {"articles": len(ranked)}, "major_60d": {"days": days, "articles": 0}, "macro": {"articles": 0}}
    for prices_result, filings_result, expected in [
        (missing, {"error": None, "rows": filed}, "reaction not computed (price data unavailable)"),
        (failed_prices, failed_filings, "SEC EDGAR unavailable: synthetic EDGAR failure"),
        (anchors, {"error": None, "rows": []}, "No Form 8-K in this window."),
    ]:
        news = {stamp.date(): {"error": None, "groups": []} for stamp in anchors["moves"].index}
        content = render_stock("ACME", d, ranked, [], [], [], [], {}, stats, 1, "INDEX", prices_result, news, filings_result, tail, 0)
        budget = len(render_stock("ACME", d, ranked, [], [], [], [], {}, stats, 1, "INDEX", prices_result, news, filings_result, tail, 1))
        count = 0
        for n in range(1, len(tail) + 1):
            candidate = render_stock("ACME", d, ranked, [], [], [], [], {}, stats, 1, "INDEX", prices_result, news, filings_result, tail, n)
            if len(candidate) > budget:
                break
            content, count = candidate, n
        assert count == 1 and "Listed 1 of 4" in content and len(content) <= budget and expected in content
        entry = {"ticker": "ACME", "as_of_date": str(d), "cached_at": "", "version": NEWS_CACHE_VERSION, "content": content}
        validate(entry, d, False)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ACME.json"
            path.write_text(json.dumps(entry))
            assert expected in json.loads(path.read_text())["content"]

    # Exercise main itself: optional-source failures still write validated cache files.
    from tradingagents.agents import context as agent_context
    from tradingagents.dataflows import config, event_calendar, news_cache

    for failure in ("missing archive", "download", "EDGAR", "length budget"):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root / "work"
            (work / "sec_edgar").mkdir(parents=True)
            replay = root / "replay"
            replay.mkdir()
            argv = ["collect_news.py", "ACME", str(d), "--out", str(root / "out"), "--work", str(work)]
            if failure == "missing archive":
                argv += ["--replay", str(replay)]
            else:
                argv += ["--save-raw", str(root / "save")]
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(sys, "argv", argv))
                stack.enter_context(patch.dict(os.environ, {"TRADINGAGENTS_CACHE_DIR": str(root / "system")}))
                stack.enter_context(patch.dict(NAMES, {"ACME": ["Acme"]}))
                stack.enter_context(patch.object(agent_context, "is_etf_instrument", return_value=False))
                stack.enter_context(patch.object(config, "get_config", return_value={"benchmark_ticker": "INDEX", "news_event_days": days}))
                stack.enter_context(patch.object(event_calendar, "_scan_8k_item_502", return_value=[]))
                stack.enter_context(patch.object(news_cache, "_fetch_48h_official_filings_and_releases", return_value=""))
                if failure == "length budget":
                    length_articles = [article(f"Acme topic{i} update{i}") for i in range(STOCK_STORIES + 5)]
                    stack.enter_context(patch.object(sys.modules[__name__], "google", side_effect=lambda q, start, end, split, items=length_articles:
                                                    in_range(items, start, end, d, False)))
                else:
                    stack.enter_context(patch.object(sys.modules[__name__], "google", return_value=[article("Acme results")]))
                rendered = stack.enter_context(patch.object(sys.modules[__name__], "render_stock", wraps=render_stock))
                stack.enter_context(patch.object(sys.modules[__name__], "yahoo", return_value=[]))
                stack.enter_context(patch.object(sys.modules[__name__], "fetch", side_effect=RuntimeError("synthetic RSS unavailable")))
                stack.enter_context(patch.object(sec_edgar, "cik_for", return_value="0000000001"))
                stack.enter_context(patch.object(sec_edgar, "_cached_json", side_effect=RuntimeError("synthetic EDGAR failure")) if failure == "EDGAR" else
                                    patch.object(sec_edgar, "_cached_json", return_value=data))
                if failure == "EDGAR":
                    stack.enter_context(patch.object(sys.modules[__name__], "load_prices", return_value=frame))
                download = stack.enter_context(patch("yfinance.download", side_effect=RuntimeError("synthetic download failure")))
                output, errors = io.StringIO(), io.StringIO()
                stack.enter_context(contextlib.redirect_stdout(output))
                stack.enter_context(contextlib.redirect_stderr(errors))
                main()
                entry = json.loads((root / f"out/news/ACME_{d}.json").read_text())
                validate(entry, d, False)
                if failure == "length budget":
                    args = rendered.call_args.args[:14]
                    budget = len(render_stock(*args)) + 50
                    assert len(render_stock(*args, tail_stories(args[2], args[9]))) > budget
                    argv[4] = str(root / "tight")
                    with patch.object(sys.modules[__name__], "MAX_CHARS", budget):
                        main()
                        tight = json.loads((root / f"tight/news/ACME_{d}.json").read_text())
                        validate(tight, d, False)
                        assert len(tight["content"]) <= budget
                        assert int(re.search(r"; listed=(\d+);", tight["content"])[1]) < args[9]
                    continue
                reason = {"missing archive": "prices.csv missing", "download": "synthetic download failure", "EDGAR": "synthetic EDGAR failure"}[failure]
                assert reason in entry["content"] and "warn:" in errors.getvalue()
                assert failure != "missing archive" or not download.called
    RAW.update(old_raw)
    globals()["NETWORK_FETCHES"] = old_count

    # Real alias/exclusion entries are configuration, not market-data fixtures.
    r = alias_re("MU", ["Micron"])
    assert r.search("Micron beats") and r.search("MU falls") and not r.search("mu-law") and not r.search("micron-scale")
    assert relevant("NVDA", "NVIDIA Sets Conference Call") and relevant("INTC", "Intel cuts jobs")
    assert not relevant("INTC", "Army intel says") and not relevant("ORCL", "Oracle of Omaha trims Apple")
    assert not relevant("AAPL", "apple harvest") and not relevant("AMZN", "Amazon rainforest fires")
    assert not relevant("MCD", "MCD solid waste bye-laws for Delhi") and relevant("MCD", "MCD stock slips")
    assert relevant("GC=F", "Gold falls as Treasury yields climb")
    assert relevant("GC=F", "Dollar strengthens as spot gold slides")
    assert relevant("GC=F", "Dealers track gold futures ahead of inflation data")
    assert not relevant("GC=F", "Athlete wins gold medal")
    with patch.object(sec_edgar, "cik_for") as cik_for:
        assert get_8k_filings("GC=F", d, days) is None
        cik_for.assert_not_called()
    for raw, want in [("Lumentum Holdings Inc.", "Lumentum"), ("CoreWeave, Inc.", "CoreWeave"),
                      ("JPMorgan Chase & Co.", "JPMorgan Chase"), ("The Coca-Cola Company", "Coca-Cola"),
                      ("Coca-Cola Company (The)", "Coca-Cola"), ("Alibaba Group Holding Limited", "Alibaba"),
                      ("Cisco Systems, Inc.", "Cisco Systems"), ("ASML Holding N.V.", "ASML")]:
        assert clean_company_name(raw) == want, (raw, clean_company_name(raw))

    # Preserve the original parser, relevance and grouping checks with fictional names.
    assert dates_in("Jun 5, 2000; 2000-06-06; 20000607T1200; 2000年6月8日; 6/9/2000") == \
        [date(2000, 6, 6), date(2000, 6, 7), date(2000, 6, 5), date(2000, 6, 8), date(2000, 6, 9)]
    with patch.dict(NAMES, {"ACME": ["Acme"]}), patch.dict(EXCLUDE, {"ACME": re.compile("Acme farmland")}):
        assert relevant("ACME", "Acme launches") and relevant("ACME", "ACME falls")
        assert not relevant("ACME", "acme widgets") and not relevant("ACME", "Acme farmland")
    grouped = stories([article("Acme CEO Taylor faces probe", "A"), article("Taylor probe widens at Acme", "B"),
                       article("Acme launches new chip", "C"), article("Probe of Taylor rattles Acme stock", "D")],
                      {"acme"}, re.compile("launch|ceo"))
    assert [len(s) for s in grouped] == [3, 1] and outlets(grouped[0]) == 3
    assert words("Widget rises after hours (NASDAQ:ACME) (ACME)", {"acme"}) == {"widget", "rises", "hours"}
    assert words("Acme invests billion million trillion", {"acme"}) == {"invests"}
    with contextlib.redirect_stderr(io.StringIO()):
        assert not get_move_news("ACME", d, [], failed_prices, re.compile("x"), True)
    # Retain historical-text, major-window and non-semantic grouping regressions.
    future_title = article(f"Acme meeting on {d + timedelta(days=2)}")
    assert not in_window([future_title], d, historical=True)
    major_doc = doc()
    major_doc["content"] = major_doc["content"].replace("\nCoverage metrics:",
        f"\n## Major-event scan {days} days\n- {d - timedelta(days=days)} | P | old\nCoverage metrics:")
    validate(major_doc, d, False)
    major_doc["content"] = major_doc["content"].replace(f"- {d - timedelta(days=days)} | P | old",
                                                           f"- {d - timedelta(days=days + 1)} | P | old")
    rejected(major_doc, d)
    sample = [article("Acme extends voluntary buyouts (ACME:NASDAQ)", "A"),
              article("Strong Buy case (NASDAQ:ACME)", "B"),
              article("Acme to spend billion on River campus", "C"),
              article("Example sells million of bonds to fund River", "D"),
              article("Parents decry Acme search policy for schools", "E"),
              article("Senator urges AI-free Search for schools", "F")]
    assert sorted(len(s) for s in stories(sample, {"acme", "example"}, re.compile("x"))) == [1, 1, 1, 1, 2]
    assert dates_in("3 Sep 2000") == [date(2000, 9, 3)]

    # Download API, archive cutoff and paired-close filtering are tested at the source boundary too.
    download_frame = pd.DataFrame({("Close", "ACME"): [100., 101., 102., 999.],
                                  ("Close", "INDEX"): [100., np.nan, 101., 999.],
                                  ("Volume", "ACME"): [1000, 2000, 3000, 99999]},
                                 index=pd.date_range(d - timedelta(days=3), periods=4))
    with tempfile.TemporaryDirectory() as tmp, patch.dict(RAW, {"replay": None, "save": Path(tmp)}), \
            patch("yfinance.download", return_value=download_frame) as download:
        downloaded = load_prices("ACME", "INDEX", d)
        assert list(downloaded.index.date) == [d - timedelta(days=3), d - timedelta(days=1)]
        download.assert_called_once_with(["ACME", "INDEX"], start=str(d - timedelta(days=460)), end=str(d),
                                         auto_adjust=True, progress=False)
        assert len(pd.read_csv(Path(tmp) / "prices.csv")) == 2
    globals()["NETWORK_FETCHES"] = old_count

    # Query once at the seven-day boundary, merging cached articles in the same UTC window.
    old_day = d - timedelta(days=7)
    recent_anchors = {**anchors, "moves": anchors["daily"].loc[[index[-1], pd.Timestamp(old_day)]]}
    queried = article("Acme licensing outlook", age=7)
    cached = article("Acme falls on trial", age=6)
    with patch.dict(NAMES, {"ACME": ["Acme"]}), \
            patch.object(sys.modules[__name__], "google", return_value=[queried]) as query:
        news = get_move_news("ACME", d, [article("Acme falls on results"), cached], recent_anchors, re.compile("x"), True)
        assert len(news[index[-1].date()]["groups"]) == 1
        assert {r["title"] for group in news[old_day]["groups"] for r in group} == {queried["title"], cached["title"]}
        assert sum(len(group) for group in news[old_day]["groups"]) == 2
        query.assert_called_once_with('"Acme" OR ACME', old_day - timedelta(days=2), old_day + timedelta(days=2), split=False)

    print("selftest ok: price moves; reaction days; directional stories; long tail; validation; replay/failures")


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sys_cache = Path(os.getenv("TRADINGAGENTS_CACHE_DIR") or Path.home() / ".tradingagents" / "cache").expanduser()
    ap.add_argument("ticker", nargs="?")
    ap.add_argument("date", nargs="?", help="as-of date (default: today)")
    ap.add_argument("--holdings", help="comma list; default: the system's own ETF check and holdings lookup")
    ap.add_argument("--out", action="append", default=[], help=f"cache dir, repeatable (default: {sys_cache})")
    ap.add_argument("--alias", action="append", default=[], help="SYM=Name for a ticker not in NAMES")
    state_dir = default_state_dir()
    ap.add_argument("--work", default=str(state_dir / "work"), help="scratch cache for the system's SEC/ETF lookups")
    ap.add_argument("--save-raw", help="archive feeds and prices.csv; also top up misses when used with --replay")
    ap.add_argument("--replay", help="read archive first; offline unless --save-raw supplies a top-up dir (SEC uses work cache)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.ticker:
        ap.error("ticker is required")
    t, d = a.ticker.upper(), date.fromisoformat(a.date) if a.date else date.today()
    if d > date.today():  # the CLI refuses future dates; collected today, the file would miss that day's news
        sys.exit(f"{d} is in the future (today is {date.today()}); collect on the analysis day itself")
    for spec in a.alias:
        sym, _, name = spec.rpartition("=")
        if not sym.strip() or not name.strip():
            ap.error("--alias requires SYM=Name")
        NAMES.setdefault(sym.strip().upper(), []).append(name.strip())
    global NETWORK_FETCHES
    NETWORK_FETCHES = 0
    RAW["replay"] = Path(a.replay).expanduser() if a.replay else None
    RAW["save"] = Path(a.save_raw).expanduser() if a.save_raw else (None if a.replay else state_dir / "raw" / f"{t}_{d}")
    if RAW["save"]:
        RAW["save"].mkdir(parents=True, exist_ok=True)
    targets = [Path(o).expanduser() / "news" / f"{t}_{d}.json" for o in (a.out or [sys_cache])]
    exists = [str(p) for p in targets if p.exists()]
    if exists:
        sys.exit(f"refusing to overwrite existing file(s): {exists}\n"
                 f"(the system writes this file on its first run of the day; collect before running the analysis)")
    historical = d < date.today()

    # The system's helpers run against a scratch copy of its cache, so nothing under ~/.tradingagents is
    # rewritten; the ETF holdings copy is refreshed each run so the lookup returns the list the analysis
    # will use. With the repo's .env kept out, SEC sees the system's generic User-Agent.
    work = Path(a.work).expanduser()
    if not (work / "sec_edgar").exists():
        if (sys_cache / "sec_edgar").exists():
            shutil.copytree(sys_cache / "sec_edgar", work / "sec_edgar")
        else:
            (work / "sec_edgar").mkdir(parents=True, exist_ok=True)
    shutil.rmtree(work / "etf", ignore_errors=True)
    if (sys_cache / "etf").exists():
        shutil.copytree(sys_cache / "etf", work / "etf")
    os.environ["TRADINGAGENTS_CACHE_DIR"] = str(work)
    os.environ["SEC_USER_AGENT"] = os.environ["SEC_EDGAR_USER_AGENT"] = ""
    if (REPO / "tradingagents").is_dir() and str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from tradingagents.agents.context import is_etf_instrument
    from tradingagents.dataflows.config import get_config
    from tradingagents.dataflows.event_calendar import _scan_8k_item_502
    from tradingagents.dataflows.news_cache import _fetch_48h_official_filings_and_releases
    from tradingagents.dataflows.news_coverage import _EVENT_TERMS
    from tradingagents.dataflows.vendors.etf import get_etf_holdings_with_source

    holdings_source = "--holdings"
    if a.holdings:
        holdings = [h.strip().upper() for h in a.holdings.split(",")]
    elif is_etf_instrument(t, get_config()):  # same check and same top-10 list the system's news builder uses
        rows, holdings_source, _ = get_etf_holdings_with_source(t, str(d))
        holdings = [h["ticker"].upper() for h in rows[:10] if h.get("ticker")]
        if not holdings:
            sys.exit(f"{t} is an ETF but no holdings were found: {holdings_source}")
        as_of = re.search(r"\d{4}-\d\d-\d\d", holdings_source)
        if as_of and (d - date.fromisoformat(as_of.group())).days > 7:
            print(f"warn: holdings file is {(d - date.fromisoformat(as_of.group())).days} days old: {holdings_source}",
                  file=sys.stderr)
    else:
        holdings = []
    for sym in [s for s in [t, *holdings] if s not in NAMES]:
        if name := yahoo_name(sym):
            NAMES[sym] = [name]
            print(f"note: {sym} headline name from Yahoo: {name!r}; add it to NAMES or pass --alias {sym}=Name "
                  f"if headlines call it something else", file=sys.stderr)
    missing = [s for s in [t, *holdings] if s not in NAMES]
    if missing:
        sys.exit(f"no headline names for {missing}; pass --alias SYM=Name")

    def sec(sym):
        if sym.endswith("=F"):
            return ""
        try:
            return _fetch_48h_official_filings_and_releases(sym, str(d))
        except Exception as exc:
            print(f"warn: SEC 8-K block {sym}: {exc}", file=sys.stderr)
            return ""

    g_lo, g_hi = d - timedelta(days=8), d + timedelta(days=2)
    stats = {}

    def entity_items(sym):
        q = " OR ".join(f'"{n}"' for n in NAMES[sym]) + ("" if sym in NAMES[sym] else f" OR {sym}")
        raw = merge(google(q, g_lo, g_hi, split=True), yahoo(sym))
        win = in_window(raw, d, historical)
        rel = [r for r in win if relevant(sym, r["title"])]
        stats[sym] = {"raw": len(raw), "window": len(win), "articles": len(rel)}
        return rel

    def drop_words(sym):
        return set(norm(" ".join(NAMES[sym] + [sym])).split())

    def macro_news(claimed):
        rows = merge(sum((google(q, g_lo, g_hi, split=False) for q in MACRO_QUERIES), []),
                     yahoo("^GSPC") + yahoo("^TNX"))
        rows = [r for r in in_window(rows, d, historical)
                if MACRO_TITLE.search(r["title"]) and norm(r["title"]) not in claimed]
        stats["macro"] = {"articles": len(rows)}
        try:
            fed = [{**f, "pub": "Federal Reserve Board"} for f in in_window(parse_rss(fetch(FED), "fed"), d, historical)
                   if "Monetary Policy" in f["cat"]]
        except Exception as exc:
            print(f"warn: Fed RSS: {exc}", file=sys.stderr)
            fed = []
        return stories(rows, set(), _EVENT_TERMS), fed

    def major_items(sym, days):
        """Event-term headlines naming sym in [D-days, D-7): each week, one short query per EVENT_QUERIES group."""
        names = "(" + " OR ".join(f'"{n}"' for n in NAMES[sym]) + ("" if sym in NAMES[sym] else f" OR {sym}") + ")"
        lo, hi, rows, capped, undated, sent = d - timedelta(days=days), d - timedelta(days=7), [], 0, 0, 0
        s = lo
        while s < hi:
            e = min(s + timedelta(days=7), hi)
            for g in EVENT_QUERIES:
                sent += 1
                got = google(f"{names} {g}", s - timedelta(days=1), e + timedelta(days=1), split=False)
                capped += len(got) >= 100
                # Google silently drops after:/before: on some queries; most results then fall outside the week
                undated += len(got) > 10 and len(in_range(got, s - timedelta(days=1), e + timedelta(days=1), d, False)) < len(got) / 2
                rows += got
            s = e
        rel = [r for r in in_range(merge(rows, []), lo, hi, d, historical)
               if relevant(sym, r["title"]) and _EVENT_TERMS.search(r["title"])]
        stats["major_60d"] = {"days": days, "articles": len(rel), "queries_capped_at_100": capped,
                              "queries_ignoring_dates": undated}
        if undated * 2 > sent:
            sys.exit(f"nothing written: {undated} of {sent} 60-day queries came back mostly outside their week "
                     f"(Google ignored the date limits); the 60-day scan would be a sample of recent news")
        if undated:
            print(f"warn: {undated} of {sent} 60-day queries came back mostly outside their week", file=sys.stderr)
        return rel

    if not holdings:  # stock layout
        rows = entity_items(t)
        st = stories(rows, drop_words(t), _EVENT_TERMS)
        days = int(get_config()["news_event_days"])
        major, filings_502 = [], []
        if t.endswith("=F"):
            stats["major_60d"] = {"days": days, "status": "not applicable for futures"}
        else:
            major = stories(major_items(t, days), drop_words(t), _EVENT_TERMS)
            try:  # the system's own 8-K Item 5.02 scan, as in its 60-day section
                filings_502 = sorted({e["date"] for e in _scan_8k_item_502(t, str(d))
                                      if str(d - timedelta(days=days)) <= e["date"] <= str(d)}, reverse=True)
            except Exception as exc:
                print(f"warn: SEC 8-K Item 5.02 {t}: {exc}", file=sys.stderr)
        macro_st, fed = macro_news({norm(r["title"]) for r in rows})
        secs = {t: sec(t)}
        benchmark = get_config()["benchmark_ticker"]
        anchors = get_price_anchors(t, benchmark, d, days)
        move_news = get_move_news(t, d, rows, anchors, _EVENT_TERMS, historical)
        filings = get_8k_filings(t, d, days)

        def render(k, tail=None, count=0):
            return render_stock(t, d, st, major, filings_502, macro_st, fed, secs, stats, k,
                                benchmark, anchors, move_news, filings, tail, count)

        for k in range(STOCK_STORIES, 0, -1):
            content = render(k, tail_stories(st, k))
            if len(content) <= MAX_CHARS:
                break
        tail = tail_stories(st, k)
        content = render(k, tail)
        for count in range(1, len(tail) + 1):
            candidate = render(k, tail, count)
            if len(candidate) > MAX_CHARS:
                break
            content = candidate
    else:
        per = {s: entity_items(s) for s in holdings}
        # an article belongs to the holding its headline names first
        pats = {s: alias_re(s, NAMES[s]) for s in holdings}
        claimed = set()
        for s in holdings:
            def first(r, s=s):
                pos = {h: m.start() for h, p in pats.items() if (m := p.search(r["title"]))}
                return min(pos, key=lambda h: (pos[h], holdings.index(h))) == s
            per[s] = [r for r in per[s] if first(r) and norm(r["title"]) not in claimed]
            claimed |= {norm(r["title"]) for r in per[s]}
            stats[s]["kept"] = len(per[s])
        etf_rows = [r for r in entity_items(t) if norm(r["title"]) not in claimed]
        claimed |= {norm(r["title"]) for r in etf_rows}
        macro_st, fed = macro_news(claimed)
        hold_st = {s: stories(per[s], drop_words(s), _EVENT_TERMS) for s in holdings}
        etf_st = stories(etf_rows, drop_words(t), _EVENT_TERMS)
        secs = {s: sec(s) for s in holdings}
        k = HOLDING_STORIES
        while True:
            content = render_etf(t, d, macro_st, fed, etf_st, hold_st, secs, k)
            if len(content) <= MAX_CHARS or k == 1:
                break
            k -= 1

    entry = {"ticker": t, "as_of_date": str(d), "cached_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
             "version": NEWS_CACHE_VERSION, "content": content}
    late_in_filings = validate(entry, d, bool(holdings))
    # the 60-day event scan has no floor: a quiet company can legitimately have few event headlines
    thin = {s: v["articles"] for s, v in stats.items() if s != "major_60d" and v["articles"] < MIN_ARTICLES}
    if thin and not historical:
        sys.exit(f"nothing written: fewer than {MIN_ARTICLES} relevant articles for {thin}; "
                 f"a source is probably failing (check the warnings above and raw/)")
    body = json.dumps(entry, ensure_ascii=False, indent=2)
    for p in targets:
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "x", encoding="utf-8") as fh:
            fh.write(body)
        print(f"wrote {p}")
    print(json.dumps({"chars": len(content), "network_fetches": NETWORK_FETCHES,
                      "historical": historical, "holdings": holdings,
                      "holdings_source": holdings_source if holdings else None, "per_entity": stats,
                      "dates_after_D_inside_8K_filings": sorted({str(x) for x in late_in_filings})}, indent=1))


if __name__ == "__main__":
    main()
