"""Dated news coverage across a company and related entities."""
from __future__ import annotations

import ipaddress
import json
import logging
import re
import socket
from datetime import datetime, timedelta
from urllib.parse import urlsplit

import requests
import yfinance as yf

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.date_window import is_historical, to_utc
from tradingagents.dataflows.peer_entities import PEER_TICKERS, peers_for
from tradingagents.dataflows.vendors.yahoo.common import yf_retry
from tradingagents.dataflows.vendors.yahoo.news import _extract_article_data

logger = logging.getLogger(__name__)

_EVENT_TERMS = re.compile(
    r"financ|loan|guarantee|acqui|merger|contract|partner|guidance|export|regulat|"
    r"breakthrough|launch|customer|supply|funding|ceo|executive|management", re.I)


def _fetch_articles(entity: str, start_date: str, as_of_date: str) -> tuple[list[dict], list[str]]:
    cfg = get_config()
    rows, notes = [], []
    vendors = (cfg.get("tool_vendors", {}).get("get_news") or
               cfg.get("data_vendors", {}).get("news_data", "yfinance")).split(",")
    for vendor in vendors:
        vendor = vendor.strip()
        try:
            if vendor in {"yfinance", "default"}:
                found = yf_retry(lambda: yf.Search(entity, news_count=cfg.get("news_scan_limit", 50)))
                for article in getattr(found, "news", None) or []:
                    row = _extract_article_data(article)
                    row["relevance"] = 1.0 if entity.upper() in (article.get("relatedTickers") or []) else 0.5
                    rows.append(row)
            elif vendor == "alpha_vantage":
                if entity in {"CXMT", "Samsung Electronics", "SK hynix"}:
                    continue
                from tradingagents.dataflows.vendors.alpha_vantage.common import (
                    _make_api_request,
                    format_datetime_for_api,
                )
                raw = _make_api_request("NEWS_SENTIMENT", {
                    "tickers": PEER_TICKERS.get(entity, entity), "time_from": format_datetime_for_api(start_date),
                    "time_to": format_datetime_for_api(as_of_date, end_of_day=True),
                    "limit": str(cfg.get("news_scan_limit", 50)), "sort": "RELEVANCE",
                })
                data = json.loads(raw) if isinstance(raw, str) else raw
                for article in (data or {}).get("feed", []):
                    try:
                        published = datetime.strptime(article["time_published"], "%Y%m%dT%H%M%S")
                    except (ValueError, KeyError):
                        continue
                    row = {"title": article.get("title", ""), "summary": article.get("summary", ""),
                           "link": article.get("url", ""), "publisher": article.get("source", "Unknown"),
                           "pub_date": published, "relevance": 1.0}
                    rows.append(row)
        except Exception as exc:
            notes.append(f"{entity}/{vendor}: unavailable ({type(exc).__name__})")
    return rows, notes


def _body(url: str, max_chars: int) -> str:
    """Fetch public article pages only; never follow unvalidated redirects."""
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        return ""
    try:
        addresses = socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM)
        if not addresses or any(not ipaddress.ip_address(x[4][0]).is_global for x in addresses):
            return ""
        with requests.get(url, timeout=10, stream=True, allow_redirects=False,
                          headers={"User-Agent": "TradingAgents news reader"}) as response:
            response.raise_for_status()
            if response.status_code != 200 or "html" not in response.headers.get("Content-Type", ""):
                return ""
            content = bytearray()
            for chunk in response.iter_content(16384):
                content.extend(chunk)
                if len(content) > 1_000_000:
                    return ""
        from tradingagents.dataflows.vendors.sec_filings import _bounded_text, _to_blocks
        return _bounded_text(_to_blocks(content.decode("utf-8", errors="replace")), max_chars)
    except (requests.RequestException, OSError, ValueError):
        return ""


def get_news_coverage(ticker: str, as_of_date: str, related_entities: list[str] | None = None) -> str:
    cfg = get_config()
    if not cfg.get("news_coverage_enabled", True):
        return "Expanded news coverage disabled."
    cutoff = datetime.strptime(as_of_date, "%Y-%m-%d")
    recent_days = int(cfg.get("news_recent_days", 7))
    event_days = int(cfg.get("news_event_days", 60))
    start = cutoff - timedelta(days=event_days)
    configured = peers_for(ticker, cfg)
    entities = list(dict.fromkeys([ticker, *(related_entities or configured)]))[:7]
    rows, notes, seen = [], [], set()
    for entity in entities:
        articles, failures = _fetch_articles(entity, start.date().isoformat(), as_of_date)
        notes.extend(failures)
        for row in articles:
            published = row.get("pub_date")
            if published is None or not (to_utc(start) <= to_utc(published) < to_utc(cutoff + timedelta(days=1))):
                continue
            key = row.get("link") or row.get("title")
            if not key or key in seen:
                continue
            seen.add(key)
            rows.append({**row, "entity": entity})
    recent_start = to_utc(cutoff - timedelta(days=recent_days))
    recent = [r for r in rows if to_utc(r["pub_date"]) >= recent_start]
    major = [r for r in rows if _EVENT_TERMS.search(r["title"] + " " + r["summary"])]

    # Inject SEC 8-K Item 5.02 (Executive & Management Changes, e.g. CEO changes)
    from tradingagents.dataflows.event_calendar import _scan_8k_item_502
    for entity in entities:
        gov_events = _scan_8k_item_502(entity, as_of_date)
        for ev in gov_events:
            ev_date_str = ev.get("date", as_of_date)
            try:
                ev_dt = datetime.strptime(ev_date_str, "%Y-%m-%d")
            except Exception:
                ev_dt = cutoff
            if to_utc(start) <= to_utc(ev_dt) < to_utc(cutoff + timedelta(days=1)):
                major.append({
                    "pub_date": ev_dt,
                    "publisher": "SEC EDGAR Form 8-K Item 5.02",
                    "title": f"{ev_date_str} 高管变动：{ev.get('description', '')}",
                    "summary": f"SEC Form 8-K Item 5.02 官方高管变动备案：{ev.get('description', '')}，生效日期 {ev_date_str}。",
                    "link": ev.get("source", "https://www.sec.gov/edgar"),
                    "entity": entity,
                    "relevance": 999,  # High priority to ensure selection in top limit
                })
    limit = int(cfg.get("news_enriched_article_limit", 8))
    max_chars = int(cfg.get("news_body_max_chars", 4000))
    lines = [f"# News coverage as of {as_of_date}", f"Entities: {', '.join(entities)}",
             "Coverage is a sample, not proof of absence. Dates refer to source publication timestamps.",
             "Historical runs use source summaries; current webpages may contain later revisions."]
    enriched = {}
    body_attempts = body_success = 0
    headline_only = summaries = 0
    for label, items in ((f"Recent {recent_days} days", recent), (f"Major-event scan {event_days} days", major)):
        lines.append(f"\n## {label}")
        selected = sorted(items, key=lambda r: (
            len(_EVENT_TERMS.findall(r["title"] + " " + r["summary"])) if "Major-event" in label else 0,
            r.get("relevance", 0), to_utc(r["pub_date"])), reverse=True)[:limit]
        for row in selected:
            key = row.get("link") or row["title"]
            if key not in enriched:
                text = row["summary"][:max_chars]
                mode = "source summary" if text else "headline only / 仅标题"
                if not text and not is_historical(as_of_date) and cfg.get("news_fetch_body", True):
                    body_attempts += 1
                    text = _body(row.get("link", ""), max_chars)
                    body_success += bool(text)
                    mode = "current webpage text; publication version unverified" if text else mode
                headline_only += not bool(text)
                summaries += mode == "source summary"
                enriched[key] = (text, mode)
            text, mode = enriched[key]
            scope = "company-related (source-tagged; classify relevance)" if row["entity"] == ticker else "related entity / sector"
            lines.append(f"- {row['pub_date'].date()} | {row['publisher']} | {scope} | {row['title']}\n"
                         f"  Source: {row.get('link', '')}\n  Content: {mode}\n  {text}")
        if not selected:
            lines.append("No dated articles retrieved in this window; coverage unavailable or incomplete.")
    success_rate = body_success / body_attempts if body_attempts else 0
    logger.info("News coverage %s as_of=%s selected=%d full_text_attempts=%d full_text_success=%d "
                "full_text_success_rate=%.1f%% summary_count=%d headline_only_count=%d",
                ticker, as_of_date, len(enriched), body_attempts, body_success,
                100 * success_rate, summaries, headline_only)
    from pathlib import Path

    from tradingagents.dataflows.files import locked
    try:
        metrics_path = Path(cfg["data_cache_dir"]) / "news_coverage_metrics.jsonl"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with locked(metrics_path), metrics_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ticker": ticker, "as_of_date": as_of_date,
                "selected": len(enriched), "full_text_attempts": body_attempts,
                "full_text_success": body_success, "full_text_success_rate": success_rate,
                "summary_count": summaries, "headline_only_count": headline_only}) + "\n")
    except (OSError, PermissionError) as exc:
        logger.debug("Could not record news coverage metrics: %s", exc)
    lines.append(f"Coverage metrics: full_text_success={body_success}/{body_attempts} "
                 f"({success_rate:.1%}); summaries={summaries}; headline_only={headline_only}.")
    lines.extend(notes)
    from tradingagents.dataflows.vendors.sec_filings import get_recent_current_reports

    primary = get_recent_current_reports(ticker, as_of_date, event_days)
    if primary:
        lines[:0] = ["## Recent SEC Form 8-K primary-source text (Item 8.01)", primary, ""]
    return "\n".join(lines)[:int(cfg.get("news_context_max_chars", 40_000))]
