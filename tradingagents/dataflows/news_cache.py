"""Persistent disk caching for fetched news articles by (ticker, as_of_date).

Ensures repeated runs on the same date receive bit-identical news inputs.
Records provenance metadata (cache hit vs fresh fetch, and timestamp).
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timedelta
from pathlib import Path

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.files import replace_file

logger = logging.getLogger(__name__)

# Bump whenever the shape of the cached news payload changes (constituent coverage,
# mandatory 48-hour filing scan, section layout). An entry written by an older
# builder is a cache miss, otherwise a re-run would silently reuse stale inputs.
NEWS_CACHE_VERSION = 3

_48H_FILING_HEADER = (
    "#### 48-Hour SEC 8-K & Official Press Releases (mandatory official-filing scan, "
    "not vendor sampling)"
)


def price_facts(content: str) -> str:
    """Copy cached move summaries and filing facts, excluding move-day media articles."""
    lines = []
    for section in re.finditer(
        r"^## (Large price moves|SEC 8-K filings) \d+ days(?=\n|\Z).*?"
        r"(?=\n## |\nCoverage metrics|\Z)",
        content,
        re.MULTILINE | re.DOTALL,
    ):
        section_lines = section.group().rstrip("\n").split("\n")
        if section.group(1) == "Large price moves":
            preamble = True
            for line in section_lines:
                if line.startswith("### "):
                    preamble = False
                if preamble or line.startswith("### "):
                    lines.append(line)
        else:
            lines.extend(section_lines)
    return "\n".join(lines)


def _fetch_48h_official_filings_and_releases(sym: str, as_of_date: str, hours: int = 48) -> str:
    """Mandatory recent official filings for one constituent: Form 8-K list, any
    earnings press release (8-K Exhibit 99.1), and issuer-IR releases recorded in the
    official event calendar for the window before as_of.

    Returns an empty string when nothing was filed (the caller then omits the block).
    """
    from tradingagents.dataflows.event_calendar import _official_earnings_date, _recent_8k_items
    from tradingagents.dataflows.vendors.sec_filings import _ITEM_202

    window_days = max(1, hours // 24)
    rows = _recent_8k_items(sym, as_of_date, days=window_days)
    try:
        from tradingagents.dataflows.vendors import sec_edgar
        cik = int(sec_edgar.cik_for(sym) or 0)
    except Exception:
        cik = 0

    lines: list[str] = []
    if rows:
        lines.extend([
            f"- Window: {as_of_date} minus {hours}h; source: SEC EDGAR submissions (filings as filed, "
            f"publication date <= {as_of_date})",
            "| Filed | Form | Items | Filing index |",
            "|---|---|---|---|",
        ])
        for row in rows:
            accession = row.get("accessionNumber", "")
            lines.append(
                f"| {row.get('filingDate', '')} | {row.get('form', '')} | {row.get('items', '') or '—'} | "
                f"https://www.sec.gov/Archives/edgar/data/{cik}/"
                f"{accession.replace('-', '')}/{accession}-index.html |"
            )

    earnings_rows = [row for row in rows if _ITEM_202.search(row.get("items") or "")]
    if earnings_rows:
        try:
            from tradingagents.dataflows.vendors.sec_filings import get_latest_earnings_release
            release = get_latest_earnings_release(sym, as_of_date, max_chars=8_000)
            filed = earnings_rows[0].get("filingDate", "")
            if release and (not filed or f"Filed: {filed}" in release):
                body = release.split("\n\n", 1)[-1]
                lines.append("")
                lines.append(f"**Earnings press release (8-K Item 2.02, filed {filed}) — filed text excerpt:**")
                lines.append(body[:4_000] + ("…" if len(body) > 4_000 else ""))
        except Exception as exc:  # the filing list above is still authoritative
            logger.debug("Could not read 8-K Item 2.02 exhibit for %s: %s", sym, exc)

    # Issuer IR release on record: the SEC submissions index can lag a same-week release.
    try:
        official = _official_earnings_date(sym, as_of_date)
        if official and (official.get("is_released") or "已发布" in str(official.get("status"))):
            gap = (datetime.strptime(as_of_date, "%Y-%m-%d")
                   - datetime.strptime(official["date"], "%Y-%m-%d")).days
            if 0 <= gap <= window_days:
                from tradingagents.dataflows.event_calendar import _released_earnings_summary
                parsed = _released_earnings_summary(sym, as_of_date, official.get("date"))
                lines.append("")
                lines.append(
                    f"**Earnings press release (SEC 8-K Item 2.02, status: "
                    f"{official.get('status', 'released')}) — results parsed from the filing:**"
                )
                lines.append(parsed["summary"] if parsed else "未能解析（SEC 8-K 财务表格解析或校验失败）")
    except Exception:
        pass

    if not lines:
        return ""
    return _48H_FILING_HEADER + "\n" + "\n".join(lines)


def _news_cache_path(ticker: str, as_of_date: str) -> Path:
    cfg = get_config()
    try:
        cache_dir = Path(cfg.get("data_cache_dir") or (Path.home() / ".tradingagents" / "cache"))
        directory = cache_dir / "news"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{ticker.upper()}_{as_of_date}.json"
    except (PermissionError, OSError):
        directory = Path.cwd() / ".cache" / "news"
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{ticker.upper()}_{as_of_date}.json"


def get_or_cache_news(ticker: str, as_of_date: str, compare_tickers: list[str] | None = None) -> tuple[str, dict]:
    """Retrieve news for ticker (or compare_tickers union), loading from disk cache if present.

    Returns:
        tuple[str, dict]: (news_text, metadata_dict)
        metadata_dict contains 'source' ('cache' or 'live'), 'cached_at', 'is_cached'.
    """
    key = "COMPARE_" + "_".join(sorted(t.upper() for t in compare_tickers)) if compare_tickers else ticker
    path = _news_cache_path(key, as_of_date)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "content" in data and data.get("version") == NEWS_CACHE_VERSION:
                cached_at = data.get("cached_at", "unknown")
                logger.info("Loaded news cache for %s as of %s (cached at %s)", key, as_of_date, cached_at)
                meta = {
                    "source": "cache",
                    "cached_at": cached_at,
                    "is_cached": True,
                    "cache_file": str(path),
                }
                return data["content"], meta
        except Exception as exc:
            logger.warning("Failed to read news cache for %s (%s): %s", key, as_of_date, exc)

    # Cache miss or unreadable -> fetch live
    from tradingagents.agents.tools import get_news
    end_date = as_of_date
    start_date = (datetime.strptime(end_date, "%Y-%m-%d") - timedelta(days=7)).strftime("%Y-%m-%d")

    cfg = get_config()
    from tradingagents.agents.context import is_etf_instrument

    if compare_tickers:
        # Compare Mode: Union of top 10 holdings across all compare tickers + global news
        from tradingagents.agents.tools import get_global_news
        from tradingagents.dataflows.vendors.etf import get_etf_holdings
        try:
            global_news = get_global_news.func(end_date, look_back_days=7, limit=10)
        except Exception:
            global_news = "Global macro news unavailable."

        union_holdings = []
        for tkr in compare_tickers:
            try:
                h_list = get_etf_holdings(tkr, as_of_date)
                for h in h_list[:10]:
                    s = h.get("ticker", "").upper()
                    if s and s not in union_holdings:
                        union_holdings.append(s)
            except Exception:
                pass
        if not union_holdings:
            union_holdings = ["NVDA", "AAPL", "MSFT", "AMZN", "META", "AVGO", "GOOGL", "GOOG", "TSLA", "COST"]

        union_holdings_news = []
        for sym in union_holdings:
            sec_48h = _fetch_48h_official_filings_and_releases(sym, as_of_date)
            try:
                t_news = get_news.func(sym, start_date, end_date)
            except Exception:
                t_news = ""
            news_items = []
            if sec_48h:
                news_items.append(sec_48h)
            if t_news and "No news found" not in t_news:
                news_items.append(f"#### Media & Vendor News Coverage:\n{t_news}")
            if news_items:
                union_holdings_news.append(f"### Major Events for {sym} (Top Constituent):\n" + "\n\n".join(news_items))

        etf_news_blocks = []
        for tkr in compare_tickers:
            try:
                e_news = get_news.func(tkr, start_date, end_date)
                if e_news and "No news found" not in e_news:
                    etf_news_blocks.append(f"### {tkr} ETF Market News:\n{e_news}")
            except Exception:
                pass

        news_parts = [
            f"# Macro & Market News (as of {end_date}):\n{global_news}",
            "# Compared Target ETFs News:\n" + ("\n\n".join(etf_news_blocks) if etf_news_blocks else "No target ETF specific news."),
            f"# Union of Top 10 Holdings Major Events ({', '.join(union_holdings)}):\n" + ("\n\n".join(union_holdings_news) if union_holdings_news else "No specific constituent news."),
        ]
        news_text = "\n\n".join(news_parts)
    elif is_etf_instrument(ticker, cfg):
        # ETF Mode: Macro & market news + Top 10 holdings' major events + mandatory 48h 8-K / releases
        from tradingagents.agents.tools import get_global_news
        from tradingagents.dataflows.vendors.etf import get_etf_holdings
        try:
            global_news = get_global_news.func(end_date, look_back_days=7, limit=10)
        except Exception:
            global_news = "Global macro news unavailable."

        try:
            top_holdings = [h["ticker"] for h in get_etf_holdings(ticker, as_of_date)[:10] if h.get("ticker")]
        except Exception:
            top_holdings = ["NVDA", "AAPL", "MSFT", "AMZN", "META", "AVGO", "GOOGL", "GOOG", "TSLA", "COST"]

        top_holdings_news = []
        for sym in top_holdings:
            sec_48h = _fetch_48h_official_filings_and_releases(sym, as_of_date)
            try:
                t_news = get_news.func(sym, start_date, end_date)
            except Exception:
                t_news = ""
            news_items = []
            if sec_48h:
                news_items.append(sec_48h)
            if t_news and "No news found" not in t_news:
                news_items.append(f"#### Media & Vendor News Coverage:\n{t_news}")
            if news_items:
                top_holdings_news.append(f"### Major Events for {sym} (Top Constituent):\n" + "\n\n".join(news_items))

        etf_ticker_news = get_news.func(ticker, start_date, end_date)
        news_parts = [
            f"# Macro & Market News (as of {end_date}):\n{global_news}",
            f"# {ticker} ETF Market News:\n{etf_ticker_news}",
            "# Top 10 Holdings Major Events & 48h Filings:\n" + ("\n\n".join(top_holdings_news) if top_holdings_news else "No specific constituent news."),
        ]
        news_text = "\n\n".join(news_parts)
    else:
        news_text = get_news.func(ticker, start_date, end_date)
        if cfg.get("news_coverage_enabled", True):
            from tradingagents.dataflows.news_coverage import get_news_coverage
            coverage = get_news_coverage(ticker, end_date)
            if coverage:
                news_text += "\n\n" + coverage

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = {
        "ticker": key.upper(),
        "as_of_date": as_of_date,
        "cached_at": now_str,
        "version": NEWS_CACHE_VERSION,
        "content": news_text,
    }

    try:
        content_str = json.dumps(entry, ensure_ascii=False, indent=2)
        replace_file(path, lambda tmp: Path(tmp).write_text(content_str, encoding="utf-8"))
        logger.info("Saved news cache for %s as of %s at %s", ticker, as_of_date, now_str)
    except Exception as exc:
        logger.warning("Could not persist news cache for %s: %s", ticker, exc)

    meta = {
        "source": "live",
        "cached_at": now_str,
        "is_cached": False,
        "cache_file": str(path),
    }
    return news_text, meta
