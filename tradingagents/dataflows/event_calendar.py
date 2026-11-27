"""Calendar events known by a run date, with source/vintage provenance."""
from __future__ import annotations

import calendar
import json
import logging
import re
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from io import BytesIO
from pathlib import Path

import requests
import yfinance as yf
from pypdf.errors import PdfReadError

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.date_window import get_current_date, is_historical
from tradingagents.dataflows.files import replace_file
from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.dataflows.vendors.yahoo.common import yf_retry

logger = logging.getLogger(__name__)

_SOURCES = {
    "FOMC": "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm",
    "OMB": "https://www.whitehouse.gov/omb/information-resources/guidance/us-principal-federal-economic-indicators/",
}

_OVERRIDE_REQUIRED = ("ticker", "date", "timing", "source_url", "verified_on")
_OVERRIDE_TIMINGS = {"BMO", "AMC", "unknown"}


def _third_friday(year: int, month: int) -> date:
    d = date(year, month, 1)
    friday_offset = (4 - d.weekday()) % 7
    return date(year, month, 1 + friday_offset + 14)


def _index_rebalance_events(ticker: str, as_of_date: str, horizon_end_date: str) -> list[dict]:
    """Nasdaq-100 and major index reconstitution and quarterly rebalance dates."""
    events = []
    as_of_dt = date.fromisoformat(as_of_date)
    end_dt = date.fromisoformat(horizon_end_date)
    years = [as_of_dt.year, as_of_dt.year + 1] if as_of_dt.month >= 9 else [as_of_dt.year]
    for y in years:
        for m in [3, 6, 9, 12]:
            tf = _third_friday(y, m)
            if as_of_dt < tf <= end_dt:
                tkr_u = ticker.upper()
                is_qqq = "QQQ" in tkr_u
                if is_qqq:
                    if m == 12:
                        label = "NASDAQ-100 年度成分股调整与季度再平衡"
                        desc = "Nasdaq-100 Annual Reconstitution & Quarterly Rebalance (生效日: 12月第3个周五收盘后)"
                    else:
                        label = "NASDAQ-100 季度指数再平衡"
                        desc = f"Nasdaq-100 Quarterly Rebalance ({m}月第3个周五收盘后生效)"
                else:
                    if m == 12:
                        label = f"{tkr_u} / S&P 500 季度指数再平衡与成分股调整"
                        desc = f"S&P 500 Quarterly Rebalance & Share Adjustment ({m}月第3个周五收盘后生效)"
                    else:
                        label = f"{tkr_u} / S&P 500 季度指数再平衡"
                        desc = f"S&P 500 Quarterly Rebalance ({m}月第3个周五收盘后生效)"
                events.append({
                    "date": tf.isoformat(),
                    "type": "INDEX_REBALANCE",
                    "ticker": tkr_u,
                    "status": "confirmed (指数规则生效日)",
                    "published_at": as_of_date,
                    "source": f"{label} ({desc})",
                })

    return events


def _fomc_events(document: str) -> list[dict]:
    events = []
    sections = re.split(r"(\d{4}) FOMC Meetings", document)
    months = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
    for i in range(1, len(sections) - 1, 2):
        year, section = int(sections[i]), sections[i + 1]
        pairs = re.findall(
            r'fomc-meeting__month[^>]*>\s*<strong>(.*?)</strong>.*?'
            r'fomc-meeting__date[^>]*>(.*?)</div>', section, re.S)
        for month, days in pairs:
            name = re.sub("<[^>]+>", "", month).strip().split("/")[-1].lower()
            numbers = re.findall(r"\d+", re.sub("<[^>]+>", "", days))
            if name not in months or not numbers:
                continue
            try:
                stamp = date(year, months[name], int(numbers[-1])).isoformat()
            except ValueError:
                continue
            events.append({"date": stamp, "type": "FOMC", "status": "confirmed",
                           "source": _SOURCES["FOMC"]})
    return events


def _bls_events(ics_document: str) -> list[dict]:
    """Parse BLS ics calendar entries."""
    events = []
    for block in ics_document.split("BEGIN:VEVENT"):
        if "END:VEVENT" not in block:
            continue
        m_date = re.search(r"DTSTART(?:;VALUE=DATE)?:(\d{4})(\d{2})(\d{2})", block)
        m_sum = re.search(r"SUMMARY:(.*?)(?:\r?\n|$)", block)
        if m_date:
            stamp = f"{m_date.group(1)}-{m_date.group(2)}-{m_date.group(3)}"
            ev_type = "CPI" if "Consumer Price Index" in (m_sum.group(1) if m_sum else "") else "EMPLOYMENT"
            events.append({"date": stamp, "type": ev_type, "status": "confirmed", "source": "BLS"})
    return events


def _schedule_publication_date(document: str) -> str | None:
    """Use the official page's own update date, never a guessed publication date."""
    match = re.search(r'(?:Last Update|Last Modified Date):\s*(?:<[^>]+>\s*)*([A-Za-z]+\s+\d{1,2},\s+\d{4})', document)
    if match:
        try:
            return datetime.strptime(match[1], "%B %d, %Y").date().isoformat()
        except ValueError:
            pass
    return None


def _omb_year_events(text: str, year: int, source: str, vintage: str) -> list[dict]:
    labels = {
        "Consumer Price Index": "CPI",
        "The Employment Situation": "EMPLOYMENT",
        "Personal Income and Outlays": "PCE",
    }
    rows = []
    for label, event_type in labels.items():
        match = re.search(rf"^\s*{label}[ \t]+([\d \t]+)$", text, re.M)
        days = [int(value) for value in match[1].split()] if match else []
        if len(days) != 12:
            continue
        try:
            stamps = [date(year, month, day).isoformat() for month, day in enumerate(days, 1)]
        except ValueError:
            continue
        rows.extend({"date": stamp, "type": event_type, "status": "confirmed",
                     "published_at": vintage, "source": source} for stamp in stamps)
    return rows


def _fill_official_macro_schedule(rows: list[dict], as_of_date: str, horizon_end_date: str) -> None:
    start = date.fromisoformat(as_of_date)
    end = date.fromisoformat(horizon_end_date)
    event_types = {"CPI", "EMPLOYMENT", "PCE"}
    covered_months = {(r["date"][:7], r["type"]) for r in rows}
    cache = Path(get_config().get("data_cache_dir") or ".cache") / "event_calendar"
    for year in range(start.year, end.year + 1):
        first_month = start.month if start.year == year else 1
        last_month = end.month if end.year == year else 12
        if all((f"{year}-{month:02d}", event_type) in covered_months
               for month in range(first_month, last_month + 1) for event_type in event_types):
            continue
        saved = cache / f"OMB_{year}.json"
        supplemental = []
        try:
            if saved.is_file():
                supplemental = json.loads(saved.read_text(encoding="utf-8"))
            else:
                from pypdf import PdfReader

                index = requests.get(_SOURCES["OMB"], timeout=8)
                index.raise_for_status()
                link = re.search(
                    rf'href="(https://www\.whitehouse\.gov/[^"]+\.pdf)">[^<]+ for {year}</a>',
                    index.text, re.I,
                )
                if link:
                    pdf = requests.get(link[1], timeout=10)
                    pdf.raise_for_status()
                    modified = pdf.headers.get("Last-Modified")
                    if modified and len(pdf.content) <= 2_000_000:
                        vintage = parsedate_to_datetime(modified).date().isoformat()
                        pages = PdfReader(BytesIO(pdf.content)).pages
                        source_text = "\n".join(page.extract_text(extraction_mode="layout") for page in pages)
                        supplemental = _omb_year_events(source_text, year, link[1], vintage)
                        if supplemental:
                            cache.mkdir(parents=True, exist_ok=True)
                            replace_file(saved, lambda temp, data=supplemental: Path(temp).write_text(json.dumps(data), encoding="utf-8"))
        except (requests.RequestException, OSError, ValueError, PdfReadError) as exc:
            logger.debug("Official OMB calendar unavailable for %s: %s", year, type(exc).__name__)
        for event in supplemental:
            if event["published_at"] <= as_of_date and (event["date"][:7], event["type"]) not in covered_months:
                rows.append(event)


def _official_events(as_of_date: str) -> tuple[list[dict], list[str]]:
    cfg = get_config()
    try:
        folder = Path(cfg["data_cache_dir"]) / "event_calendar"
        folder.mkdir(parents=True, exist_ok=True)
        test_file = folder / ".perm_check"
        test_file.write_text("ok")
        test_file.unlink(missing_ok=True)
    except (PermissionError, OSError):
        folder = Path.cwd() / ".cache" / "event_calendar"
        folder.mkdir(parents=True, exist_ok=True)

    notes, events = [], []

    # 1. FOMC Calendar
    candidates = sorted(folder.glob("FOMC_*.json")) if folder.exists() else []
    candidates = [p for p in candidates if p.stem[len("FOMC") + 1:] <= as_of_date]
    fomc_loaded = False
    if candidates:
        try:
            events.extend(json.loads(candidates[-1].read_text(encoding="utf-8")))
            fomc_loaded = True
        except (ValueError, OSError):
            pass
    if not fomc_loaded:
        try:
            url = _SOURCES["FOMC"]
            response = requests.get(url, timeout=15, headers={"User-Agent": "TradingAgents calendar reader"})
            response.raise_for_status()
            rows = _fomc_events(response.text)
            published_at = _schedule_publication_date(response.text)
            if is_historical(as_of_date) and not published_at:
                notes.append(f"FOMC: no dated/confirmed schedule available as of {as_of_date}.")
                notes.append(f"BLS: no dated/confirmed schedule available as of {as_of_date}.")
            elif rows:
                pub_date = published_at or as_of_date
                if not is_historical(as_of_date) or pub_date <= as_of_date:
                    rows = [dict(row, published_at=pub_date) for row in rows]
                    path = folder / f"FOMC_{pub_date}.json"
                    replace_file(path, lambda temp: Path(temp).write_text(json.dumps(rows), encoding="utf-8"))
                    events.extend(rows)
        except Exception as exc:
            notes.append(f"FOMC: unavailable ({type(exc).__name__})")

    # 2. FRED Macro Economic Events: CPI, EMPLOYMENT (NFP), PCE (Fixes BLS 403 failure)
    try:
        from tradingagents.dataflows.vendors.fred import _request
        for rel_id, label, desc in [
            (10, "CPI", "FRED Release 10 (Consumer Price Index)"),
            (50, "EMPLOYMENT", "FRED Release 50 (Employment Situation)"),
            (54, "PCE", "FRED Release 54 (Personal Income and Outlays)"),
        ]:
            cache_file = folder / f"FRED_{label}_{as_of_date}.json"
            if cache_file.is_file():
                try:
                    events.extend(json.loads(cache_file.read_text(encoding="utf-8")))
                    continue
                except Exception:
                    pass
            obs = _request("release/dates", {
                "release_id": rel_id,
                "include_release_dates_with_no_data": "true",
                "limit": 40,
                "sort_order": "desc",
            })
            rel_rows = []
            for r in obs.get("release_dates", []):
                stamp = r.get("date")
                if stamp:
                    rel_rows.append({
                        "date": stamp,
                        "type": label,
                        "status": "confirmed",
                        "published_at": as_of_date,
                        "source": desc,
                    })
            if rel_rows:
                replace_file(cache_file, lambda temp, data=rel_rows: Path(temp).write_text(json.dumps(data), encoding="utf-8"))
                events.extend(rel_rows)
    except Exception as exc:
        if not any("BLS" in n for n in notes):
            notes.append(f"Macro events (FRED): unavailable ({type(exc).__name__})")

    return events, notes


def _load_earnings_overrides() -> list:
    cfg = get_config()
    path = cfg.get("earnings_overrides_path")
    if not path:
        return []
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        logger.warning("Earnings overrides unavailable at %s: %s", path, exc)
        return []
    try:
        data = json.loads(raw)
    except ValueError as exc:
        logger.warning("Earnings overrides file %s is not valid JSON: %s", path, exc)
        return []
    if not isinstance(data, list):
        logger.warning("Earnings overrides file %s must contain a JSON list", path)
        return []
    return data


def _official_earnings_date(ticker: str, as_of_date: str) -> dict | None:
    """Return a user-verified earnings date from the configured overrides file.

    There is no built-in table of issuer dates: an entry only exists because the
    user recorded it with a source URL and the date they verified it.
    """
    ticker_u = ticker.upper()
    try:
        as_of = date.fromisoformat(as_of_date)
    except ValueError:
        return None
    as_of_str = as_of.isoformat()
    candidates = []
    for entry in _load_earnings_overrides():
        if not isinstance(entry, dict):
            logger.warning("Earnings override ignored (not an object): %r", entry)
            continue
        entry_ticker = entry.get("ticker")
        if not isinstance(entry_ticker, str) or not entry_ticker.strip():
            logger.warning("Earnings override ignored (missing ticker): %r", entry)
            continue
        if entry_ticker.strip().upper() != ticker_u:
            continue
        missing = [key for key in _OVERRIDE_REQUIRED
                   if not isinstance(entry.get(key), str) or not entry[key].strip()]
        if missing:
            logger.warning("Earnings override for %s ignored (missing %s): %r",
                           ticker_u, ", ".join(missing), entry)
            continue
        timing = entry["timing"].strip()
        if timing not in _OVERRIDE_TIMINGS:
            logger.warning("Earnings override for %s ignored (invalid timing %r)",
                           ticker_u, entry["timing"])
            continue
        try:
            event_date = date.fromisoformat(entry["date"].strip())
            verified_on = date.fromisoformat(entry["verified_on"].strip())
        except ValueError:
            logger.warning("Earnings override for %s ignored (invalid date): %r",
                           ticker_u, entry)
            continue
        if verified_on > as_of:
            logger.warning("Earnings override for %s ignored (verified %s after as_of %s)",
                           ticker_u, verified_on.isoformat(), as_of_date)
            continue
        event = {
            "date": event_date.isoformat(),
            "type": "EARNINGS",
            "ticker": ticker_u,
            "raw_ticker": ticker_u,
            "status": "user-verified",
            "published_at": verified_on.isoformat(),
            "source": (f"User-verified override: {entry['source_url'].strip()} "
                       f"(verified {verified_on.isoformat()})"),
            "timing": timing,
        }
        if isinstance(entry.get("is_released"), bool):
            event["is_released"] = entry["is_released"]
        candidates.append(event)

    # The file accumulates one entry per quarter, so a plain first-match would
    # keep returning the oldest date. Prefer the next upcoming record; otherwise
    # fall back to the most recent record known to have been released.
    upcoming = [candidate for candidate in candidates if candidate["date"] >= as_of_str]
    if upcoming:
        return min(upcoming, key=lambda candidate: candidate["date"])
    released = [candidate for candidate in candidates if candidate.get("is_released") is True]
    if released:
        return max(released, key=lambda candidate: candidate["date"])
    return None


def _recent_8k_items(ticker: str, as_of_date: str, days: int = 7) -> list[dict]:
    """All Form 8-K filings on or before as_of_date within the last ``days`` days."""
    from tradingagents.dataflows.vendors import sec_edgar
    from tradingagents.dataflows.vendors.sec_filings import _filing_rows
    try:
        cik = sec_edgar.cik_for(ticker)
        if not cik:
            return []
        # A live run must see a filing posted after the last snapshot; historical
        # runs keep the normal cache so the point-in-time window is preserved.
        live = as_of_date >= date.today().isoformat()
        data = sec_edgar._cached_json(
            f"https://data.sec.gov/submissions/CIK{cik}.json",
            f"submissions_{cik}.json",
            max_age_seconds=3600 if live else None,
        )
        rows = _filing_rows(data)
        cutoff_dt = datetime.strptime(as_of_date, "%Y-%m-%d") - timedelta(days=days)
        start_str = cutoff_dt.strftime("%Y-%m-%d")
        found = [
            row for row in rows
            if row.get("form") == "8-K" and start_str <= row.get("filingDate", "") <= as_of_date
        ]
        found.sort(key=lambda row: (row.get("filingDate", ""), row.get("accessionNumber", "")), reverse=True)
        return found
    except Exception:
        return []


def _scan_recent_8k_item_202(ticker: str, as_of_date: str) -> dict | None:
    """Scan SEC EDGAR Form 8-K Item 2.02 (Results of Operations and Financial Condition) filed recently."""
    from tradingagents.dataflows.vendors.sec_filings import _ITEM_202
    for row in _recent_8k_items(ticker, as_of_date):
        if _ITEM_202.search(row.get("items") or ""):
            filed = row.get("filingDate", "")
            return {
                "date": filed,
                "type": "EARNINGS",
                "ticker": ticker.upper(),
                "raw_ticker": ticker.upper(),
                "status": f"{filed} 已发布",
                "is_released": True,
                "published_at": filed,
                "source": f"SEC Form 8-K Item 2.02 ({filed})",
            }
    return None


def _released_earnings_summary(ticker: str, as_of_date: str, filing_date: str | None = None) -> dict | None:
    """Parse the filed 8-K income statement into a code-generated results summary.

    The numbers come only from the filing's own table, selected by its header period.
    On any parse or cross-check failure this returns ``None``; callers then say
    "未能解析" and must not present a summary or call one official.
    """
    try:
        from datetime import date as _date, timedelta as _timedelta

        from tradingagents.dataflows.earnings_tables import summarize_release
        from tradingagents.dataflows.vendors.sec_filings import get_earnings_release_document

        document = get_earnings_release_document(ticker, as_of_date)
        if filing_date and document["filing_date"] != filing_date:
            return None
        # Same quarter a year earlier: probe just after that release would have filed.
        probe = (
            _date.fromisoformat(as_of_date) - _timedelta(days=365) + _timedelta(days=40)
        ).isoformat()
        prior_document = None
        try:
            prior_document = get_earnings_release_document(ticker, probe)
        except Exception:
            prior_document = None
        result = summarize_release(
            ticker,
            as_of_date,
            html=document["html"],
            filing_date=document["filing_date"],
            source_url=document["url"],
            prior_html=(prior_document or {}).get("html"),
            prior_as_of=probe,
        )
        return result if result.get("parsed") else None
    except Exception:
        return None


def _constituent_earnings_event(sym: str, as_of_date: str) -> dict | None:
    """Resolve one ETF constituent's earnings event exactly like single-stock mode.

    Order: issuer IR / official announcement -> filed 8-K Item 2.02 (already released)
    -> vendor calendar -> historical same-quarter estimate. A release whose filing date
    is earlier than as_of is marked as released and gets a results summary.
    """
    def _attach_summary(event: dict) -> dict:
        """Only a code-parsed 8-K table may fill the summary; otherwise say so."""
        parsed = _released_earnings_summary(sym, as_of_date, event.get("date"))
        if parsed:
            event["summary"] = parsed["summary"]
            event["summary_status"] = "parsed"
            event["summary_source"] = parsed["source"]
            event["summary_period_end"] = parsed["period_end"]
        else:
            event["summary"] = "未能解析（SEC 8-K 财务表格解析或校验失败）"
            event["summary_status"] = "unparsed"
            event["source"] = f"{event.get('source', '')} [摘要未能解析]"
        return event

    official = _official_earnings_date(sym, as_of_date)
    if official:
        event = dict(official)
        if event.get("is_released") or "已发布" in str(event.get("status")):
            event = _attach_summary(event)
        return event

    recent_8k = _scan_recent_8k_item_202(sym, as_of_date)
    if recent_8k:
        return _attach_summary(dict(recent_8k))

    try:
        res = yf_retry(lambda: yf.Ticker(normalize_symbol(sym)).calendar)
        dates = res.get("Earnings Date", []) if isinstance(res, dict) else []
        if not isinstance(dates, (list, tuple)):
            dates = [dates]
        for val in dates:
            stamp = str(val)[:10]
            if stamp > as_of_date:
                # Same plausibility correction as single-stock mode: a vendor date on
                # a market holiday (e.g. MU on Christmas Eve) is a bad estimate, and
                # the historical same-quarter pattern is the better answer.
                try:
                    from tradingagents.dataflows.earnings_dates import check_earnings_date
                    history = _same_quarter_history(sym, stamp, as_of_date)
                    checked = check_earnings_date(
                        stamp, history, get_config().get("exchange_holidays")
                    )
                    if checked.get("status") == "suspicious":
                        estimate = _estimate_earnings_from_history(sym, as_of_date)
                        if estimate:
                            return estimate
                except Exception:
                    pass
                return {
                    "date": stamp,
                    "type": "EARNINGS",
                    "ticker": sym,
                    "raw_ticker": sym,
                    "status": "estimated (vendor calendar, 未经公司官方确认)",
                    "published_at": as_of_date,
                    "source": f"Yahoo Finance calendar for {sym} (vendor snapshot as of {as_of_date})",
                }
    except Exception:
        pass
    return _estimate_earnings_from_history(sym, as_of_date)


def _scan_8k_item_502(ticker: str, as_of_date: str) -> list[dict]:
    """Scan SEC EDGAR Form 8-K Item 5.02 (Executive / CEO Departure and Appointments)."""
    from tradingagents.dataflows.vendors import sec_edgar
    from tradingagents.dataflows.vendors.sec_filings import _filing_rows
    events = []
    try:
        cik = sec_edgar.cik_for(ticker)
        if cik:
            data = sec_edgar._cached_json(f"https://data.sec.gov/submissions/CIK{cik}.json", f"submissions_{cik}.json")
            rows = _filing_rows(data)
            for row in rows:
                filed = row.get("filingDate", "")
                items = row.get("items") or ""
                form = row.get("form", "")
                if filed and filed <= as_of_date and form == "8-K" and "5.02" in items:
                    events.append({
                        "date": filed,
                        "type": "MANAGEMENT_CHANGE",
                        "ticker": ticker.upper(),
                        "status": "confirmed",
                        "published_at": filed,
                        "source": f"SEC Form 8-K Item 5.02 ({filed})",
                        "description": "重大管理层与高管变动 (Item 5.02)",
                    })
    except Exception:
        pass
    return events


def _earnings(ticker: str, as_of_date: str) -> dict | None:
    # A released override records the last cycle, not the next one: it must not
    # short-circuit the vendor lookup, or the upcoming earnings silently vanish.
    official = _official_earnings_date(ticker, as_of_date)
    if official and official["date"] >= as_of_date:
        return official
    if is_historical(as_of_date):
        return None
    # Vendor calendar fallback
    try:
        result = yf_retry(lambda: yf.Ticker(normalize_symbol(ticker)).calendar)
        dates = result.get("Earnings Date", []) if isinstance(result, dict) else []
        if not isinstance(dates, (list, tuple)):
            dates = [dates]
        for value in dates:
            stamp = date.fromisoformat(str(value)[:10]).isoformat()
            if stamp > as_of_date:
                return {"date": stamp, "type": "EARNINGS", "ticker": ticker,
                        "status": "estimated", "published_at": get_current_date(),
                        "source": f"Yahoo Finance calendar for {ticker} (current snapshot)"}
    except Exception:
        pass
    return official


def _same_quarter_history(ticker: str, candidate: str, as_of_date: str) -> list[str]:
    """SEC Item 2.02 8-K dates are actual release disclosure dates, filtered by filing date."""
    from tradingagents.dataflows.vendors import sec_edgar
    from tradingagents.dataflows.vendors.sec_filings import _filing_rows
    cik = sec_edgar.cik_for(ticker)
    if cik is None:
        return []
    data = sec_edgar._cached_json(f"https://data.sec.gov/submissions/CIK{cik}.json", f"submissions_{cik}.json")
    rows = _filing_rows(data)
    oldest = f"{int(as_of_date[:4]) - 6}{as_of_date[4:]}"
    for shard in data.get("filings", {}).get("files", []):
        if shard.get("filingTo", as_of_date) < oldest or shard.get("filingFrom", "9999") > as_of_date:
            continue
        name = shard.get("name", "")
        if re.fullmatch(r"CIK[0-9-]+submissions-[0-9]+\.json", name):
            rows.extend(_filing_rows(sec_edgar._cached_json(f"https://data.sec.gov/submissions/{name}", name)))
    from dateutil.relativedelta import relativedelta
    dated = [row for row in rows if row.get("filingDate") and row["filingDate"] <= as_of_date
             and row.get("form") == "8-K" and "2.02" in (row.get("items") or "")]
    if not dated:
        return []
    # The next fiscal season follows the latest published earnings release;
    # do not let a bad vendor estimate choose the comparison quarter.
    latest = max(date.fromisoformat(row["filingDate"]) for row in dated)
    target = latest + relativedelta(months=3)
    groups = {}
    for row in dated:
        filed = row.get("filingDate", "")
        if not filed or filed > as_of_date or row.get("form") != "8-K" or "2.02" not in (row.get("items") or ""):
            continue
        stamp = date.fromisoformat(filed)
        # One event per fiscal season/year; ±45d matches a quarter while permitting bad estimates.
        delta = (stamp.month - target.month) * 30 + stamp.day - target.day
        delta = min((delta, delta - 365, delta + 365), key=abs)
        if abs(delta) <= 45:
            groups.setdefault(stamp.year, []).append(stamp)
    return [min(values, key=lambda day: abs((day.month - target.month) * 30 + day.day - target.day)).isoformat()
            for _, values in sorted(groups.items())][-4:]


def compute_trading_calendar_end(as_of_date: str, sessions: int, holidays=None) -> str:
    """Compute end date covering `sessions` trading days starting from `as_of_date`."""
    try:
        import exchange_calendars as xcals
        import pandas as pd
        cal = xcals.get_calendar("XNYS")
        ts = pd.Timestamp(as_of_date)
        if cal.is_session(ts):
            offset = max(0, sessions - 1)
            return cal.session_offset(ts, offset).strftime("%Y-%m-%d")
        else:
            first_s = cal.date_to_session(ts, direction="next")
            offset = max(0, sessions - 1)
            return cal.session_offset(first_s, offset).strftime("%Y-%m-%d")
    except Exception:
        pass

    # Built-in fallback: skipping weekends and US market holidays (Thanksgiving, Christmas, New Year's, MLK Day)
    from datetime import timedelta
    cur = date.fromisoformat(as_of_date)
    holidays_set = set(holidays or [
        "2026-11-26",  # Thanksgiving Day
        "2026-12-25",  # Christmas Day
        "2027-01-01",  # New Year's Day
        "2027-01-18",  # Martin Luther King Jr. Day
        "2027-02-15",  # Washington's Birthday / Presidents' Day
    ])
    counted = 1 if (cur.weekday() < 5 and cur.isoformat() not in holidays_set) else 0
    while counted < sessions:
        cur += timedelta(days=1)
        if cur.weekday() >= 5:
            continue
        if cur.isoformat() in holidays_set:
            continue
        counted += 1
    return cur.isoformat()



def _estimate_earnings_from_history(entity: str, as_of_date: str) -> dict | None:
    """Estimate next earnings date using the historical same-quarter 'nth weekday of month' pattern."""
    try:
        history = _same_quarter_history(entity, "", as_of_date)
        if not history:
            return None
        parsed = [date.fromisoformat(d) for d in history if d <= as_of_date]
        if not parsed:
            return None

        # Determine target month, weekday, and nth occurrence of that weekday in that month
        months = [d.month for d in parsed]
        target_month = max(set(months), key=months.count)

        weekdays = [d.weekday() for d in parsed]
        target_weekday = max(set(weekdays), key=weekdays.count)

        nths = []
        for d in parsed:
            nth = sum(1 for day in range(1, d.day + 1) if date(d.year, d.month, day).weekday() == target_weekday)
            nths.append(nth)
        target_nth = max(set(nths), key=nths.count)

        as_of_dt = date.fromisoformat(as_of_date)
        target_year = as_of_dt.year
        import calendar

        def _get_nth_weekday(year, month, weekday, nth):
            days_in_month = calendar.monthrange(year, month)[1]
            cnt = 0
            for day in range(1, days_in_month + 1):
                if date(year, month, day).weekday() == weekday:
                    cnt += 1
                    if cnt == nth:
                        return date(year, month, day)
            return None

        est = _get_nth_weekday(target_year, target_month, target_weekday, target_nth)
        if not est or est <= as_of_dt:
            est = _get_nth_weekday(target_year + 1, target_month, target_weekday, target_nth)

        weekday_names = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
        weekday_label = weekday_names[est.weekday()] if est else ""
        weekday_en = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][target_weekday]
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(target_nth, "th")
        return {
            "date": est.isoformat(),
            "type": "EARNINGS",
            "ticker": entity,
            "status": f"未确认 (Unconfirmed / Estimated: {target_nth}{suffix} {weekday_en} ({weekday_label}))",
            "published_at": as_of_date,
            "source": f"SEC filings pattern for {entity} (estimated from past {len(parsed)} same-quarter filings: {', '.join(history)})",
        }
    except Exception:
        return None


def _straddle_move(calls, puts) -> tuple[float, float, str] | None:
    """(move as a fraction of spot, spot, price basis) of the at-the-money straddle.

    The ATM strike is where call and put prices are closest (put-call parity), so no
    separate spot quote is needed; spot is that strike plus call minus put.
    """
    def price(row):
        bid, ask = row.get("bid") or 0, row.get("ask") or 0
        return ((bid + ask) / 2, "mid") if bid > 0 and ask > 0 else (row.get("lastPrice") or 0, "last")

    call = {r["strike"]: price(r) for r in calls.to_dict("records")}
    put = {r["strike"]: price(r) for r in puts.to_dict("records")}
    strikes = [k for k in call if k in put and call[k][0] > 0 and put[k][0] > 0]
    if not strikes:
        return None
    k = min(strikes, key=lambda s: abs(call[s][0] - put[s][0]))
    spot = k + call[k][0] - put[k][0]
    if spot <= 0:
        return None
    basis = "mid" if call[k][1] == put[k][1] == "mid" else "last"
    return (call[k][0] + put[k][0]) / spot, spot, basis


def _implied_move_lines(ticker: str, as_of_date: str, events: list[dict]) -> list[str]:
    """Options-implied move to the first expiry covering each upcoming event.

    shortcut: reads the live option chain, so only same-day runs get it; historical
    runs would need archived chains.
    """
    if is_historical(as_of_date):
        return []
    try:
        tk = yf.Ticker(normalize_symbol(ticker))
        expiries = sorted(yf_retry(lambda: tk.options) or [])
    except Exception as exc:
        return [f"Options-implied move unavailable ({type(exc).__name__})."]
    lines, used = [], set()
    for event in events:
        expiry = next((e for e in expiries if e >= event["date"]), None)
        if expiry is None or expiry in used:
            continue
        used.add(expiry)
        try:
            chain = yf_retry(lambda exp=expiry: tk.option_chain(exp))
            result = _straddle_move(chain.calls, chain.puts)
        except Exception:
            result = None
        if not result:
            continue
        move, spot, basis = result
        prices = "bid/ask mid" if basis == "mid" else "last trade prices (no live bid/ask)"
        lines.append(
            f"Options-implied move through {expiry} (covers {event['date']} {event['type']} "
            f"{event.get('ticker', '')}): ±{move:.1%} (≈±${move * spot:.2f}); at-the-money straddle "
            f"from {prices}; it spans every session until expiry, not only the event day."
        )
    return lines


def get_event_calendar(
    ticker: str,
    as_of_date: str,
    related_entities: list[str] | None = None,
    compare_tickers: list[str] | None = None,
    horizon_days: int | None = None,
) -> str:
    """Return future events whose schedule was available by ``as_of_date``.

    Historical users can supply event_calendar.events records with date, type,
    source, published_at and status. Future event date and schedule publication
    date are deliberately different fields.
    """
    date.fromisoformat(as_of_date)
    cfg = get_config()
    if not cfg.get("event_calendar_enabled", True):
        return "Event calendar disabled by configuration."
    rows, notes = _official_events(as_of_date)
    rows.extend(cfg.get("event_calendar", {}).get("events", []))
    horizon_days = int(horizon_days if horizon_days is not None else cfg.get("evaluation_horizon_days", 60))
    horizon_end_date = compute_trading_calendar_end(as_of_date, horizon_days, cfg.get("exchange_holidays"))
    _fill_official_macro_schedule(rows, as_of_date, horizon_end_date)

    target_list = compare_tickers if compare_tickers else [ticker]
    from tradingagents.agents.context import is_etf_instrument
    is_etf = any(is_etf_instrument(t, cfg) for t in target_list)

    target_list = list(dict.fromkeys(compare_tickers)) if compare_tickers else [ticker]
    etf_targets = [t for t in target_list if is_etf_instrument(t, cfg)]
    single_targets = [t for t in target_list if not is_etf_instrument(t, cfg)]

    if etf_targets:
        # 1. Index Rebalancing & Reconstitution dates for all compared ETFs
        for t_item in etf_targets:
            rebalance_events = _index_rebalance_events(t_item, as_of_date, horizon_end_date)
            rows.extend(rebalance_events)

        # 2. Top 10 Holdings earnings dates: union and deduplicate across all compared ETFs
        from tradingagents.dataflows.vendors.etf import get_etf_holdings
        holding_map: dict[str, dict[str, float]] = {}
        for t_item in etf_targets:
            try:
                holdings = get_etf_holdings(t_item, as_of_date)[:10]
            except Exception:
                holdings = []
            for h in holdings:
                sym = h.get("ticker")
                w = float(h.get("weight", 0.0))
                if sym and sym.upper() not in [et.upper() for et in etf_targets]:
                    holding_map.setdefault(sym.upper(), {})[t_item.upper()] = w

        for sym, weights in holding_map.items():
            w_desc = ", ".join(f"{t} 权重 {w:.1%}" for t, w in weights.items())
            w_src = ", ".join(f"{t} weight {w:.2%}" for t, w in weights.items())
            # Same issuer-IR -> filed 8-K -> vendor -> history chain used for a single stock.
            event = _constituent_earnings_event(sym, as_of_date)
            if event:
                event = dict(
                    event,
                    ticker=f"{sym} ({w_desc})",
                    raw_ticker=sym,
                    source=f"Top holding {sym}: {event['source']} ({w_src})",
                )
                rows.append(event)

    for t_item in single_targets:
        related = (cfg.get("related_entities") or {}).get(t_item.upper(), [])
        entities = list(dict.fromkeys([t_item, *(related_entities or related)]))[:7]
        for entity in entities:
            event = _earnings(entity, as_of_date)
            if event:
                from tradingagents.dataflows.earnings_dates import check_earnings_date
                history = (cfg.get("earnings_release_history") or {}).get(entity.upper())
                if history is None:
                    try:
                        history = _same_quarter_history(entity, event["date"], as_of_date)
                    except Exception:
                        history = []
                history = [value for value in history if str(value) <= as_of_date]
                is_official_confirmed = event.get("status") in ("confirmed", "user-verified")
                checked = check_earnings_date(event["date"], history, cfg.get("exchange_holidays"))
                if is_official_confirmed:
                    # Keep the real label: a user-verified override must never be
                    # displayed as if the issuer had confirmed it.
                    checked["status"] = event.get("status")
                    checked["reasons"] = []
                event.update(checked)
                if not is_official_confirmed and event["history_count"] < 4:
                    event["reasons"].append("fewer than four same-quarter announcement dates available")
                rows.append(event)
            else:
                est_event = _estimate_earnings_from_history(entity, as_of_date)
                if est_event:
                    rows.append(est_event)
                else:
                    notes.append(f"Earnings {entity}: no dated/confirmed schedule available as of {as_of_date}.")

    eligible = []
    excluded_count = 0
    for row in rows:
        try:
            event_date = date.fromisoformat(row["date"]).isoformat()
            published = date.fromisoformat(row["published_at"]).isoformat()
            is_released = ("已发布" in str(row.get("status", ""))) or bool(row.get("is_released"))
            if (event_date > as_of_date or is_released) and as_of_date >= published and row.get("source"):
                if event_date <= horizon_end_date or is_released:
                    eligible.append(row)
                else:
                    excluded_count += 1
        except (KeyError, ValueError, TypeError):
            continue
    eligible.sort(key=lambda row: row["date"])
    target_hdr = f"Joint Comparison: {', '.join(compare_tickers)}" if compare_tickers else ticker.upper()
    lines = [f"# Event calendar as of {as_of_date} for {target_hdr}",
             f"Evaluation horizon: {horizon_days} trading sessions (through {horizon_end_date}). Events after {horizon_end_date} excluded.",
             "| Event date | Event | Status | Schedule known by | Source |", "|---|---|---|---|---|"]
    seen = set()
    for row in eligible:
        key = (row["date"], row["type"], row.get("ticker"))
        if key in seen:
            continue
        status = row.get("status", "estimated")
        status_display = status
        if status == "suspicious":
            status_display = "【可疑】"
            if row.get("type") == "EARNINGS":
                try:
                    est_row = _estimate_earnings_from_history(row.get("ticker") or ticker, as_of_date)
                    if est_row and est_row.get("date"):
                        est_d = date.fromisoformat(est_row["date"])
                        weekday_names = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
                        weekday_names_en = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
                        wk_zh = weekday_names[est_d.weekday()]
                        wk_en = weekday_names_en[est_d.weekday()]
                        cfg_lang = str(cfg.get("output_language") or "").lower()
                        if cfg_lang.startswith("en"):
                            status_display = f"【Suspicious - Historical pattern estimate: {est_row['date']} ({wk_en})】"
                        else:
                            status_display = f"【可疑 - 建议参考历史规律估算: {est_row['date']} ({wk_zh})】"
                except Exception:
                    pass
        reasons = row.get("reasons", [])
        reasons_text = f" ({'; '.join(reasons)})" if reasons else ""
        lines.append(f"| {row['date']} | {row['type']} {row.get('ticker', '')} | "
                     f"{status_display}{reasons_text} | {row['published_at']} | {row['source']} |")
        seen.add(key)
        max_events = 50 if (is_etf or compare_tickers) else 15
        if len(seen) >= max_events:
            break

    if not seen:
        lines.append("Calendar unavailable: no verifiable schedule vintage; this does not mean no catalysts.")
    lines.extend(notes)
    if not compare_tickers:
        lines.extend(_implied_move_lines(ticker, as_of_date, [r for r in eligible if r["date"] > as_of_date][:3]))

    # Output released earnings results summary for constituents
    released_rows = [r for r in rows if (("已发布" in str(r.get("status", ""))) or r.get("is_released")) and r.get("summary")]
    if released_rows:
        lines.append("\n### 成分股已发布财报结果摘要 (Recently Released Constituent Earnings & Actuals vs Consensus):")
        lines.append("| 发布时间 | 标的 | 状态 | 财报结果与业绩摘要 (营收 / EPS / 指引 vs 市场预期) | 信息来源 |")
        lines.append("|:---|:---:|:---:|:---|:---|")
        seen_rel = set()
        for rel in released_rows:
            r_sym = rel.get("raw_ticker", rel.get("ticker"))
            if r_sym in seen_rel:
                continue
            seen_rel.add(r_sym)
            source_cell = rel.get("summary_source") or rel["source"]
            lines.append(f"| {rel['date']} | **{r_sym}** | {rel['status']} | {rel['summary']} | {source_cell} |")

    # Scan and display recent Form 8-K Item 5.02 executive changes
    recent_major_events = []
    for t_item in single_targets:
        recent_major_events.extend(_scan_8k_item_502(t_item, as_of_date))
    if recent_major_events:
        lines.append("\n### 近期重大公司治理与高管人事变动 (Recent Governance & Executive Events: SEC 8-K Item 5.02):")
        lines.append("| 生效/发布日期 | 标的 | 事件类型 | 详情 | 信息来源 |")
        lines.append("|:---|:---:|:---:|:---|:---|")
        for rev in recent_major_events:
            lines.append(f"| {rev['date']} | **{rev['ticker']}** | {rev['type']} | {rev['description']} | {rev['source']} |")

    return "\n".join(lines)
