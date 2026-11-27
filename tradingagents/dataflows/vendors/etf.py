"""ETF Fundamentals vendor.

Provides fund-level metrics:
- Top 10 holdings and weights, top 10 total weight, sector breakdown
- Holding-weighted trailing P/E, forward P/E, 10-year valuation historical percentiles
- Weighted earnings growth rate
- Equity Risk Premium (ERP) = Forward earnings yield (1 / forward P/E) - 10-year Treasury yield (FRED DGS10)
- Expense ratio, fund turnover, net assets/flows
- Point-in-time mode: SEC N-PORT filings filtered by filing date on/before as_of_date, with explicit lag days
- Real-time mode: yfinance funds_data
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yfinance as yf

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.date_window import is_historical
from tradingagents.dataflows.files import replace_file
from tradingagents.dataflows.symbols import normalize_symbol

logger = logging.getLogger(__name__)

# Known ETF CIK mappings for SEC EDGAR
_ETF_CIKS: dict[str, str] = {
    "QQQ": "0001067839",   # INVESCO QQQ TRUST, SERIES 1
    "SPY": "0000884394",   # SPDR S&P 500 ETF TRUST
    "IVV": "0001100663",   # ISHARES TRUST
    "VOO": "0000036405",   # VANGUARD INDEX FUNDS
    "IWM": "0001100663",   # ISHARES TRUST
    "DIA": "0001064642",   # SPDR DOW JONES INDUSTRIAL AVERAGE ETF TRUST
    "QQEW": "0001209028",  # FIRST TRUST EXCHANGE-TRADED FUND
    "RSP": "0001209028",   # INVESCO S&P 500 EQUAL WEIGHT ETF
    "SOXX": "0001100663",  # ISHARES TRUST
    "SMH": "0001137360",   # VANECK ETF TRUST
    "XLK": "0001064641",   # SELECT SECTOR SPDR TRUST
}

# Common company name to ticker mapping for N-PORT XML parsing
_NAME_TO_TICKER: dict[str, str] = {
    "nvidia": "NVDA",
    "apple": "AAPL",
    "micron": "MU",
    "microsoft": "MSFT",
    "advanced micro devices": "AMD",
    "amazon": "AMZN",
    "tesla": "TSLA",
    "alphabet": "GOOGL",
    "intel": "INTC",
    "broadcom": "AVGO",
    "meta platforms": "META",
    "costco": "COST",
    "netflix": "NFLX",
    "asml": "ASML",
    "qualcomm": "QCOM",
    "cisco": "CSCO",
    "linde": "LIN",
    "pepsico": "PEP",
    "adobe": "ADBE",
    "applied materials": "AMAT",
    "texas instruments": "TXN",
    "arm holdings": "ARM",
    "palo alto networks": "PANW",
    "kla": "KLAC",
    "synopsys": "SNPS",
    "cadence": "CDNS",
    "marvell": "MRVL",
    "lam research": "LRCX",
    "taiwan semiconductor": "TSM",
    "berkshire": "BRK.B",
    "jpmorgan": "JPM",
    "visa": "V",
    "mastercard": "MA",
    "exxon": "XOM",
    "johnson & johnson": "JNJ",
    "procter & gamble": "PG",
    "home depot": "HD",
    "eli lilly": "LLY",
}


def _resolve_holding_ticker(name: str, cusip: str | None = None) -> str:
    """Best-effort resolve company name or CUSIP to standard ticker."""
    cleaned = (name or "").lower().strip()
    for pattern, tkr in _NAME_TO_TICKER.items():
        if pattern in cleaned:
            return tkr
    # Try alphanumeric uppercase words if looks like ticker
    match = re.search(r"\b([A-Z]{1,5})\b", name or "")
    if match:
        return match.group(1)
    return (name[:12] if name else "UNKNOWN").strip()


def _get_cache_dir() -> Path:
    cfg = get_config()
    try:
        base = Path(cfg.get("data_cache_dir") or (Path.home() / ".tradingagents" / "cache"))
        folder = base / "etf"
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    except (PermissionError, OSError):
        folder = Path.cwd() / ".cache" / "etf"
        folder.mkdir(parents=True, exist_ok=True)
        return folder


def _get_sec_nport_filing(ticker: str, as_of_date: str) -> dict | None:
    """Find and fetch the latest SEC NPORT-P / NPORT-EX filing before as_of_date."""
    cik = _ETF_CIKS.get(ticker.upper())
    if not cik:
        return None
    cache_dir = _get_cache_dir() / "nport"
    cache_dir.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": "TradingAgents/1.0 (etf-reader@tradingagents.ai)"}
    sub_cache = cache_dir / f"submissions_{cik}.json"
    data = None
    if sub_cache.is_file():
        with contextlib.suppress(Exception):
            data = json.loads(sub_cache.read_text(encoding="utf-8"))
    if data is None:
        try:
            url = f"https://data.sec.gov/submissions/CIK{cik.zfill(10)}.json"
            res = requests.get(url, headers=headers, timeout=15)
            if res.status_code == 200:
                data = res.json()
                replace_file(sub_cache, lambda tmp: Path(tmp).write_text(json.dumps(data), encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not fetch SEC submissions for CIK %s: %s", cik, exc)
            return None

    if not data:
        return None

    filings = data.get("filings", {}).get("recent", {})
    forms = filings.get("form", [])
    filing_dates = filings.get("filingDate", [])
    report_dates = filings.get("reportDate", [])
    accession_nums = filings.get("accessionNumber", [])

    latest_idx = None
    for i, (f, fd) in enumerate(zip(forms, filing_dates, strict=False)):
        if "NPORT" in f and fd <= as_of_date:
            latest_idx = i
            break

    if latest_idx is None:
        return None

    f_date = filing_dates[latest_idx]
    r_date = report_dates[latest_idx]
    acc = accession_nums[latest_idx]
    acc_clean = acc.replace("-", "")

    # Calculate lag days
    as_of_dt = datetime.strptime(as_of_date, "%Y-%m-%d").date()
    f_dt = datetime.strptime(f_date, "%Y-%m-%d").date()
    r_dt = datetime.strptime(r_date, "%Y-%m-%d").date()
    filing_lag = (as_of_dt - f_dt).days
    report_lag = (as_of_dt - r_dt).days

    # Fetch / parse primary_doc.xml
    xml_path = cache_dir / f"{acc_clean}_primary_doc.xml"
    xml_content = None
    if xml_path.is_file():
        with contextlib.suppress(Exception):
            xml_content = xml_path.read_bytes()
    if xml_content is None:
        try:
            xml_url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_clean}/primary_doc.xml"
            x_res = requests.get(xml_url, headers=headers, timeout=20)
            if x_res.status_code == 200:
                xml_content = x_res.content
                replace_file(xml_path, lambda tmp: Path(tmp).write_bytes(xml_content))
        except Exception as exc:
            logger.warning("Could not download N-PORT xml %s: %s", acc, exc)
            return None

    if not xml_content:
        return None

    try:
        root = ET.fromstring(xml_content)
    except Exception as exc:
        logger.warning("XML parse error on N-PORT %s: %s", acc, exc)
        return None

    holdings = []
    # Search elements with tag invstOrSec regardless of namespace
    for elem in root.iter():
        if elem.tag.endswith("invstOrSec"):
            name = ""
            val = 0.0
            pct = 0.0
            cusip = None
            for child in elem:
                ctag = child.tag.split("}")[-1]
                if ctag == "name":
                    name = child.text or ""
                elif ctag == "valUSD":
                    try:
                        val = float(child.text or 0)
                    except ValueError:
                        val = 0.0
                elif ctag == "pctVal":
                    try:
                        pct = float(child.text or 0) / 100.0
                    except ValueError:
                        pct = 0.0
                elif ctag == "cusip":
                    cusip = child.text
            if name and pct > 0:
                tkr = _resolve_holding_ticker(name, cusip)
                holdings.append({
                    "ticker": tkr,
                    "name": name,
                    "weight": pct,
                    "val_usd": val,
                    "cusip": cusip,
                })

    # Consolidate by ticker (e.g. GOOG and GOOGL or dual share classes)
    by_ticker: dict[str, dict] = {}
    for h in holdings:
        t = h["ticker"]
        if t in by_ticker:
            by_ticker[t]["weight"] += h["weight"]
            by_ticker[t]["val_usd"] += h["val_usd"]
        else:
            by_ticker[t] = dict(h)

    sorted_holdings = sorted(by_ticker.values(), key=lambda x: x["weight"], reverse=True)
    return {
        "source_type": "SEC N-PORT (Point-in-Time)",
        "filing_form": forms[latest_idx],
        "accession_number": acc,
        "filing_date": f_date,
        "report_date": r_date,
        "filing_lag_days": filing_lag,
        "report_lag_days": report_lag,
        "holdings": sorted_holdings,
    }


ETF_CACHE_CODE_VERSION = "2.3.0"

# Cache file of each issuer-specific holdings feed (shared with compare_flow's cache check)
HOLDINGS_CACHE_FILES = {"SPY": "ssga_spy_holdings.json", "QQQ": "invesco_qqq_holdings.json"}


def _fetch_ssga_spy_official_holdings(as_of_date: str) -> dict | None:
    """Fetch official State Street/SSGA SPY daily holdings spreadsheet."""
    cfg = get_config()
    out_lang = cfg.get("output_language", "zh-CN")
    is_en = str(out_lang).lower().startswith("en")

    cache_path = _get_cache_dir() / HOLDINGS_CACHE_FILES["SPY"]
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached
                and cached.get("code_version") == ETF_CACHE_CODE_VERSION
                and cached.get("holdings")
                and len(cached["holdings"]) >= 400
            ):
                return cached
        except Exception:
            pass

    try:
        import io
        url = "https://www.ssga.com/library-content/products/fund-data/etfs/us/holdings-daily-us-en-spy.xlsx"
        headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
        res = requests.get(url, headers=headers, timeout=15)
        if res.status_code == 200:
            raw_sheet = pd.read_excel(io.BytesIO(res.content), header=None)
            as_of_str = as_of_date
            if len(raw_sheet) > 2 and raw_sheet.iloc[2, 1] is not None:
                val = str(raw_sheet.iloc[2, 1])
                match = re.search(r"(\d{1,2}-[A-Za-z]{3}-\d{4})", val)
                if match:
                    with contextlib.suppress(Exception):
                        as_of_str = pd.to_datetime(match.group(1)).strftime("%Y-%m-%d")

            df = pd.read_excel(io.BytesIO(res.content), skiprows=4)
            holdings = []
            for _, r in df.iterrows():
                tkr = str(r.get("Ticker", "")).strip().upper()
                if not tkr or tkr in ("NAN", "-", "NONE"):
                    continue
                try:
                    wt = float(r.get("Weight", 0.0)) / 100.0
                except (ValueError, TypeError):
                    wt = 0.0
                if wt > 0:
                    try:
                        shs = float(r.get("Shares Held", 0.0))
                    except (ValueError, TypeError):
                        shs = 0.0
                    holdings.append({
                        "ticker": tkr,
                        "name": str(r.get("Name", tkr)),
                        "weight": wt,
                        "shares_held": shs,
                    })

            if holdings:
                holdings = sorted(holdings, key=lambda x: x["weight"], reverse=True)
                src_label = (
                    f"State Street/SSGA Official Daily Holdings (SPDR S&P 500 ETF Trust, As of {as_of_str})"
                    if is_en
                    else f"State Street/SSGA 官方每日持仓 (SPDR S&P 500 ETF Trust，截至 {as_of_str})"
                )
                data = {
                    "code_version": ETF_CACHE_CODE_VERSION,
                    "issuer": "State Street/SSGA",
                    "fund_name": "SPDR S&P 500 ETF Trust",
                    "as_of": as_of_str,
                    "source_label": src_label,
                    "holdings": holdings,
                }
                replace_file(cache_path, lambda tmp: Path(tmp).write_text(json.dumps(data), encoding="utf-8"))
                return data
    except Exception as exc:
        logger.debug("Could not fetch SSGA SPY daily holdings: %s", exc)
    return None


def _fetch_invesco_qqq_official_holdings(as_of_date: str) -> dict | None:
    """Fetch official Invesco QQQ daily holdings and constituent weights."""
    cfg = get_config()
    out_lang = cfg.get("output_language", "zh-CN")
    is_en = str(out_lang).lower().startswith("en")

    cache_path = _get_cache_dir() / HOLDINGS_CACHE_FILES["QQQ"]
    if cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_label = str(cached.get("source_label") or "")
            if (
                cached
                and cached.get("code_version") == ETF_CACHE_CODE_VERSION
                and cached.get("holdings")
                and len(cached["holdings"]) >= 80
                and ("Third-Party Mirror" in cached_label or "第三方镜像" in cached_label)
            ):
                return cached
        except Exception:
            pass

    try:
        headers = {"User-Agent": "daggerok-etf-feed/1.0 (+https://github.com/daggerok/Invesco)"}
        meta_url = "https://daggerok.github.io/Invesco/api/invesco/funds/QQQ/meta.json"
        holdings_url = "https://daggerok.github.io/Invesco/api/invesco/funds/QQQ/holdings/001.json"

        as_of_str: str | None = None
        try:
            meta_res = requests.get(meta_url, headers=headers, timeout=10)
            if meta_res.status_code == 200:
                meta_json = meta_res.json()
                raw_as_of = meta_json.get("holdings", {}).get("asOfDate") or meta_json.get("holdings", {}).get("asOf")
                if raw_as_of:
                    as_of_str = str(raw_as_of).strip()
        except Exception as meta_exc:
            logger.debug("QQQ mirror metadata unavailable, continuing with holdings fetch: %s", meta_exc)

        holdings_res = requests.get(holdings_url, headers=headers, timeout=12)
        if holdings_res.status_code == 200:
            h_data = holdings_res.json()
            rows = h_data.get("rows", [])
            holdings = []
            for r in rows:
                tkr = str(r.get("Ticker", "")).strip().upper()
                if not tkr or tkr in ("NAN", "-", "NONE"):
                    continue
                try:
                    wt = float(r.get("Weight", 0.0)) / 100.0
                except (ValueError, TypeError):
                    wt = 0.0
                if wt > 0:
                    try:
                        shs = float(r.get("Shares Held", 0.0))
                    except (ValueError, TypeError):
                        shs = 0.0
                    try:
                        mv = float(r.get("Market Value", 0.0))
                    except (ValueError, TypeError):
                        mv = 0.0
                    holdings.append({
                        "ticker": tkr,
                        "name": str(r.get("Name", tkr)),
                        "weight": wt,
                        "shares_held": shs,
                        "market_value": mv,
                    })

            if holdings:
                holdings = sorted(holdings, key=lambda x: x["weight"], reverse=True)
                if as_of_str:
                    src_label = (
                        f"Third-Party Mirror (daggerok/Invesco GitHub Pages, QQQ, As of {as_of_str})"
                        if is_en
                        else f"第三方镜像 (daggerok/Invesco GitHub Pages，QQQ，截至 {as_of_str})"
                    )
                else:
                    src_label = (
                        "Third-Party Mirror (daggerok/Invesco GitHub Pages, QQQ, date unverified)"
                        if is_en
                        else "第三方镜像 (daggerok/Invesco GitHub Pages，QQQ，日期未核实)"
                    )
                data = {
                    "code_version": ETF_CACHE_CODE_VERSION,
                    "issuer": "Invesco",
                    "mirror": "daggerok/Invesco",
                    "fund_name": "Invesco QQQ Trust, Series 1",
                    "as_of": as_of_str,
                    "source_label": src_label,
                    "holdings": holdings,
                }
                replace_file(cache_path, lambda tmp: Path(tmp).write_text(json.dumps(data), encoding="utf-8"))
                return data
    except Exception as exc:
        logger.debug("Could not fetch QQQ holdings from third-party mirror: %s", exc)
    return None


# Standard semiconductor constituent set for full-portfolio sector aggregation
_SEMICONDUCTOR_TICKERS = {
    "NVDA", "AVGO", "QCOM", "TXN", "AMD", "AMAT", "LRCX", "ADI", "MU",
    "KLAC", "MRVL", "ASML", "ON", "MCHP", "CDNS", "SNPS", "ARM", "INTC",
    "NXPI", "MPWR", "TSM", "TER", "ENTG", "SWKS", "QRVO",
}


def _fetch_nasdaq100_official_constituents() -> list[dict] | None:
    """Fetch official Nasdaq-100 constituents with real market caps and weights."""
    cache_path = _get_cache_dir() / "nasdaq100_constituents.json"
    if cache_path.is_file():
        try:
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            if data and isinstance(data, list) and len(data) >= 80:
                return data
        except Exception:
            pass

    try:
        headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"}
        r = requests.get("https://api.nasdaq.com/api/quote/list-type/nasdaq100", headers=headers, timeout=12)
        if r.status_code == 200:
            rows = r.json().get("data", {}).get("data", {}).get("rows", [])
            caps = []
            for row in rows:
                sym = row.get("symbol", "").strip().upper()
                cap_str = row.get("marketCap", "").replace(",", "").strip()
                try:
                    cap = float(cap_str)
                except ValueError:
                    cap = 0.0
                if sym and cap > 0:
                    caps.append({
                        "ticker": sym,
                        "name": row.get("companyName", sym),
                        "market_cap": cap,
                    })
            if caps:
                caps = sorted(caps, key=lambda x: x["market_cap"], reverse=True)
                tot_cap = sum(c["market_cap"] for c in caps)
                for c in caps:
                    c["weight"] = c["market_cap"] / tot_cap
                replace_file(cache_path, lambda tmp: Path(tmp).write_text(json.dumps(caps), encoding="utf-8"))
                return caps
    except Exception as exc:
        logger.debug("Could not fetch Nasdaq-100 constituents from API: %s", exc)
    return None


def validate_cross_etf_holdings(ticker: str, target_holdings: list[dict], as_of_date: str, output_language: str = "zh-CN") -> list[str]:
    """Validate against counterpart ETF to detect data contamination:
    - Only flag data contamination when 3 or more stocks have an absolute weight difference <= 0.003 (0.3 percentage points).
    - Dual-held constituent weight ratio differences are for information only and never force refetching.
    """
    is_en = str(output_language).lower().startswith("en")
    warnings = []
    tkr = ticker.upper()
    other_ticker = "SPY" if tkr == "QQQ" else ("QQQ" if tkr == "SPY" else None)
    if not other_ticker or not target_holdings:
        return warnings

    try:
        if is_historical(as_of_date):
            other_data = _get_sec_nport_filing(other_ticker, as_of_date)
        elif other_ticker == "SPY":
            other_data = _fetch_ssga_spy_official_holdings(as_of_date)
        else:
            other_data = _fetch_invesco_qqq_official_holdings(as_of_date)

        if not other_data or not other_data.get("holdings"):
            return warnings

        other_map = {h["ticker"].upper(): float(h.get("weight", 0.0)) for h in other_data["holdings"] if h.get("ticker")}
        polluted_stocks = []
        ratio_notes = []
        for h in target_holdings[:20]:
            sym = h.get("ticker", "").upper()
            if sym in other_map:
                w1 = float(h.get("weight", 0.0))
                w2 = other_map[sym]
                if abs(w1 - w2) <= 0.003:
                    polluted_stocks.append(f"{sym} ({w1:.2%} vs {w2:.2%})")
                elif w1 > 0 and w2 > 0:
                    r = w1 / w2
                    ratio_notes.append(f"{sym}: {r:.2f}x")

        # Condition (c): Only flag if 3 or more stocks are within 0.3 percentage points
        if len(polluted_stocks) >= 3:
            if is_en:
                warnings.append(
                    f"[Cross-ETF Data Contamination Warning]: {tkr} and {other_ticker} share near-identical weights (diff <= 0.3%) for 3+ stocks "
                    f"({', '.join(polluted_stocks[:4])}); data source may be polluted."
                )
            else:
                warnings.append(
                    f"[跨 ETF 数据污染校验异常]: {tkr} 与对照 ETF {other_ticker} 在 3 只以上权重股上检测到差距在 0.3 个百分点以内的异常接近持仓 "
                    f"({', '.join(polluted_stocks[:4])})，可能存在数据源污染。"
                )
    except Exception as exc:
        logger.debug("validate_cross_etf_holdings error: %s", exc)
    return warnings


def get_etf_holdings_with_source(
    ticker: str, as_of_date: str, *, point_in_time: bool = False
) -> tuple[list[dict], str, list[str]]:
    """Retrieve holdings, issuer source label, and validation warnings."""
    tkr = ticker.upper()
    cfg = get_config()
    out_lang = cfg.get("output_language", "zh-CN")
    is_en = str(out_lang).lower().startswith("en")
    warnings = []

    # 1. Historical mode: strictly stop at SEC N-PORT point-in-time holdings (never fall back to live feeds/mirrors)
    if is_historical(as_of_date):
        nport = _get_sec_nport_filing(tkr, as_of_date)
        if nport and nport.get("holdings"):
            source_label = (
                f"Point-in-Time Mode (SEC N-PORT {nport['filing_form']} filing date: {nport['filing_date']}, "
                f"report date: {nport['report_date']}, filing lag: {nport['filing_lag_days']} days, "
                f"report lag: {nport['report_lag_days']} days)"
                if is_en
                else f"时点模式 (SEC N-PORT {nport['filing_form']} 申报日期: {nport['filing_date']}, "
                f"报告期截至: {nport['report_date']}, 申报滞后天数: {nport['filing_lag_days']} 天, "
                f"报告期滞后天数: {nport['report_lag_days']} 天)"
            )
            return nport["holdings"], source_label, []
        label = (
            "SEC N-PORT holdings unavailable by the analysis date"
            if is_en or point_in_time
            else "截至分析日无可用的 SEC N-PORT 历史持仓申报"
        )
        return [], label, []

    # 2. Issuer-specific daily holdings: State Street/SSGA for SPY
    if tkr == "SPY":
        ssga = _fetch_ssga_spy_official_holdings(as_of_date)
        if ssga and ssga.get("holdings"):
            return ssga["holdings"], ssga["source_label"], []

    # 3. Third-party GitHub Pages mirror for QQQ live holdings
    if tkr == "QQQ":
        qqq_mirror = _fetch_invesco_qqq_official_holdings(as_of_date)
        if qqq_mirror and qqq_mirror.get("holdings"):
            return qqq_mirror["holdings"], qqq_mirror["source_label"], []

    # 4. Fallback via yfinance funds_data with cross-ETF pollution rejection
    try:
        t = yf.Ticker(normalize_symbol(tkr))
        fd = getattr(t, "funds_data", None)
        if fd and hasattr(fd, "top_holdings") and fd.top_holdings is not None:
            df = fd.top_holdings
            holdings = []
            for sym, row in df.iterrows():
                holdings.append({
                    "ticker": str(sym),
                    "name": str(row.get("Name", sym)),
                    "weight": float(row.get("Holding Percent", 0.0)),
                })
            if holdings:
                cross_warn = validate_cross_etf_holdings(tkr, holdings, as_of_date, output_language=out_lang)
                if cross_warn:
                    logger.warning("Rejecting contaminated yfinance funds_data for %s: %s", tkr, cross_warn)
                    warnings.extend(cross_warn)
                else:
                    label = f"Yahoo Finance fund holdings ({as_of_date})" if is_en else f"Yahoo Finance 基金持仓数据 ({as_of_date})"
                    return holdings, label, []
    except Exception as exc:
        logger.debug("yfinance funds_data top_holdings failed for %s: %s", tkr, exc)

    # 5. Nothing usable: report that, never substitute a table of our own
    if is_en:
        label = "Holdings unavailable: no data source returned usable holdings"
    else:
        label = "持仓数据不可用：所有数据源均未返回可用持仓"
    return [], label, warnings


def get_etf_holdings(ticker: str, as_of_date: str) -> list[dict]:
    """Retrieve holdings and weights for ticker as of as_of_date."""
    holdings, _, _ = get_etf_holdings_with_source(ticker, as_of_date)
    return holdings


def _holdings_file_date(source_label: str, as_of_date: str) -> str:
    """The constituent file's own date, not the run date."""
    patterns = (
        r"As of\s+(\d{4}-\d{2}-\d{2})",
        r"报告期截至:\s*(\d{4}-\d{2}-\d{2})",
        r"report date:\s*(\d{4}-\d{2}-\d{2})",
        r"(\d{4}-\d{2}-\d{2})",
    )
    for pattern in patterns:
        match = re.search(pattern, source_label or "")
        if match:
            return match.group(1)
    return "unknown"


def get_etf_holdings_provenance(ticker: str, as_of_date: str) -> dict[str, Any]:
    """Holdings provenance for reports: actual source label, file date, validation warnings.

    Unlike an LLM-written summary, this is the dataflow's own record of what was used, so a
    report can never claim "verified" while the validation layer emitted warnings.
    """
    cfg = get_config()
    out_lang = cfg.get("output_language", "zh-CN")
    holdings, source_label, source_warnings = get_etf_holdings_with_source(ticker, as_of_date)
    warnings = list(source_warnings)

    held = sorted(
        [h for h in holdings if h.get("ticker") and float(h.get("weight", 0.0) or 0.0) > 0],
        key=lambda h: float(h.get("weight", 0.0)),
        reverse=True,
    )
    if not held:
        warnings.append(
            "[Holdings Unavailable]: no data source returned usable holdings."
            if str(out_lang).lower().startswith("en")
            else "[持仓数据不可用]: 所有数据源均未返回可用持仓。"
        )
    try:
        warnings.extend(validate_cross_etf_holdings(ticker, held, as_of_date, output_language=out_lang))
    except Exception as exc:
        logger.debug("Holdings validator failed for %s: %s", ticker, exc)

    historical = is_historical(as_of_date)
    enhanced = []
    for holding in held[:10]:
        if historical:
            # Historical provenance must never read live Yahoo .info (current market cap/PE).
            fundamentals = {}
        else:
            try:
                fundamentals = _get_holding_fundamentals(holding.get("ticker", ""))
            except Exception:
                fundamentals = {}
        merged = {**holding, **fundamentals}
        if not merged.get("market_cap") and holding.get("market_cap"):
            merged["market_cap"] = holding["market_cap"]
        enhanced.append(merged)
    has_pit_caps = sum(1 for h in enhanced if (h.get("market_cap") or 0) > 0) >= 7
    if not historical or has_pit_caps:
        try:
            warnings.extend(validate_top_holdings_market_cap_ratio(enhanced, output_language=out_lang))
        except Exception as exc:
            logger.debug("Top-10 market-cap validation failed for %s: %s", ticker, exc)

    return {
        "ticker": ticker.upper(),
        "as_of_date": as_of_date,
        "source": source_label,
        "holdings_file_date": _holdings_file_date(source_label, as_of_date) if held else "unknown",
        "constituent_count": len(held),
        "top10_total_weight": sum(float(h.get("weight", 0.0)) for h in held[:10]),
        "warnings": warnings,
        "verified": not warnings,
    }


def validate_top_holdings_market_cap_ratio(top10: list[dict], output_language: str = "zh-CN") -> list[str]:
    """Validate top 10 weights vs market cap ratios, properly handling multi-share class companies like Alphabet (GOOG/GOOGL)."""
    is_en = str(output_language).lower().startswith("en")
    warnings = []
    top10_tickers = {h.get("ticker", "").upper() for h in top10}
    if "AVGO" not in top10_tickers:
        if is_en:
            warnings.append("[Holdings Check Warning]: Top 10 holdings omit core mega-cap tech constituent Broadcom (AVGO).")
        else:
            warnings.append("[持仓校验异常]: 前十大持仓缺失核心大市值科技股 Broadcom (AVGO)")

    # Multi-share class adjustments: GOOG and GOOGL share the same corporate market cap
    # Divide corporate cap by 2 for single share class representation in top 10
    adjusted_caps = {}
    for h in top10:
        sym = h.get("ticker", "").upper()
        cap = h.get("market_cap")
        if cap and cap > 0:
            if sym in ("GOOG", "GOOGL") or sym in ("BRK.A", "BRK.B"):
                adjusted_caps[sym] = cap * 0.50
            else:
                adjusted_caps[sym] = cap

    tot_weight = sum(float(h.get("weight", 0.0)) for h in top10)
    if len(adjusted_caps) >= 7 and tot_weight > 0:
        tot_cap = sum(adjusted_caps.values())
        for h in top10:
            sym = h.get("ticker", "").upper()
            cap = adjusted_caps.get(sym)
            if cap and cap > 0 and tot_cap > 0:
                w_share = float(h.get("weight", 0.0)) / tot_weight
                c_share = cap / tot_cap
                rel_dev = abs(w_share - c_share) / c_share if c_share > 0 else 0.0
                if rel_dev > 0.50:
                    if is_en:
                        warnings.append(
                            f"[Holdings Discrepancy Note]: {sym} weight share {w_share:.1%} vs adjusted market-cap share {c_share:.1%} (deviation {rel_dev:.0%})"
                        )
                    else:
                        warnings.append(
                            f"[异常标记: 持仓权重与市值比例偏离度超 50%]: {sym} "
                            f"前十权重占比 {w_share:.1%} vs 市值占比 {c_share:.1%} (偏离 {rel_dev:.0%})"
                        )
    return warnings


def _classify_sector_all_holdings(holdings: list[dict]) -> dict[str, float]:
    """Classify and aggregate sector allocations across ALL constituents."""
    sector_weights: dict[str, float] = {
        "technology": 0.0,
        "semiconductor": 0.0,
        "communication_services": 0.0,
        "consumer_cyclical": 0.0,
        "consumer_defensive": 0.0,
        "healthcare": 0.0,
        "industrials": 0.0,
        "financial_services": 0.0,
        "energy": 0.0,
        "utilities": 0.0,
        "basic_materials": 0.0,
        "real_estate": 0.0,
    }

    _SECTOR_MAP = {
        # Tech & Semi
        "NVDA": ("technology", "semiconductor"), "AVGO": ("technology", "semiconductor"),
        "AAPL": ("technology", None), "MSFT": ("technology", None),
        "AMD": ("technology", "semiconductor"), "QCOM": ("technology", "semiconductor"),
        "TXN": ("technology", "semiconductor"), "AMAT": ("technology", "semiconductor"),
        "LRCX": ("technology", "semiconductor"), "MU": ("technology", "semiconductor"),
        "ADI": ("technology", "semiconductor"), "KLAC": ("technology", "semiconductor"),
        "SNPS": ("technology", "semiconductor"), "CDNS": ("technology", "semiconductor"),
        "ASML": ("technology", "semiconductor"), "INTC": ("technology", "semiconductor"),
        "MRVL": ("technology", "semiconductor"), "ARM": ("technology", "semiconductor"),
        "MPWR": ("technology", "semiconductor"), "NXPI": ("technology", "semiconductor"),
        "TER": ("technology", "semiconductor"), "MCHP": ("technology", "semiconductor"),
        "ON": ("technology", "semiconductor"), "SWKS": ("technology", "semiconductor"),
        "ADBE": ("technology", None), "INTU": ("technology", None),
        "PANW": ("technology", None), "CRWD": ("technology", None),
        "CSCO": ("technology", None), "ORCL": ("technology", None),
        "CRM": ("technology", None), "IBM": ("technology", None),
        "NOW": ("technology", None), "ACN": ("technology", None),
        "PLTR": ("technology", None), "DELL": ("technology", None),
        # Communication
        "AMZN": ("consumer_cyclical", None), "META": ("communication_services", None),
        "GOOGL": ("communication_services", None), "GOOG": ("communication_services", None),
        "NFLX": ("communication_services", None), "TMUS": ("communication_services", None),
        "CMCSA": ("communication_services", None), "DIS": ("communication_services", None),
        "VZ": ("communication_services", None), "T": ("communication_services", None),
        # Consumer
        "TSLA": ("consumer_cyclical", None), "COST": ("consumer_defensive", None),
        "BKNG": ("consumer_cyclical", None), "MDLZ": ("consumer_defensive", None),
        "MAR": ("consumer_cyclical", None), "HD": ("consumer_cyclical", None),
        "MCD": ("consumer_cyclical", None), "NKE": ("consumer_cyclical", None),
        "SBUX": ("consumer_cyclical", None), "LOW": ("consumer_cyclical", None),
        "TJX": ("consumer_cyclical", None), "WMT": ("consumer_defensive", None),
        "PG": ("consumer_defensive", None), "KO": ("consumer_defensive", None),
        "PEP": ("consumer_defensive", None), "PM": ("consumer_defensive", None),
        "MO": ("consumer_defensive", None), "CL": ("consumer_defensive", None),
        # Healthcare
        "HON": ("industrials", None), "ISRG": ("healthcare", None),
        "VRTX": ("healthcare", None), "REGN": ("healthcare", None),
        "LLY": ("healthcare", None), "UNH": ("healthcare", None),
        "JNJ": ("healthcare", None), "ABBV": ("healthcare", None),
        "MRK": ("healthcare", None), "TMO": ("healthcare", None),
        "ABT": ("healthcare", None), "DHR": ("healthcare", None),
        "PFE": ("healthcare", None), "AMGN": ("healthcare", None),
        "BMY": ("healthcare", None),
        # Financials
        "BRK.B": ("financial_services", None), "JPM": ("financial_services", None),
        "V": ("financial_services", None), "MA": ("financial_services", None),
        "BAC": ("financial_services", None), "WFC": ("financial_services", None),
        "MS": ("financial_services", None), "GS": ("financial_services", None),
        "BLK": ("financial_services", None), "SPGI": ("financial_services", None),
        "AXP": ("financial_services", None), "C": ("financial_services", None),
        "CB": ("financial_services", None), "MMC": ("financial_services", None),
        # Industrials
        "GE": ("industrials", None), "CAT": ("industrials", None),
        "UNP": ("industrials", None), "BA": ("industrials", None),
        "RTX": ("industrials", None), "LMT": ("industrials", None),
        "DE": ("industrials", None), "ETN": ("industrials", None),
        "UPS": ("industrials", None), "ADP": ("industrials", None),
        "WM": ("industrials", None),
        # Energy
        "XOM": ("energy", None), "CVX": ("energy", None),
        "COP": ("energy", None), "EOG": ("energy", None),
        "SLB": ("energy", None),
        # Utilities
        "NEE": ("utilities", None), "SO": ("utilities", None),
        "DUK": ("utilities", None), "CEG": ("utilities", None),
        # Materials & Real Estate
        "LIN": ("basic_materials", None), "APD": ("basic_materials", None),
        "SHW": ("basic_materials", None), "FCX": ("basic_materials", None),
        "PLD": ("real_estate", None), "AMT": ("real_estate", None),
        "EQIX": ("real_estate", None), "CCI": ("real_estate", None),
    }

    tot_w = sum(h.get("weight", 0.0) for h in holdings)
    if tot_w <= 0:
        return {}

    for h in holdings:
        sym = h.get("ticker", "").upper()
        w = h.get("weight", 0.0)
        mapped = _SECTOR_MAP.get(sym)
        if mapped:
            main_sec, sub_sec = mapped
            if main_sec in sector_weights:
                sector_weights[main_sec] += w
            if sub_sec == "semiconductor":
                sector_weights["semiconductor"] += w
        elif sym in _SEMICONDUCTOR_TICKERS:
            sector_weights["technology"] += w
            sector_weights["semiconductor"] += w
        else:
            sector_weights["technology"] += w * 0.5
            sector_weights["industrials"] += w * 0.5

    # Normalize sectors to sum cleanly
    return {k: round(v, 4) for k, v in sector_weights.items() if v > 0.001}


def _get_holding_fundamentals(symbol: str) -> dict[str, float | None]:
    """Fetch trailing P/E, forward P/E, and earnings growth for a holding."""
    try:
        inf = yf.Ticker(normalize_symbol(symbol)).info or {}
        tr_pe = inf.get("trailingPE")
        fw_pe = inf.get("forwardPE")
        growth = inf.get("earningsGrowth")
        cap = inf.get("marketCap")
        return {
            "trailing_pe": float(tr_pe) if tr_pe and math.isfinite(float(tr_pe)) and float(tr_pe) > 0 else None,
            "forward_pe": float(fw_pe) if fw_pe and math.isfinite(float(fw_pe)) and float(fw_pe) > 0 else None,
            "earnings_growth": float(growth) if growth and math.isfinite(float(growth)) else None,
            "market_cap": float(cap) if cap and math.isfinite(float(cap)) and float(cap) > 0 else None,
        }
    except Exception:
        return {"trailing_pe": None, "forward_pe": None, "earnings_growth": None, "market_cap": None}


def _get_10y_treasury_yield(as_of_date: str) -> float | None:
    """Fetch 10-Year Treasury Yield (DGS10) from FRED as of as_of_date."""
    try:
        from tradingagents.dataflows.vendors.fred import _fred_today, _request
        pit = min(as_of_date, _fred_today())
        obs = _request("series/observations", {
            "series_id": "DGS10",
            "observation_start": (pd.Timestamp(as_of_date) - pd.Timedelta(days=20)).strftime("%Y-%m-%d"),
            "observation_end": pit,
            "realtime_start": pit,
            "realtime_end": pit,
        })
        rows = [r for r in obs.get("observations", []) if r.get("value") not in (".", None)]
        if rows:
            return float(rows[-1]["value"]) / 100.0
    except Exception as exc:
        logger.debug("Failed to query FRED DGS10: %s", exc)
    return None


def get_etf_fundamentals(ticker: str, as_of_date: str) -> dict[str, Any]:
    """Compute comprehensive ETF fundamental analysis with harmonic valuation and data validation."""
    t_obj = yf.Ticker(normalize_symbol(ticker))
    t_info = t_obj.info or {}

    cfg = get_config()
    out_lang = cfg.get("output_language", "zh-CN")

    # 1. Holdings Acquisition with Issuer Specificity and Source Labeling
    all_holdings, data_source_mode, source_warnings = get_etf_holdings_with_source(ticker, as_of_date)
    validation_warnings = list(source_warnings)

    # Cross-ETF Validation: check for identical constituent weights
    cross_warnings = validate_cross_etf_holdings(ticker, all_holdings, as_of_date, output_language=out_lang)
    validation_warnings.extend(cross_warnings)

    # Ensure all holdings have ticker and positive weight, sorted descending
    all_holdings = sorted(
        [h for h in all_holdings if h.get("ticker") and h.get("weight", 0.0) > 0],
        key=lambda x: x["weight"],
        reverse=True,
    )

    # 2. Coverage threshold: at least 80% cumulative holding weight
    covered_holdings = []
    cum_w = 0.0
    for h in all_holdings:
        covered_holdings.append(h)
        cum_w += h["weight"]
        if cum_w >= 0.80 and len(covered_holdings) >= 10:
            break

    raw_covered_weight = cum_w
    top10 = all_holdings[:10]
    top10_weight_sum = sum(h.get("weight", 0.0) for h in top10)

    # 3. Enrich fundamentals and validate top 10 market cap ratio
    historical = is_historical(as_of_date)
    enhanced_top10 = []
    for h in top10:
        if historical:
            # Never enrich historical top-10 market-cap validation with live Yahoo .info.
            f_data = {}
        else:
            sym = h.get("ticker", "")
            f_data = _get_holding_fundamentals(sym)
        merged = {**h, **f_data}
        if not merged.get("market_cap") and h.get("market_cap"):
            merged["market_cap"] = h["market_cap"]
        enhanced_top10.append(merged)

    has_pit_caps = sum(1 for h in enhanced_top10 if (h.get("market_cap") or 0) > 0) >= 7
    if not historical or has_pit_caps:
        top10_warnings = validate_top_holdings_market_cap_ratio(enhanced_top10, output_language=out_lang)
        validation_warnings.extend(top10_warnings)

    # 4. Harmonic Mean Valuation across Covered Constituents (Coverage >= 80%)
    weighted_tr_ey = 0.0
    weighted_fw_ey = 0.0
    unprofitable_tr_weight = 0.0
    unprofitable_fw_weight = 0.0

    for h in covered_holdings:
        raw_w = h.get("weight", 0.0)
        norm_w = raw_w / raw_covered_weight if raw_covered_weight > 0 else 0.0
        sym = h.get("ticker", "")
        f_data = _get_holding_fundamentals(sym)
        tr = f_data["trailing_pe"]
        fw = f_data["forward_pe"]

        # Trailing earnings yield: 1/PE if PE > 0 else 0 (loss-making treated as 0 yield)
        if tr is not None and tr > 0:
            weighted_tr_ey += norm_w * (1.0 / tr)
        else:
            unprofitable_tr_weight += raw_w

        # Forward earnings yield: 1/forward_PE if forward_PE > 0 else 0
        if fw is not None and fw > 0:
            weighted_fw_ey += norm_w * (1.0 / fw)
        else:
            unprofitable_fw_weight += raw_w

    # Harmonic mean Index P/E = 1 / weighted earnings yield
    # Without constituent earnings data these stay None (rendered as unavailable)
    index_tr_pe = (1.0 / weighted_tr_ey) if weighted_tr_ey > 0 else None
    index_fw_pe = (1.0 / weighted_fw_ey) if weighted_fw_ey > 0 else None
    forward_earnings_yield = weighted_fw_ey if weighted_fw_ey > 0 else None

    # Aggregate earnings growth = sum(w * E_next) / sum(w * E_now) - 1
    index_earnings_growth = (
        (weighted_fw_ey / weighted_tr_ey) - 1.0 if weighted_tr_ey > 0 and weighted_fw_ey > 0 else None
    )

    # 5. Full-portfolio Sector Breakdown
    sector_weights = _classify_sector_all_holdings(all_holdings)

    # 6. Historical valuation percentiles: suppress unless identical harmonic methodology series is available
    pe_percentile = None
    pe_history_note = "暂缺同口径（加权盈利收益率倒数法）10 年历史时序数据，不予输出分位"

    # 7. Equity Risk Premium (ERP)
    dgs10 = _get_10y_treasury_yield(as_of_date)
    erp = forward_earnings_yield - dgs10 if forward_earnings_yield is not None and dgs10 is not None else None

    # 8. Expense Ratio & Fund Assets (Normalized: % values > 0.05 divided by 100)
    raw_exp = t_info.get("netExpenseRatio") or t_info.get("annualReportExpenseRatio")
    if raw_exp is None or not math.isfinite(float(raw_exp)) or float(raw_exp) <= 0:
        expense_ratio = None
    else:
        raw_val = float(raw_exp)
        # e.g., 0.0945 means 0.0945%, 0.20 means 0.20%
        expense_ratio = raw_val / 100.0 if raw_val > 0.05 else raw_val

    # Anomaly check: if expense ratio > 1.0% (0.01), flag as anomaly
    if expense_ratio is not None and expense_ratio > 0.01:
        validation_warnings.append(
            f"[费用率异常标记]: 管理费用率 ({expense_ratio:.2%}) 超过 1.0%，属于高费率或数据口径异常，请注意校验"
        )

    raw_assets = t_info.get("totalAssets")
    total_assets_m = float(raw_assets) if raw_assets and math.isfinite(float(raw_assets)) and float(raw_assets) > 0 else None

    return {
        "ticker": ticker.upper(),
        "as_of_date": as_of_date,
        "data_source_mode": data_source_mode,
        "top10_holdings": enhanced_top10,
        "top10_total_weight": top10_weight_sum,
        "covered_weight": raw_covered_weight,
        "covered_count": len(covered_holdings),
        "unprofitable_tr_weight": unprofitable_tr_weight,
        "unprofitable_fw_weight": unprofitable_fw_weight,
        "validation_warnings": validation_warnings,
        "sector_breakdown": sector_weights,
        "trailing_pe": index_tr_pe,
        "forward_pe": index_fw_pe,
        "pe_percentile_10y": pe_percentile,
        "pe_history_note": pe_history_note,
        "weighted_earnings_growth": index_earnings_growth,
        "forward_earnings_yield": forward_earnings_yield,
        "dgs10_treasury_yield": dgs10,
        "equity_risk_premium": erp,
        "expense_ratio": expense_ratio,
        "total_net_assets": total_assets_m,
    }


def render_etf_fundamentals(report_data: dict[str, Any], output_language: str = "zh-CN") -> str:
    """Format ETF fundamental metrics into a clean markdown document with localization."""
    is_en = str(output_language).lower().startswith("en")
    t = report_data["ticker"]
    as_of = report_data["as_of_date"]
    tr_pe = report_data["trailing_pe"]
    fw_pe = report_data["forward_pe"]
    growth = report_data["weighted_earnings_growth"]
    fw_yield = report_data["forward_earnings_yield"]
    dgs10 = report_data["dgs10_treasury_yield"]
    erp = report_data["equity_risk_premium"]
    exp_ratio = report_data["expense_ratio"]
    top10_tot = report_data["top10_total_weight"]
    cov_w = report_data.get("covered_weight", 0.80)
    cov_cnt = report_data.get("covered_count", 35)
    unprof_fw = report_data.get("unprofitable_fw_weight", 0.0)
    warnings = report_data.get("validation_warnings", [])

    na = "N/A" if is_en else "不可用"

    def _fmt(value, spec, suffix=""):
        return f"{value:{spec}}{suffix}" if value is not None else na

    tr_s, fw_s = _fmt(tr_pe, ".2f", "x"), _fmt(fw_pe, ".2f", "x")
    growth_s, fw_yield_s = _fmt(growth, "+.2%"), _fmt(fw_yield, ".2%")
    dgs10_s, erp_s, exp_s = _fmt(dgs10, ".2%"), _fmt(erp, "+.2%"), _fmt(exp_ratio, ".2%")

    if is_en:
        lines = [
            f"### {t} ETF Fundamental & Holdings In-Depth Report (as of {as_of})",
            f"- **Data Source & Date**: {report_data['data_source_mode']}",
            f"- **Management Expense Ratio**: {exp_s}",
            f"- **Top 10 Holdings Weight**: {top10_tot:.2%}",
            f"- **Valuation Coverage**: {cov_w:.2%} of fund weight ({cov_cnt} constituents, renormalized)",
            f"- **Unprofitable/Zero-Earnings Weight (Forward)**: {unprof_fw:.2%} (earnings yield treated as 0.0)",
        ]
        if warnings:
            lines.append("- **Holdings Data Validation**: " + "; ".join(warnings))
        lines.extend([
            "",
            "#### I. Index Valuation, Earnings Growth & Equity Risk Premium (Harmonic Mean)",
            "| Metric | Value | Methodology / Description |",
            "|:---|---:|:---|",
            f"| Weighted Trailing P/E | {tr_s} | 1 / Σ(w_i × E_i/P_i) harmonic mean over {cov_w:.1%} coverage |",
            f"| Weighted Forward P/E | {fw_s} | Corresponding Forward Earnings Yield: **{fw_yield_s}** |",
            f"| Historical Valuation Percentile | N/A | {report_data['pe_history_note']} |",
            f"| Weighted Earnings Growth | {growth_s} | Σw×E_next / Σw×E_now aggregate corporate earnings growth |",
            f"| 10-Year US Treasury Yield (FRED DGS10) | {dgs10_s} | Risk-free benchmark rate |",
            f"| **Equity Risk Premium (ERP)** | **{erp_s}** | Forward Earnings Yield − 10Y Treasury Yield ({fw_yield_s} − {dgs10_s}) |",
            "",
            "#### II. Top 10 Holdings & Constituent Valuations",
            "| Rank | Ticker | Company Name | Weight | Trailing P/E | Forward P/E | Earnings Growth |",
            "|---:|:---|:---|---:|---:|---:|---:|",
        ])
    else:
        lines = [
            f"### {t} ETF 基本面与持仓深度分析报告 (截至 {as_of})",
            f"- **持仓数据来源与日期**: {report_data['data_source_mode']}",
            f"- **管理费用率 (Expense Ratio)**: {exp_s}",
            f"- **前十大持仓集中度 (Top 10 Weight)**: {top10_tot:.2%}",
            f"- **估值覆盖权重**: {cov_w:.2%} (覆盖前 {cov_cnt} 只成分股，权重按比例归一化)",
            f"- **亏损/零盈利成分股权重**: {unprof_fw:.2%} (按盈利收益率 0 处理)",
        ]
        if warnings:
            lines.append("- **持仓数据校验警示**: " + "; ".join(warnings))
        lines.extend([
            "",
            "#### 一、 指数估值、盈利增长与股权风险溢价 (调和平均倒数加权)",
            "| 指标项 | 数值 | 计算口径 / 历史分位说明 |",
            "|:---|---:|:---|",
            f"| 加权 Trailing P/E | {tr_s} | 覆盖权重 {cov_w:.1%}，盈利收益率倒数加权 1 / Σ(w_i × E_i/P_i) |",
            f"| 加权 Forward P/E | {fw_s} | 对应远期盈利收益率 (Earnings Yield) 为 **{fw_yield_s}** |",
            f"| 10 年历史估值分位 | 暂不输出 | {report_data['pe_history_note']} |",
            f"| 持仓加权预期盈利增速 | {growth_s} | Σw×E_next / Σw×E_now 总盈利聚合增长 |",
            f"| 10 年期美国国债收益率 (FRED DGS10) | {dgs10_s} | 无风险基准参照利率 |",
            f"| **股权风险溢价 (ERP)** | **{erp_s}** | Forward 盈利收益率 − 10 年期国债收益率 ({fw_yield_s} − {dgs10_s}) |",
            "",
            "#### 二、 前十大成分股持仓与个股估值分布 (Top 10 Holdings)",
            "| 排名 | 代码 (Ticker) | 公司名称 | 持仓权重 | Trailing P/E | Forward P/E | 预期盈利增速 |",
            "|---:|:---|:---|---:|---:|---:|---:|",
        ])

    for rank, h in enumerate(report_data["top10_holdings"], 1):
        tr_str = f"{h['trailing_pe']:.1f}x" if h.get("trailing_pe") else "N/A"
        fw_str = f"{h['forward_pe']:.1f}x" if h.get("forward_pe") else "N/A"
        gw_str = f"{h['earnings_growth']:+.1%}" if h.get("earnings_growth") is not None else "N/A"
        lines.append(
            f"| {rank} | **{h['ticker']}** | {h['name']} | {h['weight']:.2%} | {tr_str} | {fw_str} | {gw_str} |"
        )

    sec_hdr = "#### III. Full Portfolio Sector Breakdown" if is_en else "#### 三、 全持仓行业板块分布 (Full Sector Allocation)"
    col_name = "Sector" if is_en else "行业板块 (Sector)"
    col_alloc = "Allocation" if is_en else "配置占比"
    lines.extend([
        "",
        sec_hdr,
        f"| {col_name} | {col_alloc} |",
        "|:---|---:|",
    ])
    if not report_data.get("sector_breakdown"):
        lines.append(f"| {na} | {na} |")
    for sec, wt in sorted(report_data.get("sector_breakdown", {}).items(), key=lambda x: x[1], reverse=True):
        sec_name = sec.replace("_", " ").title()
        if not is_en:
            if sec == "semiconductor":
                sec_name = "半导体与半导体设备 (Semiconductor, 全持仓加总)"
            elif sec == "technology":
                sec_name = "信息技术 (Technology)"
            elif sec == "communication_services":
                sec_name = "通信服务 (Communication Services)"
            elif sec == "consumer_cyclical":
                sec_name = "非必需消费品 (Consumer Cyclical)"
            elif sec == "consumer_defensive":
                sec_name = "必需消费品 (Consumer Defensive)"
            elif sec == "healthcare":
                sec_name = "医疗健康 (Healthcare)"
            elif sec == "industrials":
                sec_name = "工业 (Industrials)"
        lines.append(f"| {sec_name} | {wt:.2%} |")

    return "\n".join(lines)

