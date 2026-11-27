import contextlib
from typing import Annotated

import yfinance as yf

from tradingagents.dataflows.date_window import (
    get_current_date,
    withhold_live_profile,
    withhold_undated_statements,
    withhold_undisclosed_trades,
)
from tradingagents.dataflows.errors import VendorUnavailableError
from tradingagents.dataflows.net import vendor_reachable
from tradingagents.dataflows.reconciliation import filter_insider_records
from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.dataflows.vendors.yahoo.common import (
    YAHOO_HOST,
    raise_for_empty,
    yf_retry,
)

# Quote currencies Yahoo gives in a minor unit, and the main unit of each.
_MAIN_UNIT = {"GBp": "GBP", "GBX": "GBP", "ZAc": "ZAR", "ILA": "ILS"}


def compute_point_in_time_valuation_block(ticker: str, as_of_date: str, price: float | None = None) -> str:
    """Compute point-in-time valuation metrics (P/E, Market Cap) when live profile is withheld."""
    if not price:
        from tradingagents.dataflows.portfolio_valuation import latest_price
        try:
            quote = latest_price(ticker, as_of_date)
            price = float(quote.get("price"))
        except Exception:
            pass
    if not price or price <= 0:
        return ""

    from tradingagents.dataflows.vendors.sec_filings import get_latest_earnings_release
    doc = ""
    with contextlib.suppress(Exception):
        doc = get_latest_earnings_release(ticker, as_of_date)

    if not doc:
        return ""

    import re
    gaap_all = re.findall(r"(?<!Non-)GAAP\s+net\s+income[^\n]*?\$?([0-9]+\.[0-9]+)\s+per\s+diluted\s+share", doc, re.I)
    ng_all = re.findall(r"Non-GAAP\s+net\s+income[^\n]*?\$?([0-9]+\.[0-9]+)\s+per\s+diluted\s+share", doc, re.I)

    gaap_ttm = float(gaap_all[-1]) if gaap_all else None
    ng_ttm = float(ng_all[-1]) if ng_all else None

    shares = None
    m_shares = re.search(r"weighted-average\s+common\s+shares\s+outstanding\s*-\s*Diluted\s*\|\s*([0-9,]+)", doc, re.I)
    if m_shares:
        with contextlib.suppress(ValueError):
            shares = float(m_shares.group(1).replace(",", "")) * 1e6
    if not shares:
        m_sh2 = re.search(r"approximately\s+([0-9.]+)\s+billion\s+diluted\s+shares", doc, re.I)
        if m_sh2:
            shares = float(m_sh2.group(1)) * 1e9

    if not gaap_ttm and not ng_ttm:
        return ""

    lines = [
        "",
        "## Point-in-Time Valuation Metrics (Calculated by Code)",
        f"- **Methodology**: Vendor live profile multiples are withheld for historical date {as_of_date} to prevent lookahead leakage. Point-in-time valuation is calculated directly from verified as-of close price (${price:.2f}) and SEC filed financial statements.",
        f"- **As-of Close Price**: ${price:.2f}",
    ]
    if shares:
        mcap = price * shares
        lines.append(f"- **Diluted Shares Outstanding**: {shares:,.0f} ({shares/1e9:.3f}B)")
        lines.append(f"- **Point-in-time Market Capitalization**: ${mcap/1e9:,.2f}B (${mcap/1e12:.3f}T)")

    if gaap_ttm:
        pe_gaap = price / gaap_ttm
        lines.append(f"- **TTM Diluted EPS (GAAP)**: ${gaap_ttm:.2f} | **Point-in-time Trailing P/E (GAAP)**: {pe_gaap:.2f}x (Price ${price:.2f} / EPS ${gaap_ttm:.2f})")

    if ng_ttm:
        pe_ng = price / ng_ttm
        lines.append(f"- **TTM Diluted EPS (Non-GAAP)**: ${ng_ttm:.2f} | **Point-in-time Trailing P/E (Non-GAAP)**: {pe_ng:.2f}x (Price ${price:.2f} / EPS ${ng_ttm:.2f})")

    return "\n".join(lines)


def get_fundamentals(
    ticker: Annotated[str, "ticker symbol of the company"],
    as_of_date: Annotated[str, "analysis date in YYYY-MM-DD format"] = None
):
    """Get company fundamentals overview from yfinance.

    ``Ticker.info`` is a present-day snapshot with no historical vintage, so a
    past ``as_of_date`` withholds it through the shared point-in-time guard
    (``date_window.withhold_live_profile``, #1300).
    """
    canonical = normalize_symbol(ticker)

    # Guard before the request: the response would only be discarded, and the
    # answer does not depend on it.
    withheld = withhold_live_profile(as_of_date, canonical)
    if withheld:
        pit_block = compute_point_in_time_valuation_block(canonical, as_of_date)
        if pit_block:
            return withheld + "\n\n" + pit_block
        return withheld

    info = yf_retry(lambda: yf.Ticker(canonical).info)
    if not info:
        raise_for_empty(ticker, canonical, "fundamentals")

    # Yahoo gives these two in percent (dividendYield 0.41 is 0.41%; debtToEquity
    # 78.4 is 78.4%, a ratio of 0.78) but the margins and returns as fractions,
    # so each carries its unit.
    dividend_yield, debt_to_equity = info.get("dividendYield"), info.get("debtToEquity")
    # Money figures come in three currencies (#1456): price levels in the quote
    # currency, which can be a minor unit (London in pence, GBp); market cap and
    # per-share figures in that currency's main unit (GBP), as Yahoo's own P/E
    # and P/B are computed against them; income figures in the currency the
    # company reports in (an ADR quotes in USD, reports in TWD), or bare when
    # Yahoo does not say which.
    quote = info.get("currency")
    main = _MAIN_UNIT.get(quote, quote)
    reported = info.get("financialCurrency")

    def money(key, currency):
        value = info.get(key)
        return None if value is None else f"{value} {currency}" if currency else value

    fields = [
        ("Name", info.get("longName")),
        ("Sector", info.get("sector")),
        ("Industry", info.get("industry")),
        ("Market Cap", money("marketCap", main)),
        ("PE Ratio (TTM)", info.get("trailingPE")),
        ("Forward PE", info.get("forwardPE")),
        ("PEG Ratio", info.get("pegRatio")),
        ("Price to Book", info.get("priceToBook")),
        ("EPS (TTM)", money("trailingEps", main)),
        ("Forward EPS (+1y Next Year consensus avg)", money("forwardEps", main)),
        ("Dividend Yield", None if dividend_yield is None else f"{dividend_yield}%"),
        ("Beta", info.get("beta")),
        ("52 Week High", money("fiftyTwoWeekHigh", quote)),
        ("52 Week Low", money("fiftyTwoWeekLow", quote)),
        ("50 Day Average", money("fiftyDayAverage", quote)),
        ("200 Day Average", money("twoHundredDayAverage", quote)),
        ("Revenue (TTM)", money("totalRevenue", reported)),
        ("Gross Profit", money("grossProfits", reported)),
        ("EBITDA", money("ebitda", reported)),
        ("Net Income", money("netIncomeToCommon", reported)),
        ("Profit Margin", info.get("profitMargins")),
        ("Operating Margin", info.get("operatingMargins")),
        ("Return on Equity", info.get("returnOnEquity")),
        ("Return on Assets", info.get("returnOnAssets")),
        ("Debt to Equity", None if debt_to_equity is None
         else f"{debt_to_equity}% ({debt_to_equity / 100:.2f}x)"),
        ("Current Ratio", info.get("currentRatio")),
        ("Book Value", money("bookValue", main)),
        ("Free Cash Flow", money("freeCashflow", reported)),
    ]

    lines = [f"{label}: {v}" for label, v in fields if v is not None]

    # yfinance returns a stub dict (e.g. {"trailingPegRatio": None}) for
    # unknown symbols, so `info` is truthy but every field is empty. Treat
    # "no usable fields" as no data rather than emitting a bare header the
    # agent might fabricate around.
    if not lines:
        raise_for_empty(ticker, canonical, "fundamental fields")

    estimates_section = ""
    consensus_summary_lines = []
    try:
        ee = yf_retry(lambda: yf.Ticker(canonical).earnings_estimate)
        if ee is not None and not ee.empty:
            if "0q" in ee.index:
                val = ee.loc["0q", "avg"]
                if val is not None and not (hasattr(val, "isna") and val.isna()):
                    consensus_summary_lines.append(f"Consensus EPS (0q Current Quarter consensus avg): {val:.4f} USD")
            if "+1q" in ee.index:
                val = ee.loc["+1q", "avg"]
                if val is not None and not (hasattr(val, "isna") and val.isna()):
                    consensus_summary_lines.append(f"Consensus EPS (+1q Next Quarter consensus avg): {val:.4f} USD")
            estimates_section += "\n\n## Consensus EPS Estimates by Period (Yahoo earnings_estimate)\n"
            estimates_section += "# Period tags: 0q = Current Quarter, +1q = Next Quarter, 0y = Current Year, +1y = Next Year\n"
            estimates_section += ee.to_string()
    except Exception:
        pass

    try:
        re_est = yf_retry(lambda: yf.Ticker(canonical).revenue_estimate)
        if re_est is not None and not re_est.empty:
            if "0q" in re_est.index:
                val = re_est.loc["0q", "avg"]
                if val is not None and not (hasattr(val, "isna") and val.isna()):
                    consensus_summary_lines.append(f"Consensus Revenue (0q Current Quarter consensus avg): {val:,.0f} USD")
            if "+1q" in re_est.index:
                val = re_est.loc["+1q", "avg"]
                if val is not None and not (hasattr(val, "isna") and val.isna()):
                    consensus_summary_lines.append(f"Consensus Revenue (+1q Next Quarter consensus avg): {val:,.0f} USD")
            estimates_section += "\n\n## Consensus Revenue Estimates by Period (Yahoo revenue_estimate)\n"
            estimates_section += "# Period tags: 0q = Current Quarter, +1q = Next Quarter, 0y = Current Year, +1y = Next Year\n"
            estimates_section += re_est.to_string()
    except Exception:
        pass

    try:
        et = yf_retry(lambda: yf.Ticker(canonical).eps_trend)
        if et is not None and not et.empty:
            estimates_section += "\n\n## EPS Revision Trend by Period (Yahoo eps_trend)\n"
            estimates_section += "# Period tags: 0q = Current Quarter, +1q = Next Quarter, 0y = Current Year, +1y = Next Year\n"
            estimates_section += et.to_string()
    except Exception:
        pass

    segment_comp = get_segment_actual_vs_consensus(canonical)
    if segment_comp:
        estimates_section += "\n\n" + segment_comp

    all_lines = lines + consensus_summary_lines
    return f"# Company Fundamentals for {canonical}\n\n" + "\n".join(all_lines) + estimates_section


def validate_quarter_alignment(actual_quarter_end: str, expected_quarter_end: str) -> None:
    """Validate that actual and expected quarter end dates strictly match.
    If mismatched, stops the flow and raises ValueError.
    """
    if actual_quarter_end != expected_quarter_end:
        raise ValueError(
            f"Period mismatch: quarter end date '{actual_quarter_end}' does not match "
            f"expected '{expected_quarter_end}'. Flow halted to prevent comparing mismatched periods."
        )


def get_segment_actual_vs_consensus(ticker: str, as_of_date: str | None = None) -> str | None:
    """Segment-level actual vs pre-release consensus is not implemented.

    Returning ``None`` keeps callers honest: no segment breakdown is appended
    unless it can be computed from data fetched at run time.
    """
    return None


def _statement(ticker, freq, as_of_date, title, quarterly_attr, annual_attr) -> str:
    """One financial statement as CSV, for a run dated today."""
    canonical = normalize_symbol(ticker)
    withheld = withhold_undated_statements(as_of_date, canonical, title)
    if withheld:
        return withheld
    what = title.lower()
    attr = quarterly_attr if freq.lower() == "quarterly" else annual_attr
    data = yf_retry(lambda: getattr(yf.Ticker(canonical), attr))
    if data is None or data.empty:
        raise_for_empty(ticker, canonical, f"{what} data")
    return f"# {title} data for {canonical} ({freq})\n" + data.to_csv()


def get_balance_sheet(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency of data: 'annual' or 'quarterly'"] = "quarterly",
    as_of_date: Annotated[str, "current date in YYYY-MM-DD format"] = None
):
    """Get balance sheet data from yfinance."""
    return _statement(ticker, freq, as_of_date, "Balance Sheet", "quarterly_balance_sheet", "balance_sheet")


def get_cashflow(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency of data: 'annual' or 'quarterly'"] = "quarterly",
    as_of_date: Annotated[str, "current date in YYYY-MM-DD format"] = None
):
    """Get cash flow data from yfinance."""
    return _statement(ticker, freq, as_of_date, "Cash Flow", "quarterly_cashflow", "cashflow")


def get_income_statement(
    ticker: Annotated[str, "ticker symbol of the company"],
    freq: Annotated[str, "frequency of data: 'annual' or 'quarterly'"] = "quarterly",
    as_of_date: Annotated[str, "current date in YYYY-MM-DD format"] = None
):
    """Get income statement data from yfinance."""
    return _statement(ticker, freq, as_of_date, "Income Statement", "quarterly_income_stmt", "income_stmt")


def get_insider_transactions(
    ticker: Annotated[str, "ticker symbol of the company"],
    as_of_date: Annotated[str | None, "analysis date, yyyy-mm-dd"] = None,
):
    """Get insider transactions data from yfinance, for a run dated today."""
    canonical = normalize_symbol(ticker)
    withheld = withhold_undisclosed_trades(as_of_date, canonical)
    if withheld:
        return withheld
    data = yf_retry(lambda: yf.Ticker(canonical).insider_transactions)

    # Empty is normal here (many valid symbols have no insider filings),
    # so report it plainly rather than treating the symbol as invalid.
    if data is None or data.empty:
        if not vendor_reachable(YAHOO_HOST):
            raise VendorUnavailableError("Yahoo Finance is unreachable; insider filings were not retrieved")
        return f"No insider transactions reported for symbol '{canonical}'"

    records = []
    for index, row in data.iterrows():
        record = row.to_dict()
        record["transaction_date"] = str(record.get("Start Date", index))[:10]
        records.append(record)
    records, removed = filter_insider_records(records, as_of_date or get_current_date(), ticker=canonical)
    anomaly_records = [r for r in records if r.get("status") == "PRICE_ANOMALY"]
    anomaly_count = len(anomaly_records)
    sample_lines = []
    if anomaly_records:
        sample_lines.append(f"# Sample PRICE_ANOMALY records (showing 1-{min(3, anomaly_count)} of {anomaly_count} excluded):")
        for i, s in enumerate(anomaly_records[:3], 1):
            detail = s.get("anomaly_detail", "")
            sample_lines.append(f"#   Sample {i}: date={s.get('transaction_date')}, price={s.get('Price')}, shares={s.get('Shares')}; detail: {detail}")
    sample_text = "\n".join(sample_lines) + "\n" if sample_lines else ""
    import pandas as pd
    filtered = pd.DataFrame(records)
    return (f"# Insider Transactions data for {canonical}\n"
            f"# Removed future/invalid records: {removed}\n"
            f"# PRICE_ANOMALY records (excluded from transaction aggregates): {anomaly_count}\n"
            f"{sample_text}" + filtered.to_csv())


def get_company_profile(ticker: str) -> dict:
    """Yahoo's current profile for ``ticker``: name, sector, industry and the like."""
    return yf_retry(lambda: yf.Ticker(normalize_symbol(ticker)).info) or {}
