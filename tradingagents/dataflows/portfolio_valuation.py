"""One dated portfolio valuation shared by every agent and order calculation."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any

import yfinance as yf

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.date_window import is_historical
from tradingagents.dataflows.session_cutoff import (
    as_utc,
    is_supported_xnys_instrument,
    resolve_xnys_cutoff,
    utc_now,
)
from tradingagents.dataflows.symbols import normalize_symbol
from tradingagents.dataflows.vendors.yahoo.fundamentals import get_company_profile
from tradingagents.dataflows.vendors.yahoo.ohlcv import (
    YAHOO_UNADJUSTED_CLOSE,
    _normalize_dates,
    completed_daily_rows,
    download_daily_bars,
)


def latest_price(ticker: str, as_of_date: str, *, now_utc: datetime | None = None) -> dict:
    import pandas as pd

    from tradingagents.dataflows.reference_price import get_reference_price

    # 1. The run's single reference price: last fully completed session close.
    #    An intraday print never enters valuation, and is never labelled a close.
    try:
        options = {"now_utc": now_utc} if now_utc is not None else {}
        reference = get_reference_price(ticker, as_of_date, **options)
        if reference.price is not None and reference.price_date:
            currency = "USD"
            try:
                comp = yf.Ticker(normalize_symbol(ticker))
                currency = (comp.history_metadata or {}).get("currency") or "USD"
            except Exception:
                pass
            return {
                "price": float(reference.price),
                "price_date": reference.price_date,
                "source": reference.source,
                "currency": currency,
                "degraded": reference.degraded,
                "degradation_note": reference.degradation_note,
                "session_status": reference.session_status,
            }
    except Exception:
        pass

    # 2. Fallback to direct yfinance ticker history
    moment = as_utc(now_utc) if now_utc is not None else utc_now()
    supported, _ = is_supported_xnys_instrument(ticker)
    decision = resolve_xnys_cutoff(as_of_date, moment) if supported else None
    cutoff = pd.Timestamp(decision.expected_completed_session if decision else as_of_date)
    end = min(cutoff.date(), moment.date()) + timedelta(days=1)
    company = yf.Ticker(normalize_symbol(ticker))
    frame, started = download_daily_bars(
        company, (cutoff - pd.Timedelta(days=14)).date().isoformat(), end.isoformat(),
        auto_adjust=False,
    )
    if frame is None or not {"Date", "Close"} <= set(frame):
        raise ValueError(f"no dated close for {ticker}")
    frame["Date"] = _normalize_dates(frame["Date"])
    metadata = company.history_metadata or {}
    currency = metadata.get("currency") or "USD"
    if decision is not None:
        frame = completed_daily_rows(frame, decision, started)
    elif metadata.get("exchangeTimezoneName"):
        now = pd.Timestamp(moment).tz_convert(metadata["exchangeTimezoneName"])
        if now.hour < 17:
            frame = frame[frame["Date"].dt.date < now.date()]
    series = pd.to_numeric(frame.set_index("Date")["Close"], errors="coerce")
    series = series[(series.index <= cutoff) & (series > 0) & series.map(math.isfinite)].sort_index()
    if series.empty or (cutoff - series.index[-1]).days > 7:
        raise ValueError(f"no recent close on/before {as_of_date} for {ticker}")
    quote = {
        "price": float(series.iloc[-1]),
        "price_date": series.index[-1].date().isoformat(),
        "source": f"{YAHOO_UNADJUSTED_CLOSE} (portfolio fallback)",
        "currency": currency,
    }
    if decision is not None:
        note = decision.degradation_reason
        if quote["price_date"] < decision.expected_completed_session:
            older_close = f"Using the earlier {quote['price_date']} close; {decision.expected_completed_session} unavailable."
            note = f"{note} {older_close}" if note else older_close
        quote.update(degraded=note is not None, degradation_note=note, session_status=decision.session_state)
    return quote


_BUILTIN_CLASSIFICATIONS = {
    "MU": "semiconductor", "NVDA": "semiconductor", "AVGO": "semiconductor",
    "AMD": "semiconductor", "INTC": "semiconductor", "TSM": "semiconductor",
    "MRVL": "semiconductor", "SNDK": "semiconductor", "CBRS": "semiconductor",
    "QCOM": "semiconductor", "TXN": "semiconductor", "ADI": "semiconductor",
    "LRCX": "semiconductor", "KLAC": "semiconductor", "AMAT": "semiconductor",
    "ASML": "semiconductor", "ARM": "semiconductor",
    "AAPL": "technology", "MSFT": "technology", "GOOGL": "technology",
    "GOOG": "technology", "ORCL": "technology", "AMZN": "technology",
    "BABA": "technology", "META": "technology",
    "QQQ": "index_etf", "SPY": "index_etf", "IVV": "index_etf", "VOO": "index_etf",
    "IWM": "index_etf", "DIA": "index_etf", "QQEW": "index_etf",
    "MCD": "other", "NKE": "other", "SGOV": "other",
}


def holding_classification(ticker: str, as_of_date: str, config: dict) -> tuple[str | None, str]:
    explicit = (config.get("portfolio_classifications") or {}).get(ticker.upper())
    if explicit:
        if explicit not in {"semiconductor", "technology", "index_etf", "other"}:
            raise ValueError(f"unsupported portfolio classification for {ticker}: {explicit}")
        return explicit, "configured classification policy"
    fallback = _BUILTIN_CLASSIFICATIONS.get(ticker.upper())
    if fallback:
        return fallback, "configured classification policy"
    if is_historical(as_of_date):
        return None, "historical classification unavailable"
    try:
        profile = get_company_profile(ticker)
        industry, sector = (
            str(profile.get("industry", "")).lower(),
            str(profile.get("sector", "")).lower(),
        )
        if "semiconductor" in industry:
            return "semiconductor", "Yahoo current company industry"
        if sector:
            return (
                "technology" if sector == "technology" else "other"
            ), "Yahoo current company sector"
    except Exception:
        pass
    return None, "classification unavailable"


def value_portfolio(
    portfolio, as_of_date: str, config: dict, fetch_price=None, *, now_utc: datetime | None = None,
) -> dict:
    options = {"now_utc": now_utc} if fetch_price is None and now_utc is not None else {}
    fetch_price = latest_price if fetch_price is None else fetch_price
    result = {
        "as_of_date": as_of_date,
        "currency": portfolio.currency,
        "cash": portfolio.cash,
        "positions": [],
        "total_assets": None,
        "semiconductor_weight": None,
        "technology_weight": None,
        "notes": [],
    }
    currencies = set()
    unknown_currency = False
    missing = portfolio.cash is None
    if missing:
        result["notes"].append("Cash not provided; total assets and weights unavailable.")
    total = portfolio.cash or 0.0
    for position in portfolio.positions:
        category, category_source = holding_classification(position.ticker, as_of_date, config)
        row = {
            "ticker": position.ticker,
            "quantity": position.quantity,
            "price": None,
            "market_value": None,
            "weight": None,
            "classification": category,
            "classification_source": category_source,
        }
        if position.quantity == 0:
            row["market_value"] = 0.0
        else:
            try:
                quote = fetch_price(position.ticker, as_of_date, **options)
                if quote.get("currency"):
                    currencies.add(quote["currency"])
                else:
                    unknown_currency = True
                if (
                    quote.get("currency")
                    and portfolio.currency
                    and quote["currency"] != portfolio.currency
                ):
                    raise ValueError("quote currency differs from portfolio currency")
                price = float(quote["price"])
                if not math.isfinite(price) or price <= 0 or quote["price_date"] > as_of_date:
                    raise ValueError("invalid or future price")
                row.update(quote, market_value=price * position.quantity)
                if quote.get("degraded") and quote.get("degradation_note"):
                    result["notes"].append(f"{position.ticker}: {quote['degradation_note']}")
                total += row["market_value"]
            except Exception as exc:
                missing = True
                result["notes"].append(
                    f"{position.ticker}: price unavailable ({type(exc).__name__})."
                )
        result["positions"].append(row)
    if len(currencies) > 1:
        missing = True
        result["notes"].append(
            "Mixed quote currencies require FX conversion; total assets withheld."
        )
    if unknown_currency:
        result["notes"].append(
            "Quote currency unavailable for some holdings; verify all amounts use the portfolio currency."
        )
    if not missing and math.isfinite(total) and total > 0:
        result["total_assets"] = total
        for row in result["positions"]:
            row["weight"] = row["market_value"] / total
        classified = all(r["classification"] for r in result["positions"] if r["quantity"])
        if classified:
            result["semiconductor_weight"] = sum(
                r["weight"] for r in result["positions"] if r["classification"] == "semiconductor"
            )
            # Semiconductor exposure is a subset of technology, not added twice.
            result["technology_weight"] = sum(
                r["weight"]
                for r in result["positions"]
                if r["classification"] in {"semiconductor", "technology"}
            )
        else:
            result["notes"].append(
                "Sector concentration incomplete: some holdings lack configured classifications."
            )
    return result


def render_valuation(valuation: dict) -> str:
    def number(value):
        return f"{value:,.4f}" if value is not None else "unavailable"

    def pct(value):
        return f"{value:.2%}" if value is not None else "unavailable"

    lines = [
        f"Portfolio valuation as of {valuation['as_of_date']}",
        f"Total assets: {number(valuation['total_assets'])}; cash: {number(valuation['cash'])}",
        "| Ticker | Shares | Price | Price date | Value | Weight | Classification | Source |",
        "|---|---:|---:|---|---:|---:|---|---|",
    ]
    for row in valuation["positions"]:
        lines.append(
            f"| {row['ticker']} | {row['quantity']:g} | {number(row['price'])} | "
            f"{row.get('price_date', 'unavailable')} | {number(row['market_value'])} | "
            f"{pct(row['weight'])} | {row['classification'] or 'unknown'} | {row.get('source', '')}; {row.get('classification_source', '')} |"
        )
    lines.append(
        f"Holding-level classifications: semiconductor weight {pct(valuation['semiconductor_weight'])}; "
        f"technology weight (includes semiconductors) {pct(valuation['technology_weight'])}. "
        "ETF constituents are counted in look-through figures when available."
    )
    lines.extend(valuation["notes"])
    return "\n".join(lines)


def stock_look_through_exposure(
    valuation: dict, ticker: str, as_of_date: str, *, output_language: str = "zh-CN"
) -> str:
    """Show attributable exposure through held equity ETFs before sizing a stock."""
    from tradingagents.agents.context import is_etf_instrument
    from tradingagents.dataflows.vendors.etf import (
        _holdings_file_date,
        get_etf_holdings_with_source,
    )

    if not valuation.get("total_assets"):
        return ""
    ticker = ticker.upper()
    # Alphabet's listed share classes represent the same company.
    share_classes = {"GOOG", "GOOGL"} if ticker in {"GOOG", "GOOGL"} else {ticker}
    holdings = [row for row in valuation["positions"] if row.get("weight")]
    direct = sum(row["weight"] for row in holdings if row["ticker"].upper() in share_classes)
    is_en = str(output_language).lower().startswith("en")
    lines = []
    indirect = 0.0
    classifications = {**_BUILTIN_CLASSIFICATIONS, **(get_config().get("portfolio_classifications") or {})}
    technology = semiconductor = 0.0
    for row in holdings:
        fund = row["ticker"].upper()
        if fund == "SGOV" or not (
            row.get("classification") == "index_etf" or is_etf_instrument(fund)
        ):
            if row.get("classification") in {"technology", "semiconductor"}:
                technology += row["weight"]
                if row["classification"] == "semiconductor":
                    semiconductor += row["weight"]
            continue
        constituents, source, _ = get_etf_holdings_with_source(fund, as_of_date, point_in_time=True)
        file_date = _holdings_file_date(source, as_of_date)
        if not constituents or (file_date == "unknown" and is_historical(as_of_date)) or (
            file_date != "unknown" and file_date > as_of_date
        ):
            lines.append(f"- {fund}: 底层持仓不可核实。" if not is_en else f"- {fund}: holdings unavailable.")
            continue
        covered = sum(item["weight"] for item in constituents)
        for item in constituents:
            classification = classifications.get(item["ticker"].upper())
            if classification in {"technology", "semiconductor"}:
                contribution = row["weight"] * item["weight"]
                technology += contribution
                if classification == "semiconductor":
                    semiconductor += contribution
        by_class = {
            share: sum(item["weight"] for item in constituents if item["ticker"].upper() == share)
            for share in sorted(share_classes)
        }
        contribution = row["weight"] * sum(by_class.values())
        indirect += contribution
        visible = ", ".join(f"{symbol} {weight:.2%}" for symbol, weight in by_class.items() if weight)
        if not visible:
            visible = "no match in disclosed holdings" if is_en else "可见持仓中未匹配"
        lines.append(
            f"- {fund}: {visible}; portfolio contribution {contribution:.2%}; holding coverage {covered:.1%}; {source}."
            if is_en else f"- {fund}（组合权重 {row['weight']:.2%}）：{visible}，对组合贡献 {contribution:.2%}，"
            f"底层披露覆盖 {covered:.1%}。来源 {source}。"
        )
    if not lines:
        return ""
    one_share = (valuation.get("instrument_price") or 0) / valuation["total_assets"]
    return "\n".join([
        (
            f"{ticker} look-through exposure: direct {direct:.2%}, visible indirect {indirect:.2%}, "
            f"visible total {direct + indirect:.2%}; one additional share adds about {one_share:.2%} of account assets before fees."
            if is_en else f"{ticker} 持仓穿透：直接 {direct:.2%}，可见间接 {indirect:.2%}，"
            f"可见合计 {direct + indirect:.2%}。按参考价多买一股增加约 {one_share:.2%} 的账户敞口，未计费用。"
        ),
        *lines,
        (
            f"Identified portfolio exposure using configured classifications: technology at least {technology:.2%}, "
            f"semiconductors at least {semiconductor:.2%}."
            if is_en else f"按已配置分类可辨识的组合敞口下限：科技 {technology:.2%}，其中半导体 {semiconductor:.2%}。"
        ),
    ])


def compute_look_through_exposure(
    valuation: dict,
    target_ticker: str,
    as_of_date: str,
    order: Any = None,
    candidate_rungs: list[dict] | None = None,
    output_language: str = "zh-CN",
) -> str:
    """Compute Pre-Buy vs Post-Buy Look-through portfolio exposure with candidate rungs matrix."""
    is_en = str(output_language).lower().startswith("en")
    if not valuation:
        return "Portfolio valuation unavailable; cannot compute look-through exposure." if is_en else "组合估值数据不可用，无法计算穿透暴露。"

    total_assets = valuation.get("total_assets")
    if total_assets is None or total_assets <= 0:
        return "Total assets unavailable; look-through exposure calculation requires portfolio valuation." if is_en else "总资产数据不可用，穿透暴露计算需组合资产净值。"

    try:
        from tradingagents.dataflows.vendors.etf import get_etf_holdings
        target_holdings_list = get_etf_holdings(target_ticker, as_of_date)
    except Exception as exc:
        return f"Look-through exposure unavailable: {exc}; no proxy values used." if is_en else f"穿透暴露不可用：获取 {target_ticker} 成分数据异常 ({exc})，不使用任何假设替代数值。"

    if not target_holdings_list:
        return (
            f"Look-through exposure unavailable: could not retrieve constituents for {target_ticker}; no proxy values used."
            if is_en
            else f"穿透暴露不可用：未能获取 {target_ticker} 自身的底层成分股持仓数据，不使用任何假设替代数值。"
        )

    target_holdings = {h["ticker"].upper(): float(h.get("weight", 0.0)) for h in target_holdings_list}
    name_map = {h["ticker"].upper(): h.get("name", h["ticker"]) for h in target_holdings_list}

    # Pre-trade direct positions
    positions = valuation.get("positions", [])
    pre_direct_weights = {p["ticker"].upper(): float(p.get("weight") or 0.0) for p in positions}

    # Pre-trade target ETF weight
    pre_etf_w = pre_direct_weights.get(target_ticker.upper(), 0.0)

    # Resolve ETF price
    etf_price = valuation.get("instrument_price")
    if not etf_price:
        for p in positions:
            if p["ticker"].upper() == target_ticker.upper() and p.get("price"):
                etf_price = float(p["price"])
                break
    if not etf_price:
        try:
            q = latest_price(target_ticker, as_of_date)
            etf_price = float(q.get("price"))
        except Exception:
            pass
    if not etf_price:
        return (
            f"Look-through exposure unavailable: could not resolve price for {target_ticker}; no proxy values used."
            if is_en
            else f"穿透暴露不可用：无法解析 {target_ticker} 的基准价格，不使用任何假设替代数值。"
        )

    # Post-trade target ETF weight for target order
    post_etf_w = pre_etf_w
    order_shares = 0.0
    if order is not None:
        order_action = getattr(order, "action", None) or (order.get("action") if isinstance(order, dict) else "HOLD")
        order_qty = getattr(order, "order_quantity", None) or (order.get("order_quantity") if isinstance(order, dict) else 0.0) or 0.0
        pos_after = getattr(order, "position_after", None) or (order.get("position_after") if isinstance(order, dict) else None)
        order_shares = float(order_qty)
        if pos_after is not None and etf_price and total_assets > 0:
            post_etf_w = (float(pos_after) * etf_price) / total_assets
        elif order_action == "BUY" and etf_price and total_assets > 0:
            post_etf_w = pre_etf_w + ((float(order_qty) * etf_price) / total_assets)
        elif order_action in ("SELL", "SHORT") and etf_price and total_assets > 0:
            post_etf_w = max(0.0, pre_etf_w - ((float(order_qty) * etf_price) / total_assets))

    # Focus single stocks: NVDA, AVGO, AAPL, MU + any holdings present in target ETF
    focus_tickers = ["NVDA", "AVGO", "AAPL", "MU"]
    for p in positions:
        sym = p["ticker"].upper()
        if sym in target_holdings and sym not in focus_tickers and sym != target_ticker.upper():
            focus_tickers.append(sym)

    stock_rows = []
    for sym in focus_tickers:
        name = name_map.get(sym, sym)
        dir_w = pre_direct_weights.get(sym, 0.0)
        h_weight = target_holdings.get(sym, 0.0)
        pre_look_through_w = dir_w + (pre_etf_w * h_weight)
        post_look_through_w = dir_w + (post_etf_w * h_weight)
        delta_w = post_look_through_w - pre_look_through_w
        pre_amt = pre_look_through_w * total_assets
        post_amt = post_look_through_w * total_assets
        delta_bps = delta_w * 10000.0
        stock_rows.append(
            f"| {sym} | {name} | {dir_w:.2%} | {pre_look_through_w:.2%} | ${pre_amt:,.2f} | "
            f"{post_look_through_w:.2%} | ${post_amt:,.2f} | {delta_w:+.2%} ({delta_bps:+.0f} bps) |"
        )

    # Sector look-through across constituents purely from target ETF's own holdings
    from tradingagents.dataflows.vendors.etf import _SEMICONDUCTOR_TICKERS
    semi_w_in_etf = sum(w for s, w in target_holdings.items() if s in _SEMICONDUCTOR_TICKERS)
    tech_tickers = {k for k, v in _BUILTIN_CLASSIFICATIONS.items() if v in ("semiconductor", "technology")} | _SEMICONDUCTOR_TICKERS
    tech_w_in_etf = sum(w for s, w in target_holdings.items() if s in tech_tickers)

    pre_dir_semi = valuation.get("semiconductor_weight") or 0.0
    pre_dir_tech = valuation.get("technology_weight") or 0.0

    pre_semi_total = pre_dir_semi + (pre_etf_w * semi_w_in_etf)
    post_semi_total = pre_dir_semi + (post_etf_w * semi_w_in_etf)
    delta_semi = post_semi_total - pre_semi_total

    pre_tech_total = pre_dir_tech + (pre_etf_w * tech_w_in_etf)
    post_tech_total = pre_dir_tech + (post_etf_w * tech_w_in_etf)
    delta_tech = post_tech_total - pre_tech_total

    # Build Candidate Allocations Look-Through Matrix
    rungs = [
        {"name": "1 share" if is_en else "候选档位: 1 股", "shares": 1.0},
        {"name": "2 shares" if is_en else "候选档位: 2 股", "shares": 2.0},
        {"name": "3 shares" if is_en else "候选档位: 3 股", "shares": 3.0},
    ]
    if candidate_rungs:
        for cr in candidate_rungs:
            s_val = cr.get("shares")
            if s_val is not None and not any(abs(r["shares"] - float(s_val)) < 1e-4 for r in rungs):
                rungs.append({"name": cr.get("name", f"{s_val:g} shares"), "shares": float(s_val)})

    # Also append PM target order if not already in rungs
    if order_shares > 0 and not any(abs(r["shares"] - order_shares) < 1e-4 for r in rungs):
        rungs.append({"name": "PM Target" if is_en else "PM 最终目标方案", "shares": order_shares})

    rung_rows = []
    for r in rungs:
        sh = r["shares"]
        alloc_amt = sh * etf_price
        r_post_etf_w = pre_etf_w + (alloc_amt / total_assets)
        r_post_semi = pre_dir_semi + (r_post_etf_w * semi_w_in_etf)
        r_post_tech = pre_dir_tech + (r_post_etf_w * tech_w_in_etf)

        # Focus exposures under this rung
        nvda_exp = (pre_direct_weights.get("NVDA", 0.0) + r_post_etf_w * target_holdings.get("NVDA", 0.0)) * total_assets
        avgo_exp = (pre_direct_weights.get("AVGO", 0.0) + r_post_etf_w * target_holdings.get("AVGO", 0.0)) * total_assets
        mu_exp = (pre_direct_weights.get("MU", 0.0) + r_post_etf_w * target_holdings.get("MU", 0.0)) * total_assets
        aapl_exp = (pre_direct_weights.get("AAPL", 0.0) + r_post_etf_w * target_holdings.get("AAPL", 0.0)) * total_assets

        rung_rows.append(
            f"| {r['name']} | +{sh:g} sh (${alloc_amt:,.0f}) | {r_post_etf_w:.2%} | "
            f"{r_post_semi:.2%} ({(r_post_semi - pre_semi_total)*10000:+.0f} bps) | "
            f"{r_post_tech:.2%} ({(r_post_tech - pre_tech_total)*10000:+.0f} bps) | "
            f"${nvda_exp:,.0f} | ${avgo_exp:,.0f} | ${aapl_exp:,.0f} | ${mu_exp:,.0f} |"
        )

    if is_en:
        lines = [
            f"### ETF Look-Through Portfolio Exposure Analysis (Pre-Buy vs Post-Buy: {target_ticker})",
            f"- **Target ETF Weight Delta**: {pre_etf_w:.2%} → {post_etf_w:.2%} (Delta: {post_etf_w - pre_etf_w:+.2%})",
            "",
            "#### 1. Key Constituent Look-Through Exposures",
            "| Ticker | Company Name | Direct Weight | Pre Look-Through | Pre Amount | Post Look-Through | Post Amount | Weight Delta |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        lines.extend(stock_rows)
        lines.extend([
            "",
            "#### 2. Core Sector Look-Through Exposures",
            "| Sector | Weight in ETF | Pre Total Weight | Pre Exposure | Post Total Weight | Post Exposure | Weight Delta |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| Semiconductor (All Constituents) | {semi_w_in_etf:.2%} | {pre_semi_total:.2%} | ${pre_semi_total * total_assets:,.2f} | {post_semi_total:.2%} | ${post_semi_total * total_assets:,.2f} | {delta_semi:+.2%} ({delta_semi * 10000:+.0f} bps) |",
            f"| Technology | {tech_w_in_etf:.2%} | {pre_tech_total:.2%} | ${pre_tech_total * total_assets:,.2f} | {post_tech_total:.2%} | ${post_tech_total * total_assets:,.2f} | {delta_tech:+.2%} ({delta_tech * 10000:+.0f} bps) |",
            "",
            "#### 3. Candidate Allocations Look-Through Matrix (Whole-Share Rungs & Proposals)",
            "| Option / Rung | Allocation | ETF Weight | Semi Total (bps Δ) | Tech Total (bps Δ) | NVDA Total | AVGO Total | AAPL Total | MU Total |",
            "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        lines.extend(rung_rows)
    else:
        lines = [
            f"### ETF Look-Through 组合穿透暴露分析 (买入前 vs 买入后: {target_ticker})",
            f"- **目标 ETF 权重变化**: {pre_etf_w:.2%} → {post_etf_w:.2%} (Delta: {post_etf_w - pre_etf_w:+.2%})",
            "",
            "#### 1. 关键个股穿透暴露变化",
            "| 标的代码 | 标的名称 | 买入前直接权重 | 买入前穿透总权重 | 买入前暴露金额 | 买入后穿透总权重 | 买入后暴露金额 | 穿透权重变化 (Delta) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        lines.extend(stock_rows)
        lines.extend([
            "",
            "#### 2. 核心行业穿透暴露变化",
            "| 行业类别 | 标的内权重 | 买入前穿透总权重 | 买入前暴露金额 | 买入后穿透总权重 | 买入后暴露金额 | 穿透权重变化 (Delta) |",
            "|---|---:|---:|---:|---:|---:|---:|",
            f"| 半导体行业 (Semiconductor, 全持仓加总) | {semi_w_in_etf:.2%} | {pre_semi_total:.2%} | ${pre_semi_total * total_assets:,.2f} | {post_semi_total:.2%} | ${post_semi_total * total_assets:,.2f} | {delta_semi:+.2%} ({delta_semi * 10000:+.0f} bps) |",
            f"| 信息技术行业 (Technology) | {tech_w_in_etf:.2%} | {pre_tech_total:.2%} | ${pre_tech_total * total_assets:,.2f} | {post_tech_total:.2%} | ${post_tech_total * total_assets:,.2f} | {delta_tech:+.2%} ({delta_tech * 10000:+.0f} bps) |",
            "",
            "#### 3. 候选方案穿透对比矩阵 (整数股档位与分析师提议)",
            "| 候选方案 / 档位 | 配置规模 | 买入后 ETF 权重 | 半导体总暴露 (bps 变化) | 信息技术总暴露 (bps 变化) | NVDA 暴露 | AVGO 暴露 | AAPL 暴露 | MU 暴露 |",
            "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        lines.extend(rung_rows)

    return "\n".join(lines)

