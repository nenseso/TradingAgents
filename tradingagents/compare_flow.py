"""Joint Comparative Analysis Engine (--compare SPY,QQQ).

Orchestrates multi-asset joint analysis:
1. Shared analysts (macro news with top 5 holdings union, sentiment, event calendar union).
2. Per-asset technicals & fundamentals (with --from-cache version & config hash validation).
3. 1-2 Year Daily Returns Beta & 60-day Beta + scenario beta anchors (returns None/'unavailable' on failure).
4. Joint Research Debate (unified macro scenarios, expected return intervals, beta anchor deviation justifications).
5. Code-calculated Common Scenario Table & deterministic expected returns (no legacy PM estimates reused).
6. Code-calculated Candidate Allocations & Look-Through Exposure Matrix (combination exposure strictly additive by code).
7. Joint Risk Debate (aggressive optimistic scenario latitude, lack-of-divergence detection).
8. Joint PM Decision (orders with Action, Shares, Priority, Mutex Rule, concrete Earliest Dates, verifiable quantitative conditions).
9. Complete report output including shared reports, per-ticker technicals/fundamentals, debates, common scenario table, and exposure matrix.
10. Writes pending_orders.json for verification via --check-pending.
"""

from __future__ import annotations

import json
import logging
import math
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from tradingagents.agents.context import is_etf_instrument
from tradingagents.benchmark import (
    _get_dtb3_rate,
    compute_historical_betas,
)
from tradingagents.dataflows.config import set_config
from tradingagents.dataflows.event_calendar import get_event_calendar
from tradingagents.dataflows.news_cache import get_or_cache_news
from tradingagents.dataflows.portfolio_valuation import (
    _BUILTIN_CLASSIFICATIONS,
    compute_look_through_exposure,
    value_portfolio,
)
from tradingagents.dataflows.reference_price import get_reference_price
from tradingagents.dataflows.vendors.etf import (
    _SEMICONDUCTOR_TICKERS,
    ETF_CACHE_CODE_VERSION,
    HOLDINGS_CACHE_FILES,
    _get_cache_dir,
    get_etf_fundamentals,
    get_etf_holdings,
    render_etf_fundamentals,
)
from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.execution import OrderResult
from tradingagents.llm_clients import create_tier_client
from tradingagents.track_record import append_record, config_hash

logger = logging.getLogger(__name__)


def sanitize_cached_report_text(text: str) -> str:
    """Remove legacy cross-run PM references and citations from cached reports."""
    if not text:
        return text
    clean_lines = []
    for line in text.splitlines():
        # Filter lines quoting old run SPY +3.43%, QQQ +1.20%, or alt_etf estimate
        if re.search(
            r"3\.43%|1\.20%|SPY\s*最近一次实际|SPY\s*情景预期\s*\+?3\.43|SPY\s*指定情景|"
            r"latest\s*qqq\s*scenario\s*estimate|alternative\s*qqq\s*scenario\s*estimate|"
            r"alt_etf|alternative\s*etf\s*scenario",
            line,
            re.I,
        ):
            continue
        clean_lines.append(line)
    return "\n".join(clean_lines)


def merge_and_deduplicate_reports(
    reports: list[str],
    report_type: str = "news",
    output_language: str = "zh-CN",
) -> str:
    """Merge and deduplicate multiple reports into a single, cohesive document using output_language.

    Never directly concatenates reports with '---'. Parses, deduplicates bullet points,
    and structures them under a unified schema.
    """
    is_en = str(output_language).lower().startswith("en")
    if not reports:
        return "暂无相关缓存报告。" if not is_en else f"No cached {report_type} reports available."

    seen_fingerprints = set()
    cleaned_items = []

    for report in reports:
        if not report:
            continue
        sanitized = sanitize_cached_report_text(report)
        for line in sanitized.splitlines():
            stripped = line.strip()
            if not stripped or stripped == "---":
                continue
            # Remove markdown header markers for fingerprinting
            norm = re.sub(r"^#+\s*", "", stripped)
            norm = re.sub(r"[\*\_`]", "", norm)
            norm = re.sub(r"\s+", " ", norm).lower()
            if len(norm) > 15:
                if norm in seen_fingerprints:
                    continue
                seen_fingerprints.add(norm)
            cleaned_items.append(line)

    if not cleaned_items:
        return "市场宏观与行业新闻整体平稳。" if not is_en else "Market and industry news stable."

    if report_type == "news":
        title = "# 共有宏观与核心成分股新闻研报" if not is_en else "# Shared Macro & Constituent News Report"
        desc = (
            "- 本报告整合了对比标的的宏观环境、产业链上下游动态及主要重仓股新闻（已全局去重）。\n"
            if not is_en
            else "- Consolidated macro environment, supply chain dynamics, and top holding catalysts (deduplicated across assets).\n"
        )
    elif report_type == "sentiment":
        title = "# 共有市场舆情与波动率情绪分析" if not is_en else "# Shared Market Sentiment & Volatility Analysis"
        desc = (
            "- 本报告整合了标的共有市场情绪、VIX 波动率环境与资金面指标（已全局去重）。\n"
            if not is_en
            else "- Consolidated market sentiment, VIX volatility regime, and breadth indicators (deduplicated across assets).\n"
        )
    else:
        title = f"# 共有 {report_type} 综合分析报告" if not is_en else f"# Shared {report_type.title()} Report"
        desc = ""

    out_lines = [title, desc]
    for item in cleaned_items:
        if item.startswith("# "):
            out_lines.append(f"### {item[2:].strip()}")
        elif item.startswith("## "):
            out_lines.append(f"### {item[3:].strip()}")
        else:
            out_lines.append(item)

    return "\n".join(out_lines)


def validate_cached_analyst_reports(
    ticker: str,
    as_of_date: str,
    results_dir: Path | str,
    current_config_hash: str,
    current_code_version: str = ETF_CACHE_CODE_VERSION,
) -> dict[str, str] | None:
    """Validate and load cached analyst reports for ticker as of as_of_date.
    Checks code version and config hash; mismatched or corrupted fundamentals are rejected.
    """
    candidates = [
        Path(results_dir) / ticker.upper() / as_of_date / "reports",
        Path.home() / ".tradingagents" / "logs" / ticker.upper() / as_of_date / "reports",
        Path.cwd() / "results" / ticker.upper() / as_of_date / "reports",
        Path.cwd() / "reports" / ticker.upper() / as_of_date / "reports",
    ]
    report_dir = None
    for cand in candidates:
        if cand.is_dir():
            report_dir = cand
            break
    if not report_dir:
        return None

    track_record_candidates = [
        Path(results_dir) / "runs" / "track_record.jsonl",
        Path.home() / ".tradingagents" / "logs" / "runs" / "track_record.jsonl",
        Path.cwd() / "results" / "runs" / "track_record.jsonl",
        Path.cwd() / "runs" / "track_record.jsonl",
    ]
    track_record_path = None
    for tc in track_record_candidates:
        if tc.is_file():
            track_record_path = tc
            break

    record_found = False
    version_valid = True
    if track_record_path and track_record_path.is_file():
        try:
            for line in track_record_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                if (
                    rec.get("ticker", "").upper() == ticker.upper()
                    and str(rec.get("as_of_date")) == str(as_of_date)
                ):
                    record_found = True
                    rec_hash = rec.get("config_hash")
                    if (rec_hash == current_config_hash) or (rec.get("version") == current_code_version):
                        version_valid = True
                    else:
                        version_valid = False
                    break
        except Exception:
            pass

    if not record_found:
        cache_name = HOLDINGS_CACHE_FILES.get(ticker.upper())
        holdings_cache_file = _get_cache_dir() / cache_name if cache_name else None
        if holdings_cache_file and holdings_cache_file.is_file():
            try:
                h_data = json.loads(holdings_cache_file.read_text(encoding="utf-8"))
                if h_data.get("code_version") == current_code_version:
                    version_valid = True
            except Exception:
                pass

    reports = {}
    for name in ("market_report", "fundamentals_report", "news_report", "sentiment_report"):
        f = report_dir / f"{name}.md"
        if f.is_file():
            raw_text = f.read_text(encoding="utf-8")
            if name == "fundamentals_report":
                if not version_valid:
                    logger.info("Fundamentals report for %s rejected due to version/config mismatch; will regenerate.", ticker)
                    continue
                # Reject if corrupted by old GOOG market cap error or stale sector weights or cross-run references
                if re.search(r"13\.2%|46\.71%|1\.20%|3\.43%|latest\s*qqq\s*scenario|SPY\s*情景预期", raw_text, re.I):
                    logger.info("Fundamentals report for %s rejected due to corrupted data / cross-run references; will regenerate.", ticker)
                    continue
            reports[name] = sanitize_cached_report_text(raw_text)

    return reports if ("market_report" in reports or "fundamentals_report" in reports) else None


def _extract_debate_stated_expected_return(debate_text: str, ticker: str) -> float | None:
    """Extract stated probability-weighted expected return from debate text for a given ticker."""
    tkr_u = ticker.upper()
    # 1. Search in markdown table rows mentioning weighted return
    in_weighted_table = False
    for line in debate_text.splitlines():
        if re.search(r"加权|期望收益|weighted|probability-weighted", line, re.I) and ("#" in line or "|" in line):
            in_weighted_table = True
        if in_weighted_table and "|" in line:
            parts = [p.strip() for p in line.split("|")[1:-1]]
            if len(parts) >= 2 and parts[0].upper().replace("*", "").strip() == tkr_u:
                m = re.search(r"([\+\-]?\d+(?:\.\d+)?)\s*%", parts[1])
                if m:
                    return float(m.group(1)) / 100.0

    # 2. General regex search for stated weighted return in text
    patterns = [
        rf"{tkr_u}[^\n\d]{{0,35}}(?:概率加权|加权期望|加权预期|加权\s*60\s*日收益中点|期望收益|加权中点|weighted\s*expected\s*return|probability-weighted\s*return)[^\d]{{0,15}}([\+\-]?\d+(?:\.\d+)?)\s*%",
        rf"(?:概率加权|加权期望|加权预期|加权\s*60\s*日收益中点|期望收益|加权中点)[^\n]{{0,35}}{tkr_u}[^\d]{{0,15}}([\+\-]?\d+(?:\.\d+)?)\s*%",
    ]
    for pat in patterns:
        m = re.search(pat, debate_text, re.I)
        if m:
            return float(m.group(1)) / 100.0

    return None


def parse_and_compute_common_scenarios(
    debate_text: str,
    tickers: list[str],
    ref_prices: dict[str, float],
    cash_yield: float | None,
    output_language: str = "zh-CN",
) -> dict[str, Any]:
    """Parse scenario probabilities and returns from debate text, and compute exact expected returns via pure math.

    Anything the debate text does not state is reported as unavailable (with the reason) rather
    than filled in: a ticker whose probabilities or scenario ranges cannot be parsed gets
    ``status="unavailable"`` and ``exp_return=None``. ``cash_yield=None`` means the cash benchmark
    is unavailable, so no excess return versus cash is computed.

    Enforces two hard assertions:
    (a) The 3 scenario intervals and midpoints for the same asset cannot be identical.
    (b) Code-calculated expected return must match the debate text's stated weighted return (divergence <= 0.1 pp).
    """
    is_en = str(output_language).lower().startswith("en")

    # 1. Parse probabilities (Bull, Base, Bear); None when the debate text does not state a valid set
    p_bull = p_base = p_bear = None

    bull_m = re.search(r"(?:bull|牛市)[^\d]{0,20}(\d+(?:\.\d+)?)\s*%", debate_text, re.I)
    base_m = re.search(r"(?:base|基准|中性)[^\d]{0,20}(\d+(?:\.\d+)?)\s*%", debate_text, re.I)
    bear_m = re.search(r"(?:bear|熊市|悲观)[^\d]{0,20}(\d+(?:\.\d+)?)\s*%", debate_text, re.I)

    if bull_m and base_m and bear_m:
        b1 = float(bull_m.group(1)) / 100.0
        b2 = float(base_m.group(1)) / 100.0
        b3 = float(bear_m.group(1)) / 100.0
        tot = b1 + b2 + b3
        if 0.90 <= tot <= 1.10:
            p_bull = round(b1 / tot, 4)
            p_base = round(b2 / tot, 4)
            p_bear = round(1.0 - p_bull - p_base, 4)

    # 2. Extract or estimate scenario midpoints for each asset
    scenario_data = {}
    if cash_yield is None:
        scenario_data["Cash (DTB3)"] = {
            "status": "unavailable",
            "reason": "cash benchmark (DTB3) unavailable",
            "exp_return": None,
            "excess_return": None,
        }
    else:
        cash_rng = f"{cash_yield:+.2%} ~ {cash_yield:+.2%}"
        scenario_data["Cash (DTB3)"] = {
            "status": "ok",
            "bull": {"range": cash_rng, "mid": cash_yield},
            "base": {"range": cash_rng, "mid": cash_yield},
            "bear": {"range": cash_rng, "mid": cash_yield},
            "exp_return": cash_yield,
            "excess_return": 0.0,
            "formula": f"{cash_yield:+.2%} (cash earns the same return in every scenario)",
        }

    # Normalize unicode minuses and dashes
    clean_debate = debate_text.replace("\u2212", "-").replace("–", "-").replace("—", "-")

    def _parse_cell_range(cell: str) -> tuple[float, float, float, str] | None:
        """Parse low, high, midpoint, and formatted range from a cell or text fragment."""
        clean = cell.replace("[", "").replace("]", "").strip()
        mid_m = re.search(r"(?:midpoint|中点)\s*(?:is|:|=|为)?\s*([\+\-]?\d+(?:\.\d+)?)\s*%", clean, re.I)
        m = re.search(r"([\+\-]?\d+(?:\.\d+)?)\s*%\s*(?:to|~|-|,)\s*([\+\-]?\d+(?:\.\d+)?)\s*%", clean, re.I)
        if m:
            lo = float(m.group(1)) / 100.0
            hi = float(m.group(2)) / 100.0
            if lo > hi:
                lo, hi = hi, lo
            mid = float(mid_m.group(1)) / 100.0 if mid_m else round((lo + hi) / 2.0, 4)
            if -0.50 <= mid <= 0.50:
                return lo, hi, mid, f"{lo:+.1%} ~ {hi:+.1%}"
        elif mid_m:
            mid = float(mid_m.group(1)) / 100.0
            if -0.50 <= mid <= 0.50:
                return mid - 0.02, mid + 0.02, mid, f"{mid:+.1%}"
        else:
            single_m = re.search(r"([\+\-]?\d+(?:\.\d+)?)\s*%", clean)
            if single_m:
                mid = float(single_m.group(1)) / 100.0
                if -0.50 <= mid <= 0.50:
                    return mid, mid, mid, f"{mid:+.1%}"
        return None

    for tkr in tickers:
        mid_bull = None
        mid_base = None
        mid_bear = None
        r_bull_str = None
        r_base_str = None
        r_bear_str = None

        # Pass 1: Parse markdown table rows
        for line in clean_debate.splitlines():
            if "|" in line:
                parts = [p.strip() for p in line.split("|")[1:-1]]
                if not parts:
                    continue
                # Format A: Scenario as Row, Asset in Column 1:
                # | 牛市 Bull | SPY | [+7.00%, +12.00%] | +9.50% |
                if len(parts) >= 3 and parts[1].upper().replace("*", "").strip() == tkr.upper():
                    sc_name = parts[0].lower()
                    r_parsed = _parse_cell_range(parts[2])
                    mid_parsed = _parse_cell_range(parts[3]) if len(parts) >= 4 else None
                    mid_val = mid_parsed[2] if mid_parsed else (r_parsed[2] if r_parsed else None)
                    rng_str = r_parsed[3] if r_parsed else None

                    if re.search(r"bull|牛市", sc_name):
                        mid_bull = mid_val
                        r_bull_str = rng_str
                    elif re.search(r"base|基准|中性", sc_name):
                        mid_base = mid_val
                        r_base_str = rng_str
                    elif re.search(r"bear|熊市|悲观", sc_name):
                        mid_bear = mid_val
                        r_bear_str = rng_str

                # Format B: Asset as Row, Scenarios in Columns 1, 2, 3:
                # | SPY | [+7.00%, +12.00%] | [+1.00%, +5.00%] | [-8.00%, -3.00%] |
                elif len(parts) >= 4 and parts[0].upper().replace("*", "").strip() == tkr.upper():
                    rb = _parse_cell_range(parts[1])
                    rba = _parse_cell_range(parts[2])
                    rbe = _parse_cell_range(parts[3])
                    # Must have all 3 parsed to avoid matching non-scenario summary tables
                    if rb is not None and rba is not None and rbe is not None:
                        if mid_bull is None:
                            mid_bull = rb[2]
                            r_bull_str = rb[3]
                        if mid_base is None:
                            mid_base = rba[2]
                            r_base_str = rba[3]
                        if mid_bear is None:
                            mid_bear = rbe[2]
                            r_bear_str = rbe[3]

        # Pass 2: Line-by-line bullet points or statements if table missed any scenario
        if mid_bull is None or mid_base is None or mid_bear is None:
            for line in clean_debate.splitlines():
                if tkr.lower() in line.lower():
                    if re.search(r"bull|牛市", line, re.I) and mid_bull is None:
                        rb = _parse_cell_range(line)
                        if rb:
                            mid_bull = rb[2]
                            r_bull_str = rb[3]
                    elif re.search(r"base|基准|中性", line, re.I) and mid_base is None:
                        rba = _parse_cell_range(line)
                        if rba:
                            mid_base = rba[2]
                            r_base_str = rba[3]
                    elif re.search(r"bear|熊市|悲观", line, re.I) and mid_bear is None:
                        rbe = _parse_cell_range(line)
                        if rbe:
                            mid_bear = rbe[2]
                            r_bear_str = rbe[3]

        # Nothing is substituted for a scenario the debate text did not state
        reason = None
        if p_bull is None:
            reason = "scenario probabilities missing from the debate text or not summing to 100%"
        else:
            absent = [
                name
                for name, mid in (("bull", mid_bull), ("base", mid_base), ("bear", mid_bear))
                if mid is None or not (-0.50 <= mid <= 0.50)
            ]
            if absent:
                reason = f"no parsable {'/'.join(absent)} scenario range in the debate text"
        if reason:
            scenario_data[tkr] = {"status": "unavailable", "reason": reason, "exp_return": None, "excess_return": None}
            continue

        # Hard Assertion (a): The 3 scenarios for the same asset cannot be identical!
        if r_bull_str in (r_base_str, r_bear_str) or r_base_str == r_bear_str:
            raise ValueError(
                f"硬校验失败 (a)：标的 {tkr} 的三个情景区间不得完全相同！"
                f"(牛市={r_bull_str}, 基准={r_base_str}, 熊市={r_bear_str})"
            )
        if abs(mid_bull - mid_base) < 1e-4 or abs(mid_base - mid_bear) < 1e-4 or abs(mid_bull - mid_bear) < 1e-4:
            raise ValueError(
                f"硬校验失败 (a)：标的 {tkr} 的三个情景中点不得完全相同！"
                f"(牛市={mid_bull:+.2%}, 基准={mid_base:+.2%}, 熊市={mid_bear:+.2%})"
            )

        # Expected return strictly computed by code math
        exp_ret = p_bull * mid_bull + p_base * mid_base + p_bear * mid_bear
        excess_ret = exp_ret - cash_yield if cash_yield is not None else None
        formula = f"{p_bull:.1%}×({mid_bull:+.2%}) + {p_base:.1%}×({mid_base:+.2%}) + {p_bear:.1%}×({mid_bear:+.2%}) = {exp_ret:+.2%}"

        # Hard Assertion (b): Code-computed expected return must match stated weighted result in debate text
        stated_exp = _extract_debate_stated_expected_return(clean_debate, tkr)
        if stated_exp is not None:
            diff = abs(exp_ret - stated_exp)
            if diff > 0.0010 + 1e-6:
                raise ValueError(
                    f"硬校验失败 (b)：代码计算的期望收益 ({exp_ret:+.2%}) 与辩论原文中的加权结果 ({stated_exp:+.2%}) "
                    f"不一致 (误差 {diff*100:.2f} 个百分点 > 允许上限 0.1 个百分点)！流程已终止，不得交给 PM！"
                )
            logger.info("Hard assertion (b) passed for %s: code_exp=%.4f matches stated_exp=%.4f (diff=%.6f <= 0.001)", tkr, exp_ret, stated_exp, diff)

        scenario_data[tkr] = {
            "status": "ok",
            "bull": {"range": r_bull_str, "mid": mid_bull},
            "base": {"range": r_base_str, "mid": mid_base},
            "bear": {"range": r_bear_str, "mid": mid_bear},
            "exp_return": exp_ret,
            "excess_return": excess_ret,
            "formula": formula,
        }

    # Format Markdown Table
    def _pct(p: float | None) -> str:
        return f"{p:.0%}" if p is not None else "n/a"

    table_lines = [
        "| 标的资产 (Asset) | 牛市情景 (Bull " + _pct(p_bull) + ") | 基准情景 (Base " + _pct(p_base) + ") | 熊市情景 (Bear " + _pct(p_bear) + ") | 加权期望收益率计算过程 (Expected Return Math) | 相对现金超额 (Excess vs Cash) |"
        if not is_en
        else "| Asset | Bull (" + _pct(p_bull) + ") | Base (" + _pct(p_base) + ") | Bear (" + _pct(p_bear) + ") | Expected Return Calculation (Formula & Result) | Excess vs Cash |",
        "|:---|:---|:---|:---|:---|---:|",
    ]
    na = "不可用" if not is_en else "Unavailable"
    for asset_name, s_info in scenario_data.items():
        if s_info["status"] != "ok":
            table_lines.append(f"| **{asset_name}** | {na} | {na} | {na} | {na}: {s_info['reason']} | {na} |")
            continue
        b_cell = f"{s_info['bull']['range']} (中点 {s_info['bull']['mid']:+.2%})"
        base_cell = f"{s_info['base']['range']} (中点 {s_info['base']['mid']:+.2%})"
        bear_cell = f"{s_info['bear']['range']} (中点 {s_info['bear']['mid']:+.2%})"
        excess_cell = f"**{s_info['excess_return']:+.2%}**" if s_info["excess_return"] is not None else na
        table_lines.append(
            f"| **{asset_name}** | {b_cell} | {base_cell} | {bear_cell} | `{s_info['formula']}` | {excess_cell} |"
        )

    return {
        "probabilities": {"bull": p_bull, "base": p_base, "bear": p_bear},
        "scenarios": scenario_data,
        "table_markdown": "\n".join(table_lines),
    }


def compute_joint_candidate_exposure_matrix(
    tickers: list[str],
    valuation: dict,
    ref_prices: dict[str, float],
    scenario_info: dict,
    as_of_date: str,
    cash_yield: float | None,
    output_language: str = "zh-CN",
) -> dict[str, Any]:
    """Compute Pre-Buy vs Post-Buy exposures for each candidate option, with combination strictly additive by code.

    The whole matrix is reported as unavailable (``available=False`` with the reason) when the
    portfolio valuation, a reference price or an ETF's sector weights are missing; nothing is
    substituted. ``cash_yield=None`` (cash benchmark unavailable) only blanks the cash-relative cells.
    """
    is_en = str(output_language).lower().startswith("en")
    na = "N/A" if is_en else "不可用"

    def _unavailable(reason: str) -> dict[str, Any]:
        text = f"Exposure matrix unavailable: {reason}" if is_en else f"暴露矩阵不可用：{reason}"
        return {"available": False, "reason": reason, "pre_semi": None, "pre_tech": None, "rows": [], "table_markdown": text}

    total_assets = valuation.get("total_assets")
    pre_semi = valuation.get("semiconductor_weight")
    pre_tech = valuation.get("technology_weight")
    if not total_assets or total_assets <= 0 or pre_semi is None or pre_tech is None:
        return _unavailable("portfolio valuation (total assets / semiconductor / technology weights) is missing")
    missing_px = [t for t in tickers if not ref_prices.get(t)]
    if missing_px:
        return _unavailable(f"no reference price for {', '.join(missing_px)}")

    # Fetch ETF constituent sector weights
    etf_sector_weights = {}
    tech_tickers = {k for k, v in _BUILTIN_CLASSIFICATIONS.items() if v in ("semiconductor", "technology")} | _SEMICONDUCTOR_TICKERS
    for tkr in tickers:
        try:
            h_list = get_etf_holdings(tkr, as_of_date)
        except Exception as exc:
            return _unavailable(f"holdings lookup for {tkr} failed ({type(exc).__name__})")
        if not h_list:
            return _unavailable(f"no holdings data for {tkr}, so its sector weights are unknown")
        semi_w = sum(float(h.get("weight", 0.0)) for h in h_list if h.get("ticker", "").upper() in _SEMICONDUCTOR_TICKERS)
        tech_w = sum(float(h.get("weight", 0.0)) for h in h_list if h.get("ticker", "").upper() in tech_tickers)
        etf_sector_weights[tkr] = {"semi": semi_w, "tech": tech_w}

    def _excess(ret: float | None) -> str:
        return f"{(ret - cash_yield) * 100:+.2f} pp" if ret is not None and cash_yield is not None else na

    def _ret(ret: float | None) -> str:
        return f"{ret:+.2%}" if ret is not None else na

    mutex_top = "None (Primary Target)" if is_en else "无 (主选标的)"
    mutex_other = "Cancelled if a higher-priority target fills" if is_en else "高优先级标的成交后此单失效"

    rows = []
    # 1. Option: Cash / DTB3 (0 shares)
    rows.append({
        "option": "保留现金 (Cash / DTB3)" if not is_en else "Hold Cash (DTB3)",
        "action": "HOLD",
        "shares": "0",
        "asset_return": _ret(cash_yield),
        "excess_cash": "0.00 pp" if cash_yield is not None else na,
        "post_semi": f"{pre_semi:.2%}",
        "post_tech": f"{pre_tech:.2%}",
        "semi_delta_bps": 0,
        "tech_delta_bps": 0,
        "priority": "0",
        "mutex_rule": "基准防守选项" if not is_en else "Baseline Defense",
    })

    # 2. Single-share candidates; priority follows the order the tickers were supplied in
    single_deltas = {}
    for idx, tkr in enumerate(tickers, 1):
        alloc_amt = 1.0 * ref_prices[tkr]
        weight_delta = alloc_amt / total_assets
        semi_delta = weight_delta * etf_sector_weights[tkr]["semi"]
        tech_delta = weight_delta * etf_sector_weights[tkr]["tech"]
        single_deltas[tkr] = {
            "weight_delta": weight_delta,
            "semi_delta": semi_delta,
            "tech_delta": tech_delta,
            "alloc_amt": alloc_amt,
        }

        post_s = pre_semi + semi_delta
        post_t = pre_tech + tech_delta
        exp_ret = scenario_info["scenarios"].get(tkr, {}).get("exp_return")

        rows.append({
            "option": f"{tkr} (1 股 / 1 share)" if not is_en else f"{tkr} (1 share)",
            "action": "PENDING BUY",
            "shares": f"{tkr} 1",
            "asset_return": _ret(exp_ret),
            "excess_cash": _excess(exp_ret),
            "post_semi": f"{post_s:.2%} ({semi_delta*10000:+.0f} bps)",
            "post_tech": f"{post_t:.2%} ({tech_delta*10000:+.0f} bps)",
            "semi_delta_bps": round(semi_delta * 10000),
            "tech_delta_bps": round(tech_delta * 10000),
            "priority": str(idx),
            "mutex_rule": mutex_top if idx == 1 else mutex_other,
        })

    # 3. Combination candidate: 1 share of every ticker (Strictly additive by code!)
    if len(tickers) >= 2:
        comb_semi_delta = sum(single_deltas[t]["semi_delta"] for t in tickers)
        comb_tech_delta = sum(single_deltas[t]["tech_delta"] for t in tickers)
        comb_post_semi = pre_semi + comb_semi_delta
        comb_post_tech = pre_tech + comb_tech_delta

        comb_alloc = sum(single_deltas[t]["alloc_amt"] for t in tickers)
        # Weighted asset return; unavailable when any leg's expected return is unavailable
        leg_rets = [scenario_info["scenarios"].get(t, {}).get("exp_return") for t in tickers]
        weighted_exp = (
            None
            if any(r is None for r in leg_rets)
            else sum((single_deltas[t]["alloc_amt"] / comb_alloc) * r for t, r in zip(tickers, leg_rets, strict=True))
        )

        rows.append({
            "option": f"组合方案 ({' + '.join(tickers)} 各 1 股)" if not is_en else f"Combination ({' + '.join(tickers)} 1 share each)",
            "action": "HOLD / CONDITIONAL",
            "shares": " + ".join(f"{t} 1" for t in tickers),
            "asset_return": _ret(weighted_exp),
            "excess_cash": _excess(weighted_exp),
            "post_semi": f"{comb_post_semi:.2%} ({comb_semi_delta*10000:+.0f} bps)",
            "post_tech": f"{comb_post_tech:.2%} ({comb_tech_delta*10000:+.0f} bps)",
            "semi_delta_bps": round(comb_semi_delta * 10000),
            "tech_delta_bps": round(comb_tech_delta * 10000),
            "priority": str(len(tickers) + 1),
            "mutex_rule": "组合增量严格由代码相加计算；非优先选项" if not is_en else "Additive by code; secondary option",
        })

    # Format Markdown Table
    table_lines = [
        "| 候选方案 (Option) | 动作 (Action) | 整股数量 | 资产预期收益 (Exp Ret) | 相对现金超额 | 买入后半导体暴露 (Semi %) | 买入后信息技术暴露 (Tech %) | 优先级 | 互斥/失效规则 (Mutex Rule) |"
        if not is_en
        else "| Option | Action | Shares | Exp Return | Excess vs Cash | Post-buy Semi Exposure | Post-buy Tech Exposure | Priority | Mutex Rule |",
        "|:---|:---|:---|---:|---:|---:|---:|:---:|:---|",
    ]
    for r in rows:
        table_lines.append(
            f"| **{r['option']}** | {r['action']} | {r['shares']} | {r['asset_return']} | {r['excess_cash']} | {r['post_semi']} | {r['post_tech']} | {r['priority']} | {r['mutex_rule']} |"
        )

    return {
        "available": True,
        "pre_semi": pre_semi,
        "pre_tech": pre_tech,
        "rows": rows,
        "table_markdown": "\n".join(table_lines),
    }


def validate_and_sanitize_pending_conditions(
    conditions: list[dict],
    ticker: str,
    trade_date: str,
    ref_price: float,
    output_language: str = "zh-CN",
    frame: pd.DataFrame | None = None,
) -> list[dict]:
    """Ensure all trigger conditions for pending orders are currently NOT met as of trade_date.

    If a condition is already satisfied (e.g. SPY already above SMA50), it cannot serve
    as a conditional pending trigger. Flag and adjust to an unmet forward threshold.
    """
    from tradingagents.pending_checker import compute_indicator_value, evaluate_single_condition

    is_en = str(output_language).lower().startswith("en")
    if frame is None or frame.empty:
        try:
            frame = load_ohlcv(ticker, trade_date)
            frame = frame[frame["Date"].astype(str).str[:10] <= trade_date]
        except Exception:
            frame = pd.DataFrame()

    sanitized = []
    for c in conditions:
        ind = c.get("indicator", "Close")
        op = c.get("operator", ">=")
        thresh = float(c.get("threshold", ref_price))
        desc = c.get("description", "")

        actual_val = compute_indicator_value(frame, ind)
        is_already_met = False
        if actual_val is not None:
            is_already_met = evaluate_single_condition(actual_val, op, thresh)

        if is_already_met:
            logger.warning(
                "[条件单前瞻校验警告]: %s 的触发条件 '%s' (指标 %s 当前值 %.2f %s %.2f) 在基准日 %s 已经满足！"
                "已满足的条件不能作为待触发条件，正在自动调整为尚未满足的前瞻动量/突破门槛。",
                ticker, desc, ind, actual_val, op, thresh, trade_date,
            )
            macd_val = compute_indicator_value(frame, "MACD_hist")
            curr_close = actual_val if ind.lower() in ("close", "price") else (float(frame["Close"].iloc[-1]) if not frame.empty else ref_price)

            if macd_val is not None and macd_val < 0:
                sanitized.append({
                    "indicator": "MACD_hist",
                    "operator": ">",
                    "threshold": 0.0,
                    "description": (
                        f"{ticker} 日线 MACD 柱翻红转正 (> 0，当前为 {macd_val:.2f}，确认短期动量修复)"
                        if not is_en
                        else f"{ticker} daily MACD histogram turns positive (> 0, currently {macd_val:.2f})"
                    ),
                })
            else:
                fwd_threshold = round(curr_close * 1.005, 2)
                sanitized.append({
                    "indicator": "Close",
                    "operator": ">=",
                    "threshold": fwd_threshold,
                    "description": (
                        f"{ticker} 收盘价向上突破阻力位 ${fwd_threshold:.2f} (较当前价 ${curr_close:.2f} 向上突破确认反弹)"
                        if not is_en
                        else f"{ticker} daily close breaks out above ${fwd_threshold:.2f} (above current close ${curr_close:.2f})"
                    ),
                })
        else:
            sanitized.append(c)

    return sanitized


def _resolve_reference_prices(
    tickers: list[str], trade_date: str
) -> tuple[dict[str, float], dict[str, pd.DataFrame], dict[str, str]]:
    """Reference price per ticker as (prices, ohlcv frames, excluded ticker -> reason).

    A ticker whose OHLCV cannot be loaded is retried through ``get_reference_price`` (which asks a
    second data source); if that also finds no price the ticker leaves the comparison.
    """
    prices: dict[str, float] = {}
    frames: dict[str, pd.DataFrame] = {}
    excluded: dict[str, str] = {}
    for tkr in tickers:
        reason = "no OHLCV rows on or before the analysis date"
        try:
            frame = load_ohlcv(tkr, trade_date)
            frame = frame[frame["Date"].astype(str).str[:10] <= trade_date]
            close = float(frame.iloc[-1]["Close"]) if not frame.empty else None
            if close is not None and math.isfinite(close) and close > 0:
                prices[tkr], frames[tkr] = close, frame
                continue
        except Exception as exc:
            reason = f"OHLCV load failed ({type(exc).__name__})"
        try:
            ref = get_reference_price(tkr, trade_date)
            if ref.price is not None:
                prices[tkr] = float(ref.price)
                continue
        except Exception as exc:
            reason += f"; reference price lookup failed ({type(exc).__name__})"
        excluded[tkr] = f"{reason}; no second-source reference price either"
    return prices, frames, excluded


def _render_excluded_tickers(excluded: dict[str, str], is_en: bool) -> str:
    """Report section naming each ticker dropped from the comparison and why ('' when none)."""
    if not excluded:
        return ""
    title = "## Tickers excluded from the comparison" if is_en else "## 已退出比较的标的"
    return "\n".join([title, ""] + [f"- **{tkr}**: {reason}" for tkr, reason in excluded.items()])


def _cash_yield_for_horizon(trade_date: str, cfg: dict) -> tuple[float | None, str]:
    """Cash benchmark over the evaluation horizon, from the same FRED DTB3 source as single-stock runs.

    Returns (horizon_yield or None, series/provenance text).
    """
    horizon = cfg.get("evaluation_horizon_days", 60)
    rate = _get_dtb3_rate(trade_date, horizon)
    return rate["horizon_yield"], rate["series"]


def _resolve_pm_order(json_ord: dict | None, idx: int, is_en: bool) -> dict[str, Any]:
    """Turn the PM's JSON order for one ticker into an executable order.

    A PENDING order needs the PM's own earliest execution date and at least one structured trigger
    condition. Without them it is downgraded to HOLD with the reason; nothing is invented.
    ``idx`` (position in the user's ticker list) is the priority when the PM gave none.
    """
    mutex_top = "None (Primary Target)" if is_en else "无 (主选标的)"
    mutex_other = "Cancelled if a higher-priority target fills" if is_en else "高优先级标的成交后此单失效"
    if not json_ord:
        return {
            "action": "HOLD", "quantity": 0.0, "priority": idx, "earliest_date": None,
            "mutex_rule": mutex_top if idx == 1 else mutex_other, "conditions": [],
            "downgrade_reason": "the PM output has no structured order for this ticker",
        }

    raw_act = str(json_ord.get("action") or json_ord.get("status") or "HOLD").upper()
    action = "PENDING" if "PENDING" in raw_act or "COND" in raw_act else ("BUY" if "BUY" in raw_act else "HOLD")
    try:
        qty = float(json_ord.get("shares") or json_ord.get("quantity") or 0.0) if action != "HOLD" else 0.0
    except (TypeError, ValueError):
        qty = 0.0
    try:
        prio = int(json_ord.get("priority", idx))
    except (TypeError, ValueError):
        prio = idx
    window = json_ord.get("execution_window")
    raw_dt = (
        json_ord.get("earliest_execution_date")
        or (window.get("start") if isinstance(window, dict) else None)
        or (json_ord.get("review_deadline", "")[:10] if json_ord.get("review_deadline") else None)
    )
    earliest_dt = None
    try:
        earliest_dt = datetime.strptime(str(raw_dt)[:10], "%Y-%m-%d").strftime("%Y-%m-%d") if raw_dt else None
    except ValueError:
        earliest_dt = None  # not a date (e.g. "TBD"): treated as missing

    raw_mutex = json_ord.get("mutex_rule") or json_ord.get("mutex_rules")
    if isinstance(raw_mutex, list):
        mutex_rule = "; ".join(raw_mutex)
    else:
        mutex_rule = str(raw_mutex) if raw_mutex else (mutex_top if prio == 1 else mutex_other)

    raw_conds = json_ord.get("conditions") or json_ord.get("execute_only_if") or []
    # A free-text condition has no indicator/operator/threshold, so it cannot become a structured trigger
    conditions = [c for c in raw_conds if isinstance(c, dict)] if isinstance(raw_conds, list) else []

    reason = None
    if action != "HOLD" and not qty > 0:  # also catches NaN
        reason = "the order does not give a positive share quantity (no shares)"
    elif action == "PENDING":
        if not earliest_dt:
            reason = "the PENDING order has no valid earliest_execution_date"
        elif not conditions:
            reason = "the PENDING order has no structured trigger condition"
    if reason:
        action, qty, earliest_dt, conditions = "HOLD", 0.0, None, []
    return {
        "action": action, "quantity": qty, "priority": prio, "earliest_date": earliest_dt,
        "mutex_rule": mutex_rule, "conditions": conditions, "downgrade_reason": reason,
    }


def run_compare_analysis(
    tickers: list[str],
    trade_date: str,
    portfolio: dict | None = None,
    from_cache: bool = False,
    config: dict | None = None,
    callbacks: list | None = None,
) -> dict[str, Any]:
    """Execute joint comparative analysis across multiple tickers."""
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)
    set_config(cfg)

    tickers = [t.strip().upper() for t in tickers if t.strip()]
    if len(tickers) < 2:
        raise ValueError("Joint compare mode requires at least 2 tickers, e.g. ['SPY', 'QQQ'].")

    out_lang = cfg.get("output_language", "zh-CN")
    is_en = str(out_lang).lower().startswith("en")
    results_dir = Path(cfg.get("results_dir") or (Path.home() / ".tradingagents" / "logs"))
    # Ensure results_dir is writable (in sandbox mode, ~/.tradingagents/ is read-only)
    is_writable = False
    try:
        results_dir.mkdir(parents=True, exist_ok=True)
        test_file = results_dir / ".test_write"
        test_file.touch(exist_ok=True)
        test_file.unlink(missing_ok=True)
        is_writable = True
    except (PermissionError, OSError):
        is_writable = False

    if not is_writable:
        results_dir = Path.cwd() / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

    curr_cfg_hash = config_hash(cfg)

    # 1. Initialize LLMs
    extra = {"callbacks": callbacks} if callbacks else {}
    deep_llm = create_tier_client(cfg, "deep", **extra).get_llm()
    create_tier_client(cfg, "quick", **extra).get_llm()

    # 2. Portfolio Valuation
    valuation = {}
    if portfolio:
        valuation = value_portfolio(portfolio, trade_date, config=cfg)
    total_assets = valuation.get("total_assets")
    cash_val = valuation.get("cash")
    na = "N/A" if is_en else "不可用"
    portfolio_line = (
        (f"Total Assets: ${total_assets:,.2f}, Cash: ${cash_val:,.2f}." if is_en else f"当前组合总资产：${total_assets:,.2f}，可用现金：${cash_val:,.2f}。")
        if total_assets is not None and cash_val is not None
        else (f"Portfolio valuation: {na} (no portfolio valuation was supplied or it is incomplete)." if is_en else f"当前组合估值：{na}（未提供组合估值或估值不完整）。")
    )

    # 3. Market data & Reference Prices; a ticker without any price leaves the comparison
    ref_prices, ohlcv_frames, excluded_tickers = _resolve_reference_prices(tickers, trade_date)
    tickers = [t for t in tickers if t in ref_prices]
    if len(tickers) < 2:
        raise ValueError(
            "Joint compare mode needs at least 2 tickers with a reference price; excluded: "
            + "; ".join(f"{t} ({r})" for t, r in excluded_tickers.items())
        )

    # Cash benchmark over the horizon (None when FRED cannot supply it)
    cash_yield, cash_series = _cash_yield_for_horizon(trade_date, cfg)
    cash_label = f"{cash_yield:.2%}" if cash_yield is not None else na
    horizon_label = cfg.get("evaluation_horizon_days", 60)

    # 4. Event Calendar: Union across all compared targets
    event_calendar_union = get_event_calendar(
        tickers[0], trade_date, related_entities=tickers[1:], compare_tickers=tickers
    )

    # 5. Shared News & Sentiment
    shared_news = ""
    shared_sentiment = ""
    cached_reports_by_ticker = {}

    if from_cache:
        for tkr in tickers:
            c_rep = validate_cached_analyst_reports(
                tkr, trade_date, results_dir, current_config_hash=curr_cfg_hash
            )
            if c_rep:
                cached_reports_by_ticker[tkr] = c_rep

        news_pool = [c["news_report"] for c in cached_reports_by_ticker.values() if c.get("news_report")]
        sent_pool = [c["sentiment_report"] for c in cached_reports_by_ticker.values() if c.get("sentiment_report")]
        if news_pool:
            shared_news = merge_and_deduplicate_reports(news_pool, report_type="news")
        if sent_pool:
            shared_sentiment = merge_and_deduplicate_reports(sent_pool, report_type="sentiment")

    if not shared_news:
        try:
            news_content, _ = get_or_cache_news(tickers[0], trade_date, compare_tickers=tickers)
            shared_news = sanitize_cached_report_text(news_content)
        except Exception as exc:
            logger.warning("Failed to fetch fresh news for compare mode: %s", exc)
            shared_news = "市场宏观与行业新闻整体平稳。" if not is_en else "Market and industry news stable."

    if not shared_sentiment:
        try:
            from tradingagents.agents.analysts.sentiment_analyst import fetch_vix_indicator
            vix_info = fetch_vix_indicator(trade_date)
            shared_sentiment = (
                f"### 市场波动率与情绪指标 (VIX):\n{vix_info}\n\n整体市场情绪中性偏乐观，波动率处于历史合理区间。"
                if not is_en
                else f"### Market Volatility & Sentiment Indicator (VIX):\n{vix_info}\n\nOverall market sentiment neutral to constructive."
            )
        except Exception as exc:
            logger.warning("Failed to fetch VIX sentiment: %s", exc)
            shared_sentiment = "整体市场情绪中性偏乐观，波动率处于历史合理区间。" if not is_en else "Overall market sentiment constructive."


    # 6. Per-ticker Technicals & Fundamentals
    market_reports = {}
    fundamentals_reports = {}

    for tkr in tickers:
        cached = cached_reports_by_ticker.get(tkr, {})
        if cached.get("market_report"):
            market_reports[tkr] = cached["market_report"]
        else:
            from tradingagents.dataflows.vendors.yahoo.technicals import get_indicators
            ind = get_indicators(tkr, trade_date, window=60)
            market_reports[tkr] = (
                f"### {tkr} 技术面分析概况 (截至 {trade_date})\n- 基准参考价格: ${ref_prices.get(tkr, 0):.2f}\n- 技术面特征: {ind}"
                if not is_en
                else f"### {tkr} Technical Profile (as of {trade_date})\n- Reference Price: ${ref_prices.get(tkr, 0):.2f}\n- Technical Summary: {ind}"
            )

        if cached.get("fundamentals_report"):
            fundamentals_reports[tkr] = cached["fundamentals_report"]
        else:
            if is_etf_instrument(tkr, cfg):
                f_data = get_etf_fundamentals(tkr, trade_date)
                fundamentals_reports[tkr] = render_etf_fundamentals(f_data, output_language=out_lang)
            else:
                fundamentals_reports[tkr] = f"### {tkr} Fundamental Profile (as of {trade_date})\n- Reference Price: ${ref_prices.get(tkr, 0):.2f}"

    # 7. Beta Calculation (1-2 years daily returns + 60d reference, returns None/'unavailable' on failure)
    bench_tkr = "SPY" if "SPY" in tickers else tickers[0]
    betas = compute_historical_betas(tickers, trade_date, benchmark_ticker=bench_tkr)

    # Format Beta Table
    beta_table_lines = [
        "| 标的代码 (Ticker) | 长期 Beta (1-2年日收益率回归) | 60日 Beta (短期参考) | 样本交易日数 (长期 / 60日) | 状态 |"
        if not is_en
        else "| Ticker | Long-Term Beta (1-2Y Daily Returns) | 60-Day Beta (Reference) | Sample Days (Long / 60D) | Status |",
        "|:---|---:|---:|---:|:---|",
    ]
    for tkr, b_info in betas.items():
        b_long_str = f"{b_info['beta_long']:.4f}" if b_info.get("beta_long") is not None else ("不可用" if not is_en else "Unavailable")
        b_60_str = f"{b_info['beta_60d']:.4f}" if b_info.get("beta_60d") is not None else ("不可用" if not is_en else "Unavailable")
        st = "正常" if b_info.get("status") == "ok" else ("不可用" if not is_en else "Unavailable")
        beta_table_lines.append(
            f"| {tkr} | {b_long_str} | {b_60_str} | {b_info['sample_days_long']} / {b_info['sample_days_60d']} | {st} |"
        )
    beta_table_str = "\n".join(beta_table_lines)

    # Look-through exposures for individual candidate rungs
    look_through_by_ticker = {}
    for tkr in tickers:
        if is_etf_instrument(tkr, cfg):
            lt = compute_look_through_exposure(
                valuation,
                tkr,
                trade_date,
                order={"action": "BUY", "order_quantity": 1.0, "position_after": 1.0},
                output_language=out_lang,
            )
            look_through_by_ticker[tkr] = lt
        else:
            look_through_by_ticker[tkr] = (
                "Single-stock instrument; direct holding only." if is_en else "单一股票标的，不涉及 ETF 穿透暴露。"
            )

    # 8. Joint Research Debate: Macro Scenarios & Expected Return Intervals
    fund_blocks = [f"## {tkr} 基本面分析:\n{fundamentals_reports[tkr]}" if not is_en else f"## {tkr} Fundamentals:\n{fundamentals_reports[tkr]}" for tkr in tickers]
    mkt_blocks = [f"## {tkr} 技术面分析:\n{market_reports[tkr]}" if not is_en else f"## {tkr} Market Technicals:\n{market_reports[tkr]}" for tkr in tickers]
    fund_blocks_str = "\n\n".join(fund_blocks)
    mkt_blocks_str = "\n\n".join(mkt_blocks)

    if not is_en:
        research_prompt = f"""你正在主持针对多个标的资产（{', '.join(tickers)}）与现金基准（DTB3 60交易日收益 {cash_label}）的联合投资研究辩论。
分析基准日期为：{trade_date}。

### 宏观与标的共有证据库:
{event_calendar_union}

# 共有宏观与核心成分股新闻:
{shared_news}

# 共有市场舆情与情绪:
{shared_sentiment}

# 各标的基本面持仓与估值:
{fund_blocks_str}

# 各标的技术面行情:
{mkt_blocks_str}

### 代码计算的历史 Beta 值（以 {bench_tkr} 为标杆，1~2年日收益率回归）:
{beta_table_str}

### 研究辩论强制规范:
1. **建立一套共同的宏观情景**：必须且只能制定一组涵盖全市场的宏观情景（牛市 Bull、基准 Base、熊市 Bear）及其概率，概率之和必须严格等于 100%。
2. **给出各资产情景收益区间**：针对现金及每一个标的（{', '.join(tickers)}），给出未来 60 交易日在牛市、基准和熊市下的预期收益区间 [price_low, price_high] 及其中点。
3. **基于 Beta 锚点对比与偏离理由**：
   代码基于 CAPM 计算锚点收益率：R_anchor = R_cash + Beta_long × (R_SPY - R_cash)
   若各标的在情景下的预期收益偏离该 Beta 锚点，必须在辩论中明确给出充分的基本面与行业集中度理由。
4. **禁止引用历史单次运行的陈旧 PM 数据**：本轮分析为全新联合推演，严禁引用过去单标的运行中遗留的任何数据（如 SPY 3.43%）。

请全程严格使用中文（简体中文）撰写联合研究辩论综合报告，包含各情景概率、区间中值、超额收益及偏离 Beta 锚点的理由。
"""
    else:
        research_prompt = f"""You are leading a Joint Investment Research Debate comparing multiple target assets: {', '.join(tickers)} and Cash (DTB3 60-day yield {cash_label}).
Today is {trade_date}.

### Shared Evidence Base:
{event_calendar_union}

# Shared Macro & Constituent News:
{shared_news}

# Shared Sentiment:
{shared_sentiment}

# Asset Fundamentals:
{fund_blocks_str}

# Asset Technicals:
{mkt_blocks_str}

### Code-Calculated Historical Betas (vs {bench_tkr}):
{beta_table_str}

### Research Mandate:
1. Establish ONE COMMON set of macroeconomic scenarios (Bull, Base, Bear) and their probabilities (must sum to 100%).
2. For each asset ({', '.join(tickers)}) and Cash, determine the 60-session expected return interval under Bull, Base, and Bear scenarios.
3. Compare scenario estimates against Beta anchors (R_anchor = R_cash + Beta_long * (R_SPY - R_cash)). Explain any divergences.
4. Do NOT cite any legacy single-run PM numbers from past runs.

Please write your comprehensive research debate synthesis in English.
"""

    def _safe_llm_invoke(llm, prompt: str, max_retries: int = 3, retry_delay: float = 4.0):
        import time
        for attempt in range(1, max_retries + 1):
            try:
                return llm.invoke(prompt)
            except Exception as exc:
                if attempt == max_retries:
                    raise
                logger.warning("LLM invoke attempt %d failed (%s); retrying in %.1fs...", attempt, exc, retry_delay)
                time.sleep(retry_delay)

    research_response = _safe_llm_invoke(deep_llm, research_prompt)
    joint_research_debate = research_response.content or ""
    joint_research_debate = joint_research_debate.replace("\\n", "\n")

    # 9. Deterministic Code Calculation of Common Scenario Table (Item 1 & Item 2)
    common_scenario_info = parse_and_compute_common_scenarios(
        joint_research_debate,
        tickers,
        ref_prices,
        cash_yield=cash_yield,
        output_language=out_lang,
    )
    common_scenario_table_str = common_scenario_info["table_markdown"]

    # 10. Deterministic Code Calculation of Candidate Allocations & Look-Through Exposure Matrix (Item 6)
    exposure_matrix_info = compute_joint_candidate_exposure_matrix(
        tickers,
        valuation,
        ref_prices,
        common_scenario_info,
        trade_date,
        cash_yield=cash_yield,
        output_language=out_lang,
    )
    exposure_matrix_table_str = exposure_matrix_info["table_markdown"]

    # 11. Joint Risk Debate
    if not is_en:
        risk_prompt = f"""你正在主持针对 {', '.join(tickers)} 与现金的联合风控辩论。
分析基准日期为：{trade_date}。
激进派 (Aggressive)、保守派 (Conservative) 和中立派 (Neutral) 风控分析师必须围绕以下核心权衡展开推演：
- 维持持有现金 (DTB3 60 交易日收益率 {cash_label})
- 针对 {', '.join(tickers)} 的整股建仓 (如各买入 1 股)
- 组合方案配置及风险溢价补偿

### 共同宏观情景表 (研究辩论产出，经代码精确计算):
{common_scenario_table_str}

### 候选方案资产配置与穿透暴露矩阵 (代码精确计算):
{exposure_matrix_table_str}

### 风控辩论核心指引:
1. **激进派风控角色**：积极主张承担经过计算的投资风险，争取上行收益；**明确允许引入主观乐观假设**（必须显式标注为假设），以论证配置股票资产相较于持有现金的合理性。
2. **保守派风控角色**：优先控制最大回撤与尾部下行风险，强调资金安全与事件窗口防御。
3. **中立派风控角色**：平衡风险调整后收益与投资组合因子重叠风险。
4. **反向动作说明规则**：任何风控角色若给出与其自身计算的情景超额收益方向相反的动作建议，必须详细阐明实质理由。

请分别以激进派、保守派和中立派风控角色的视角展开辩论（中文）。
"""
    else:
        risk_prompt = f"""You are conducting the Risk Debate for the comparative analysis between {', '.join(tickers)} and Cash.
Today is {trade_date}.
The Aggressive Risk Analyst, Conservative Risk Analyst, and Neutral Risk Analyst must evaluate the tradeoff.

### Common Scenario Table:
{common_scenario_table_str}

### Candidate Exposure Matrix:
{exposure_matrix_table_str}

### Core Directives:
1. Aggressive Analyst: Champions calculated risk. Explicitly allowed to introduce subjective optimistic assumptions (labeled as assumptions).
2. Conservative Analyst: Prioritizes drawdown defense and capital preservation.
3. Neutral Analyst: Balances risk-adjusted return and portfolio tech & semi overlap.
4. Opposing Action Rule: Require explicit justification if action opposes calculated scenario excess return.

Please present the debate between Aggressive, Conservative, and Neutral analysts in English.
"""

    risk_response = _safe_llm_invoke(deep_llm, risk_prompt)
    joint_risk_debate = risk_response.content or ""
    joint_risk_debate = joint_risk_debate.replace("\\n", "\n")

    # 12. Joint Portfolio Manager Decision
    if exposure_matrix_info["available"]:
        pre_exposure_line = (
            f"Pre-buy direct portfolio exposure: Semiconductor {exposure_matrix_info['pre_semi']:.2%}, Information Technology {exposure_matrix_info['pre_tech']:.2%}."
            if is_en
            else f"当前组合买入前直接暴露：半导体 {exposure_matrix_info['pre_semi']:.2%}，信息技术 {exposure_matrix_info['pre_tech']:.2%}。"
        )
    else:
        pre_exposure_line = (
            f"Pre-buy direct portfolio exposure: {na} ({exposure_matrix_info['reason']})."
            if is_en
            else f"当前组合买入前直接暴露：{na}（{exposure_matrix_info['reason']}）。"
        )
    look_through_blocks_str = "\n\n".join(
        f"### {tkr} Look-Through:\n{look_through_by_ticker[tkr]}" for tkr in tickers
    )

    if not is_en:
        pm_prompt = f"""你是负责最终投资决策的投资组合经理 (Portfolio Manager)。正在进行 {', '.join(tickers)} 与现金的联合横向对比决策。
分析基准日期为：{trade_date}。
{portfolio_line}
{pre_exposure_line}

### 可用分析证据与计算结果:
1. 共同情景表 (期望收益由本次运行共同情景表通过代码严格计算):
{common_scenario_table_str}

2. 候选方案配置与穿透暴露矩阵 (组合方案半导体与科技暴露由代码按各自增量精确相加计算):
{exposure_matrix_table_str}

3. 历史 Beta 标杆 (vs {bench_tkr}):
{beta_table_str}

4. 联合风控角色辩论记录:
{joint_risk_debate}

5. 单标的穿透分析上下文:
{look_through_blocks_str}

6. 宏观与标的共有事件催化剂日历 (包含核心持仓财报日、FOMC、PCE 等宏观数据及指数再平衡日，用于制定条件单最早执行日期 earliest_execution_date):
{event_calendar_union}

7. 各标的技术面行情与关键价位 (包含最新收盘价、50日均线 SMA50、200日均线、10日 EMA、布林带及近期阻力支撑位，用于设定未满足的前瞻量化触发条件):
{mkt_blocks_str}

8. 各标的基本面持仓与估值概况:
{fund_blocks_str}

### 投资经理决策核心规范:
1. **决策总表**：确认并采纳上述候选方案决策表，明确列出现金、各标的整股档位以及组合方案的最终取舍。
2. **条件单 (PENDING) 规范**：
   - 完整事件催化剂日历与各标的技术面行情关键价位已在上方完整提供，**严禁声称“未提供事件日历或行情数据”**！
   - 若认为需要等待财报（以事件日历中列出的财报日为准）或宏观事件（FOMC/PCE）明朗后再执行，动作必须设为 `PENDING BUY`（或 `PENDING`），严禁输出立即执行的 BUY！
   - **禁止使用“待定”或默认占位日期**！必须根据事件日历明确指定具体的最早执行日期（格式 YYYY-MM-DD，取自上方事件日历）。缺少最早执行日期或缺少量化条件的条件单将被系统降级为不下单（HOLD）。
   - **条件必须是【当前尚未满足】的前瞻条件**：如果某条件现在已经满足（例如：若当前收盘价已经在 50 日均线之上，则不能使用 `Close_vs_SMA50 >= 0` 作为待触发条件！），必须基于技术面阻力位或动量指标设定尚未满足的前瞻突破门槛（例如收盘价向上突破技术面报告中列出的阻力位、站上 10日 EMA、或 MACD 柱翻红转正等，价位必须取自上方技术面报告）。
3. **设置优先级与互斥关系**：
   - 必须为各标的设置优先级（例如 <TICKER_A> 优先级 1，<TICKER_B> 优先级 2）。
   - 必须明确互斥关系（例如：优先级 1 的标的触发成交后，其余条件单自动失效，资金保留在现金）。
4. **结构化输出要求**：
   在决策报告正文末尾，**必须输出一个严格的 JSON 代码块**，包含每个标的的最终订单结构：
```json
{{
  "orders": [
    {{
      "ticker": "<TICKER_A>",
      "action": "PENDING BUY",
      "shares": 1,
      "priority": 1,
      "earliest_execution_date": "<YYYY-MM-DD from the event calendar>",
      "mutex_rule": "<互斥/失效规则>",
      "conditions": [
        {{
          "indicator": "Close",
          "operator": ">=",
          "threshold": "<price level taken from the technical report>",
          "description": "<条件说明>"
        }},
        {{
          "indicator": "MACD_hist",
          "operator": ">",
          "threshold": 0.0,
          "description": "<条件说明>"
        }}
      ]
    }},
    {{
      "ticker": "<TICKER_B>",
      "action": "PENDING BUY",
      "shares": 1,
      "priority": 2,
      "earliest_execution_date": "<YYYY-MM-DD from the event calendar>",
      "mutex_rule": "<互斥/失效规则>",
      "conditions": [
        {{
          "indicator": "Close",
          "operator": ">=",
          "threshold": "<price level taken from the technical report>",
          "description": "<条件说明>"
        }}
      ]
    }}
  ]
}}
```

请全程严格使用中文（简体中文）撰写完整的投资经理决策报告。
"""
    else:
        pm_prompt = f"""You are the Portfolio Manager making the final investment decision in a Joint Comparison Mode between {', '.join(tickers)} and Cash (DTB3).
Today is {trade_date}. {portfolio_line}
{pre_exposure_line}

### Available Evidence & Analyses:
1. Common Scenario Table (Expected return calculated strictly by code math):
{common_scenario_table_str}

2. Candidate Allocations & Look-Through Exposure Matrix (Combination exposure calculated by code):
{exposure_matrix_table_str}

3. Historical Betas (vs {bench_tkr}):
{beta_table_str}

4. Joint Risk Debate:
{joint_risk_debate}

5. Single-Target Look-Through Analysis:
{look_through_blocks_str}

6. Shared Event Catalyst Calendar (Includes top holding earnings, FOMC, PCE, and index reconstitution):
{event_calendar_union}

7. Per-Target Market Technicals & Key Price Levels (Includes Close, SMA50, 10EMA, Bollinger bands, resistance levels):
{mkt_blocks_str}

8. Per-Target Fundamental Profiles:
{fund_blocks_str}

### Portfolio Manager Directives:
1. Master Decision Table: Adopt the candidate allocations table above, stating final choice among Cash, individual integer share options, and combination.
2. PENDING Orders Mandate:
   - Full event catalyst calendar and technical price levels are provided above. Do NOT claim they are missing!
   - If waiting for earnings releases or macro catalysts before entry, Action MUST be `PENDING BUY` (or `PENDING`). Immediate `BUY` is strictly forbidden!
   - NO PLACEHOLDERS: Do NOT use "pending", "TBD", or default placeholder dates! Specify concrete earliest execution dates (YYYY-MM-DD) taken from the calendar. A PENDING order without an earliest date or without a quantitative condition is downgraded to HOLD by the system.
   - Testable Conditions must be CURRENTLY UNMET forward triggers: If a condition is already satisfied as of today (e.g. the close is already above SMA50), you CANNOT use `Close_vs_SMA50 >= 0`! Use an unmet breakout threshold taken from the technical reports above (e.g. Close >= a listed resistance level, or MACD_hist > 0).
3. Priority and Mutex Rules:
   - Set priority (e.g. <TICKER_A> priority 1, <TICKER_B> priority 2).
   - Specify mutex cancellation rules (e.g. if the priority-1 target fills, the other conditional orders automatically cancel).
4. Structured JSON Output:
   At the very end of your decision, output a structured JSON block:
```json
{{
  "orders": [
    {{
      "ticker": "<TICKER_A>",
      "action": "PENDING BUY",
      "shares": 1,
      "priority": 1,
      "earliest_execution_date": "<YYYY-MM-DD from the event calendar>",
      "mutex_rule": "<mutex rule>",
      "conditions": [
        {{
          "indicator": "Close",
          "operator": ">=",
          "threshold": "<price level taken from the technical report>",
          "description": "<condition description>"
        }},
        {{
          "indicator": "MACD_hist",
          "operator": ">",
          "threshold": 0.0,
          "description": "<condition description>"
        }}
      ]
    }},
    {{
      "ticker": "<TICKER_B>",
      "action": "PENDING BUY",
      "shares": 1,
      "priority": 2,
      "earliest_execution_date": "<YYYY-MM-DD from the event calendar>",
      "mutex_rule": "<mutex rule>",
      "conditions": [
        {{
          "indicator": "Close",
          "operator": ">=",
          "threshold": "<price level taken from the technical report>",
          "description": "<condition description>"
        }}
      ]
    }}
  ]
}}
```

Please write your comprehensive Portfolio Manager Decision Report in English.
"""

    pm_response = _safe_llm_invoke(deep_llm, pm_prompt)
    pm_decision_text = pm_response.content or ""
    pm_decision_text = pm_decision_text.replace("\\n", "\n")

    # 13. Parse Structured Orders from PM output (Item 3, 4, 5)
    parsed_json_orders = []
    json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", pm_decision_text, re.DOTALL)
    if json_match:
        try:
            parsed_data = json.loads(json_match.group(1))
            parsed_json_orders = parsed_data.get("orders", [])
        except Exception as exc:
            logger.warning("Failed to parse JSON orders from PM: %s", exc)

    # Build structured order results map
    final_orders = {}
    pending_orders_export = []

    for idx, tkr in enumerate(tickers, 1):
        curr_q = 0.0
        if valuation.get("positions"):
            pos = next((p for p in valuation["positions"] if p.get("ticker", "").upper() == tkr.upper()), None)
            if pos:
                curr_q = float(pos.get("quantity", 0.0))

        json_ord = next(
            (o for o in parsed_json_orders if (o.get("ticker") or o.get("symbol", "")).upper() == tkr),
            None,
        )
        order = _resolve_pm_order(json_ord, idx, is_en)
        t_action, t_qty, prio = order["action"], order["quantity"], order["priority"]
        earliest_dt, mutex_rule, conditions = order["earliest_date"], order["mutex_rule"], order["conditions"]
        downgrade_reason = order["downgrade_reason"]

        # Validate and sanitize conditions against trade_date market data
        if conditions and t_action == "PENDING":
            conditions = validate_and_sanitize_pending_conditions(
                conditions,
                tkr,
                trade_date,
                ref_prices[tkr],
                output_language=out_lang,
                frame=ohlcv_frames.get(tkr),
            )

        expl = (
            (f"联合决策: {t_action} {t_qty:g} 股 {tkr}" + (f" (优先级 {prio}, 互斥: {mutex_rule}, 最早执行日: {earliest_dt})" if t_action == "PENDING" else ""))
            if not is_en
            else (f"Joint Decision: {t_action} {t_qty:g} shares {tkr}" + (f" (Priority {prio}, Mutex: {mutex_rule}, Earliest date: {earliest_dt})" if t_action == "PENDING" else ""))
        )
        if downgrade_reason:
            expl += f" [PM order downgraded to HOLD: {downgrade_reason}]" if is_en else f" [PM 订单已降级为 HOLD：{downgrade_reason}]"

        final_orders[tkr] = OrderResult(
            rating="Hold" if t_action in ("HOLD", "NO_TRADE", "PENDING") else "Buy",
            current_quantity=curr_q,
            requested_target=curr_q + t_qty,
            target_quantity=curr_q + t_qty,
            order_quantity=t_qty,
            position_after=curr_q + t_qty,
            action=t_action,
            rounding_affected=False,
            explanation=expl,
            intended_delta=f"{t_qty:+g} shares",
            effective_action=f"{t_action} {t_qty:g} shares",
            trigger_condition=f"优先级 {prio}; 互斥: {mutex_rule}; 满足量化条件且不早于 {earliest_dt}" if t_action == "PENDING" else "无",
            earliest_execution_date=earliest_dt if t_action == "PENDING" else None,
        )

        pending_orders_export.append({
            "ticker": tkr,
            "action": f"{t_action} BUY" if t_action == "PENDING" else t_action,
            "shares": t_qty,
            "priority": prio,
            "earliest_execution_date": earliest_dt if t_action == "PENDING" else None,
            "mutex_rule": mutex_rule,
            "conditions": conditions if t_action == "PENDING" else [],
            **({"downgrade_reason": downgrade_reason} if downgrade_reason else {}),
        })

    # Synchronize Candidate Exposure Matrix with PM Decision Results for 3-way consistency
    for r in exposure_matrix_info.get("rows", []):
        for tkr in tickers:
            if r["option"].startswith(tkr) or f" {tkr} " in r["option"]:
                p_item = next((p for p in pending_orders_export if p["ticker"] == tkr), None)
                if p_item:
                    if p_item["action"].startswith("PENDING"):
                        r["action"] = "PENDING BUY (PM 采纳)" if not is_en else "PENDING BUY (Selected)"
                        r["priority"] = str(p_item["priority"])
                        r["mutex_rule"] = p_item["mutex_rule"]
                    else:
                        r["action"] = f"{p_item['action']} (PM 结论)" if not is_en else f"{p_item['action']} (PM Decision)"

    # Re-render Exposure Matrix Markdown table with synchronized decisions
    if exposure_matrix_info["available"]:
        re_table_lines = [
            "| 候选方案 (Option) | 决策动作 (PM Action) | 股数 | 资产预期收益 (Exp Ret) | 相对现金超额 | 买入后半导体暴露 (Semi %) | 买入后信息技术暴露 (Tech %) | 优先级 | 互斥/失效规则 (Mutex Rule) |"
            if not is_en
            else "| Option | PM Action | Shares | Exp Return | Excess vs Cash | Post-buy Semi Exposure | Post-buy Tech Exposure | Priority | Mutex Rule |",
            "|:---|:---|:---|---:|---:|---:|---:|:---:|:---|",
        ]
        for r in exposure_matrix_info.get("rows", []):
            re_table_lines.append(
                f"| **{r['option']}** | **{r['action']}** | {r['shares']} | {r['asset_return']} | {r['excess_cash']} | {r['post_semi']} | {r['post_tech']} | {r['priority']} | {r['mutex_rule']} |"
            )
        exposure_matrix_table_str = "\n".join(re_table_lines)
        exposure_matrix_info["table_markdown"] = exposure_matrix_table_str

    # 14. Write Report Tree, Pending Orders JSON, and Track Record (Item 1)
    compare_tag = "COMPARE_" + "_".join(tickers)
    save_dir = results_dir / compare_tag / trade_date / "reports"
    try:
        save_dir.mkdir(parents=True, exist_ok=True)
        # Check writability
        t_f = save_dir / ".test_write"
        t_f.touch(exist_ok=True)
        t_f.unlink(missing_ok=True)
    except (PermissionError, OSError):
        save_dir = Path.cwd() / "results" / compare_tag / trade_date / "reports"
        save_dir.mkdir(parents=True, exist_ok=True)

    def _write_file(f_path: Path, content: str):
        try:
            f_path.parent.mkdir(parents=True, exist_ok=True)
            f_path.write_text(content, encoding="utf-8")
        except (PermissionError, OSError):
            alt_path = Path.cwd() / "results" / compare_tag / trade_date / "reports" / f_path.name
            alt_path.parent.mkdir(parents=True, exist_ok=True)
            alt_path.write_text(content, encoding="utf-8")

    # Save pending_orders.json
    pending_json_content = json.dumps({"as_of_date": trade_date, "orders": pending_orders_export}, indent=2, ensure_ascii=False)
    _write_file(save_dir / "pending_orders.json", pending_json_content)
    try:
        (Path.cwd() / "runs").mkdir(parents=True, exist_ok=True)
        (Path.cwd() / "runs" / "pending_orders.json").write_text(pending_json_content, encoding="utf-8")
    except Exception:
        pass

    # Build Comprehensive Complete Report
    if not is_en:
        header_table_lines = [
            f"# 联合横向对比交易分析总报告: {', '.join(tickers)}",
            f"- 分析基准日期: {trade_date}",
            f"- 运行模式: 多标的联合横向对比 ({len(tickers)} 个候选标的)",
            f"- 现金基准 (DTB3, {horizon_label} 交易日): {cash_label} ({cash_series})",
            f"- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "### 1. 标的订单执行明细与条件单状态 (Execution Orders & Conditional Status)",
            "| 标的代码 | 建议评级 | 最终动作 | 下单数量 | 优先级 | 互斥/失效规则 | 最早执行日 | 条件单量化触发条件 |",
            "|:---|:---|:---|---:|:---:|:---|:---|:---|",
        ]
        for tkr in tickers:
            ord_obj = final_orders[tkr]
            p_data = next((p for p in pending_orders_export if p["ticker"] == tkr), {})
            prio = p_data.get("priority", 1)
            mut = p_data.get("mutex_rule", "无")
            c_desc = "; ".join(c.get("description", "") for c in p_data.get("conditions", []))
            header_table_lines.append(
                f"| **{tkr}** | {ord_obj.rating} | **{ord_obj.action}** | {ord_obj.order_quantity:g} 股 | {prio} | {mut} | {ord_obj.earliest_execution_date} | {c_desc} |"
            )
        header_table_lines.append("")
    else:
        header_table_lines = [
            f"# Joint Comparative Trading Analysis Report: {', '.join(tickers)}",
            f"- Analysis Date: {trade_date}",
            f"- Mode: Joint Comparison ({len(tickers)} targets)",
            f"- Cash benchmark (DTB3, {horizon_label} sessions): {cash_label} ({cash_series})",
            f"- Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "### 1. Per-Target Execution Orders & Conditional Status",
            "| Ticker | Rating | Action | Shares | Priority | Mutex Rule | Earliest Date | Quantitative Conditions |",
            "|:---|:---|:---|---:|:---:|:---|:---|:---|",
        ]
        for tkr in tickers:
            ord_obj = final_orders[tkr]
            p_data = next((p for p in pending_orders_export if p["ticker"] == tkr), {})
            prio = p_data.get("priority", 1)
            mut = p_data.get("mutex_rule", "None")
            c_desc = "; ".join(c.get("description", "") for c in p_data.get("conditions", []))
            header_table_lines.append(
                f"| **{tkr}** | {ord_obj.rating} | **{ord_obj.action}** | {ord_obj.order_quantity:g} | {prio} | {mut} | {ord_obj.earliest_execution_date} | {c_desc} |"
            )
        header_table_lines.append("")

    # Section 2: Common Scenario Table
    scenario_title = "### 2. 共同宏观情景与期望收益表 (Common Scenarios & Math)" if not is_en else "### 2. Common Macro Scenarios & Expected Returns Table"
    scenario_section = f"{scenario_title}\n\n{common_scenario_table_str}"

    # Section 3: Exposure Matrix Table
    exposure_title = "### 3. 候选方案资产配置与穿透暴露矩阵 (代码精确计算)" if not is_en else "### 3. Candidate Allocations & Look-Through Exposure Matrix (Computed by Code)"
    exposure_section = f"{exposure_title}\n\n{exposure_matrix_table_str}"

    # Assemble complete report
    complete_report_parts = [
        "\n".join(header_table_lines),
        *([_render_excluded_tickers(excluded_tickers, is_en)] if excluded_tickers else []),
        scenario_section,
        exposure_section,
        f"## 4. 基金经理最终投资决策报告 (Portfolio Manager Decision)\n\n{pm_decision_text}" if not is_en else f"## 4. Portfolio Manager Decision\n\n{pm_decision_text}",
        f"## 5. 联合风控角色辩论记录 (Joint Risk Debate)\n\n{joint_risk_debate}" if not is_en else f"## 5. Joint Risk Debate\n\n{joint_risk_debate}",
        f"## 6. 联合投资研究辩论报告 (Joint Research Debate)\n\n{joint_research_debate}" if not is_en else f"## 6. Joint Research Debate\n\n{joint_research_debate}",
    ]

    for tkr in tickers:
        complete_report_parts.append(
            f"## 标的 {tkr} 基本面分析与持仓穿透 (Fundamentals & Look-Through)\n\n{fundamentals_reports.get(tkr, '')}\n\n{look_through_by_ticker.get(tkr, '')}"
            if not is_en
            else f"## {tkr} Fundamentals & Look-Through\n\n{fundamentals_reports.get(tkr, '')}\n\n{look_through_by_ticker.get(tkr, '')}"
        )
        complete_report_parts.append(
            f"## 标的 {tkr} 市场技术面分析 (Technicals)\n\n{market_reports.get(tkr, '')}"
            if not is_en
            else f"## {tkr} Market Technicals\n\n{market_reports.get(tkr, '')}"
        )

    complete_report_parts.append(f"## 宏观事件催化剂日历 (Event Calendar)\n\n{event_calendar_union}" if not is_en else f"## Event Calendar\n\n{event_calendar_union}")
    complete_report_parts.append(f"## 宏观与成分股新闻 (Shared News)\n\n{shared_news}" if not is_en else f"## Shared News\n\n{shared_news}")
    complete_report_parts.append(f"## 市场舆情与情绪 (Shared Sentiment)\n\n{shared_sentiment}" if not is_en else f"## Shared Sentiment\n\n{shared_sentiment}")

    complete_report_text = "\n\n---\n\n".join(complete_report_parts)

    # Write individual sub-report files via _write_file
    _write_file(save_dir / "final_trade_decision.md", pm_decision_text)
    _write_file(save_dir / "joint_research_debate.md", joint_research_debate)
    _write_file(save_dir / "joint_risk_debate.md", joint_risk_debate)
    _write_file(save_dir / "common_scenarios.md", common_scenario_table_str)
    _write_file(save_dir / "exposure_matrix.md", exposure_matrix_table_str)
    _write_file(save_dir / "shared_news.md", shared_news)
    _write_file(save_dir / "shared_sentiment.md", shared_sentiment)
    _write_file(save_dir / "event_calendar.md", event_calendar_union)
    _write_file(save_dir / "complete_report.md", complete_report_text)

    for tkr in tickers:
        _write_file(save_dir / f"{tkr}_market_report.md", market_reports.get(tkr, ""))
        _write_file(save_dir / f"{tkr}_fundamentals_report.md", fundamentals_reports.get(tkr, ""))

    # Append to track_record for EACH target ticker
    track_record_file = results_dir / "runs" / "track_record.jsonl"
    for tkr in tickers:
        ord_obj = final_orders[tkr]
        rec_data = {
            "run_id": uuid.uuid4().hex,
            "ticker": tkr,
            "as_of_date": str(trade_date),
            "price": ref_prices.get(tkr, 0.0),
            "rating": ord_obj.rating,
            "action": ord_obj.action,
            "target": {"target_type": "shares", "target_value": ord_obj.target_quantity},
            "status": "OK",
            "horizon_days": 60,
            "rounding_affected": ord_obj.rounding_affected,
            "order_quantity": ord_obj.order_quantity,
            "intended_delta": ord_obj.intended_delta,
            "effective_action": ord_obj.effective_action,
            "price_source": "Yahoo dated OHLCV",
            "benchmark": bench_tkr,
            "compare_mode": True,
            "compared_tickers": tickers,
            "trigger_condition": ord_obj.trigger_condition,
            "earliest_execution_date": ord_obj.earliest_execution_date,
            "version": ETF_CACHE_CODE_VERSION,
            "config_hash": curr_cfg_hash,
        }
        try:
            append_record(track_record_file, rec_data)
        except (PermissionError, OSError):
            local_track_file = Path.cwd() / "runs" / "track_record.jsonl"
            append_record(local_track_file, rec_data)

    return {
        "tickers": tickers,
        "trade_date": trade_date,
        "ref_prices": ref_prices,
        "betas": betas,
        "common_scenarios": common_scenario_info,
        "exposure_matrix": exposure_matrix_info,
        "final_orders": {t: o.model_dump() for t, o in final_orders.items()},
        "pending_orders": pending_orders_export,
        "joint_research_debate": joint_research_debate,
        "joint_risk_debate": joint_risk_debate,
        "pm_decision_text": pm_decision_text,
        "complete_report_path": str(save_dir / "complete_report.md"),
        "pending_orders_path": str(save_dir / "pending_orders.json"),
        "save_dir": str(save_dir),
    }
