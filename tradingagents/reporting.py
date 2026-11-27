"""Reusable report-tree writer shared by the CLI and the programmatic API.

Writes a run's per-section markdown (analysts, research, trading, risk,
portfolio) plus a consolidated ``complete_report.md`` under ``save_path``. The
CLI and ``TradingAgentsGraph.save_reports`` both call this, so a headless / API
run produces the same on-disk report tree a CLI run does.
"""

from collections.abc import Sequence
from datetime import datetime
from html import escape
from pathlib import Path

from tradingagents.agents.rating import run_rating
from tradingagents.agents.tool_audit import sanitize_audit_text, sort_audit_records


def analyst_names(keys) -> list[str]:
    """The analysts as users select them: the sentiment analyst's key is "social"."""
    return ["sentiment" if key == "social" else key for key in keys or []]


def format_shares(n: float | int | str) -> str:
    """Format share counts with correct singular/plural grammar."""
    import math
    try:
        val = float(n)
        if math.isclose(abs(val), 1.0, abs_tol=1e-5):
            return "1 share"
        clean = "0" if abs(val) < 1e-7 else f"{val:g}"
        return f"{clean} shares"
    except (ValueError, TypeError):
        return f"{n} shares"


def build_multi_run_summary(run_records: list[dict]) -> tuple[bool, str]:
    """Aggregate rating, target, and effective action distributions across N runs.

    If results diverge, label as '临界决策，低置信度' and list individual run results in a table.
    """
    from collections import Counter
    total_runs = len(run_records)
    if total_runs <= 1:
        return False, ""

    ratings = [r.get("rating", "UNKNOWN") for r in run_records]
    targets = [r.get("target", "UNKNOWN") for r in run_records]
    actions = [r.get("effective", r.get("action", "UNKNOWN")) for r in run_records]

    r_counts = Counter(ratings)
    t_counts = Counter(targets)
    a_counts = Counter(actions)

    is_divergent = len(r_counts) > 1 or len(t_counts) > 1 or len(a_counts) > 1

    r_dist = ", ".join(f"{k}: {v}次 ({v/total_runs:.0%})" for k, v in r_counts.items())
    t_dist = ", ".join(f"{k}: {v}次 ({v/total_runs:.0%})" for k, v in t_counts.items())
    a_dist = ", ".join(f"{k}: {v}次 ({v/total_runs:.0%})" for k, v in a_counts.items())

    if is_divergent:
        header_alert = (
            f"> [!WARNING]\n"
            f"> **临界决策，低置信度**\n"
            f">\n"
            f"> 在 {total_runs} 次独立运行中，评级、目标或执行决策出现分歧：\n"
            f"> - **评级分布**: {r_dist}\n"
            f"> - **目标分布**: {t_dist}\n"
            f"> - **执行动作分布**: {a_dist}\n"
        )
    else:
        header_alert = (
            f"> [!NOTE]\n"
            f"> **高置信度 (多轮运行结果一致)**\n"
            f">\n"
            f"> 在 {total_runs} 次独立运行中，评级与操作方向 100% 一致：\n"
            f"> - **评级分布**: {r_dist}\n"
            f"> - **目标分布**: {t_dist}\n"
            f"> - **执行动作分布**: {a_dist}\n"
        )

    table_lines = [
        "### 多轮运行明细对比 (Multi-Run Breakdown)",
        "",
        "| 运行序号 | 意图评级 (Rating) | 目标配置 (Target) | 实际动作 (Effective Action) | 执行股数 | 执行后持仓 |",
        "|:---|:---|:---|:---|---:|---:|",
    ]
    for r in run_records:
        idx = r.get("run_idx", "?")
        rat = r.get("rating", "-")
        tgt = r.get("target", "-")
        act = r.get("effective", r.get("action", "-"))
        qty = r.get("order_quantity", 0)
        pos = r.get("pos_after", "-")
        table_lines.append(f"| Run {idx} | {rat} | {tgt} | {act} | {qty} | {pos} |")

    full_summary = header_alert + "\n" + "\n".join(table_lines) + "\n\n"
    return is_divergent, full_summary


def render_quantitative_diagnostics(diagnostics: dict | None) -> str:
    """Render values captured at run start. Shared by both report formats."""
    heading = "## Quantitative Risk & Return Summary (Code-Owned)"
    if not diagnostics or diagnostics.get("status") == "unavailable":
        reason = (diagnostics or {}).get("reason") or "No diagnostics were recorded for this run."
        return f"{heading}\n\nUnavailable — {reason}"

    def percent(key):
        value = diagnostics.get(key)
        return f"{value:.2f}%" if value is not None else "unavailable"

    drawdown = diagnostics["max_drawdown"]
    drawdown_text = f"{drawdown['depth_pct']:.2f}%"
    if drawdown["trough_date"]:
        recovery = drawdown["recovery_date"] or "not recovered by end of coverage"
        drawdown_text += f" ({drawdown['peak_date']} to {drawdown['trough_date']}, recovery {recovery})"
    lines = [
        heading, "",
        f"- Price basis: {diagnostics['price_basis']}",
        f"- Coverage: {diagnostics['coverage_from']} to {diagnostics['coverage_through']} "
        f"(cutoff {diagnostics['cutoff_date']}, latest bar {diagnostics['latest_bar_revision']})",
        f"- Sample: {diagnostics['observations']} closes, {diagnostics['valid_adjacent_returns']} adjacent returns, "
        f"{diagnostics['missing_sessions']} missing sessions, "
        f"{diagnostics['skipped_cross_gap_returns']} returns across gaps excluded",
        f"- Retrieval (UTC): started {diagnostics['request_started_utc']}, finished {diagnostics['fetched_at_utc']}",
        f"- Total return: {percent('total_return_pct')}",
        f"- Annualized return: {percent('annualized_return_pct')}",
        f"- Annualized volatility: {percent('annualized_volatility_pct')}",
        f"- Maximum drawdown: {drawdown_text}",
        *[f"- {note}" for note in diagnostics['notes']],
    ]
    return "\n".join(lines)


def _header(ticker: str, final_state: dict, settings: dict | None) -> str:
    """The report's title and what produced it: analysis date, version, models, analysts, vendors."""
    lines = [f"# Trading Analysis Report: {ticker}", ""]
    if final_state.get("trade_date"):
        lines.append(f"- Analysis date: {final_state['trade_date']}")
    if final_state.get("run_started_at"):
        lines.append(f"- Run started: {final_state['run_started_at']}")
    lines.append(f"- Report rendered: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    reference = final_state.get("reference_price_info") or {}
    if reference.get("degraded") and reference.get("degradation_note"):
        lines += ["", "> [!WARNING]", f"> **{reference['degradation_note']}**", ""]
    if reference.get("price") is not None:
        lines.append(
            f"- Reference price (unified, last completed close): ${reference['price']:,.2f} "
            f"on {reference.get('price_date')}"
        )
    if reference.get("intraday_price") is not None:
        lines.append(
            f"- Intraday price (reference only, excluded from calculations): "
            f"${reference['intraday_price']:,.2f} on {reference.get('intraday_date')}"
        )
    intended_rating = run_rating(final_state)
    dec = final_state.get("final_decision") or {}

    order = final_state.get("final_order") or {}
    action = order.get("action", "?")
    raw_qty = order.get("order_quantity", 0)
    try:
        qty_val = float(raw_qty)
        clean_qty = "0" if abs(qty_val) < 1e-7 else f"{qty_val:g}"
    except (ValueError, TypeError):
        clean_qty = str(raw_qty)

    pos_after = order.get("position_after")
    pos_str = f" (position after: {format_shares(pos_after)})" if pos_after is not None else ""
    effective_decision = f"{action} {format_shares(clean_qty)}{pos_str}".strip()

    req_target = order.get("requested_target")
    is_rounding_affected = bool(order.get("rounding_affected"))
    if (
        req_target is not None
        and pos_after is not None
        and abs(float(req_target) - float(pos_after)) > 1e-5
    ):
        is_rounding_affected = True
    order["rounding_affected"] = is_rounding_affected

    divergence_note = ""
    if is_rounding_affected and (
        (intended_rating in {"Underweight", "Sell"} and action in {"HOLD", "NO_TRADE"})
        or (intended_rating in {"Buy", "Overweight"} and action in {"HOLD", "NO_TRADE"})
    ):
        lang = str(final_state.get("output_language") or (settings or {}).get("output_language") or "zh-CN").lower()
        if lang.startswith("en"):
            divergence_note = " [Divergence: Action constrained by whole-share rounding discretion]"
        else:
            divergence_note = " [实际决策受整股取整限制与意图评级不符]"

    intended_delta = order.get("intended_delta") or final_state.get("intended_delta")
    if not intended_delta and dec.get("target_value") is not None and dec.get("target_type") == "delta_pct":
        val_pct = float(dec["target_value"])
        intended_delta = f"{val_pct:+.0%}".replace("-", "−")

    parts = [intended_rating]
    if intended_delta and not str(intended_delta).endswith("shares") and not str(intended_delta).endswith("share"):
        parts.append(str(intended_delta))
    if req_target is not None:
        parts.append(f"(target {format_shares(req_target)})")
    elif dec.get("target_value") is not None and dec.get("target_type") == "shares":
        parts.append(f"(target {format_shares(dec['target_value'])})")
    elif dec.get("target_value") is not None and dec.get("target_type"):
        parts.append(f"({dec['target_value']:g} {dec['target_type']})")

    intended_line = " ".join(parts)

    override_badge = " [PM override]" if order.get("pm_override") else ""

    if final_state.get("final_trade_decision"):
        lines.append(f"- Rating: {intended_rating}")
        lines.append(f"- Intended: {intended_line}")
        lines.append(f"- Effective: {effective_decision}{divergence_note}{override_badge}")

    # Risk role inversion alert
    if (final_state.get("risk_debate_state") or {}).get("role_inversion_detected"):
        inv_details = (final_state.get("risk_debate_state") or {}).get("role_inversion_details", "")
        lang = str(final_state.get("output_language") or (settings or {}).get("output_language") or "zh-CN").lower()
        if lang.startswith("en"):
            lines.extend([
                "",
                "> [!WARNING]",
                "> **Risk Debate Role Inversion Warning**",
                "> Inversion detected: Aggressive Risk Analyst recommended lower target exposure than Conservative Risk Analyst. Assess debate logic with caution.",
                f"> Details: {inv_details}" if inv_details else "",
                "",
            ])
        else:
            lines.extend([
                "",
                "> [!WARNING]",
                "> **风控角色立场颠倒警告 (Risk Role Inversion Warning)**",
                "> 检测到激进派风控角色建议的目标敞口低于保守派角色立场（激进派建议更保守，保守派建议更激进）。请审慎评估辩论逻辑是否反常。",
                f"> 详情: {inv_details}" if inv_details else "",
                "",
            ])

    news_meta = final_state.get("news_cache_metadata") or {}
    if news_meta.get("cached_at"):
        lang = str(final_state.get("output_language") or (settings or {}).get("output_language") or "zh-CN").lower()
        if lang.startswith("en"):
            source_label = "from cache" if (news_meta.get("source") == "cache" or news_meta.get("is_cached")) else "newly fetched (persisted to cache)"
            lines.append(f"- News data: {source_label} (cached at: {news_meta['cached_at']})")
        else:
            source_label = "来自缓存" if (news_meta.get("source") == "cache" or news_meta.get("is_cached")) else "新抓取 (已落盘缓存)"
            lines.append(f"- News data: {source_label} (缓存时间: {news_meta['cached_at']})")


    if order:
        lang = str(final_state.get("output_language") or (settings or {}).get("output_language") or "zh-CN").lower()
        if lang.startswith("en"):
            tbl_header = "| Intended Rating | Effective Decision | Action | Quantity | Rounding Affected | Horizon | Version & Config Summary |"
        elif lang.startswith("zh"):
            tbl_header = "| 意图评级 | 实际决策 | 动作 | 数量 | 是否受取整影响 | 时间跨度 | 运行版本与配置摘要 |"
        else:
            tbl_header = "| Intended Rating | Effective Decision | Action | Quantity | Rounding Affected | Horizon | Version & Config |"

        lines.extend([
            "", tbl_header,
            "|---|---|---|---:|---|---|---|",
            f"| {intended_line} | {effective_decision}{override_badge} | {action}{override_badge} | "
            f"{clean_qty} | "
            f"{'yes' if is_rounding_affected else 'no'} | "
            f"{final_state.get('final_time_horizon') or 'not provided'} | "
            f"{(settings or {}).get('version', '?')} / {(settings or {}).get('config_hash', '?')} |",
            "",
        ])
    if settings:
        s = settings.get
        deep_provider = s("deep_think_provider") or s("llm_provider", "?")
        quick_provider = s("quick_think_provider") or s("llm_provider", "?")
        if deep_provider == quick_provider:
            models = f"{deep_provider}, deep {s('deep_think_llm', '?')}, quick {s('quick_think_llm', '?')}"
        else:   # each tier on its own provider (#1440)
            models = (f"deep {deep_provider} {s('deep_think_llm', '?')}, "
                      f"quick {quick_provider} {s('quick_think_llm', '?')}")
        lines.append(f"- TradingAgents {s('version', '?')}: {models}")
        lines.append(f"- Analysts: {', '.join(analyst_names(s('analysts')))}; "
                     f"research debate rounds {s('max_debate_rounds', '?')}, "
                     f"risk debate rounds {s('max_risk_discuss_rounds', '?')}")
        vendors = {**(s("data_vendors") or {}), **(s("tool_vendors") or {})}
        if vendors:
            lines.append("- Data vendors: " + ", ".join(f"{k} {v}" for k, v in vendors.items()))
    if final_state.get("final_parse_error"):
        lines.append("- Decision status: PARSE_ERROR — no executable order")
    if final_state.get("benchmark_estimate"):
        from tradingagents.benchmark import render_benchmark
        lines.extend(["", render_benchmark(final_state["benchmark_estimate"])])
    if final_state.get("portfolio_valuation_context"):
        lines.extend(["", final_state["portfolio_valuation_context"]])

    # The calendar the analysts were given is part of the report: it carries the
    # issuer-confirmed dates and any already-released results, which must not be
    # left to an LLM paraphrase of a conflicting headline.
    calendar_text = str(final_state.get("event_calendar") or "").strip()
    if calendar_text and "unavailable" not in calendar_text.lower() and "disabled" not in calendar_text.lower():
        calendar_body = calendar_text
        if calendar_body.startswith("# "):
            calendar_body = calendar_body.split("\n", 1)[-1].lstrip()
        lang = str(final_state.get("output_language") or (settings or {}).get("output_language") or "zh-CN").lower()
        heading = "## Event Calendar" if lang.startswith("en") else "## 官方事件日历 (Event Calendar)"
        lines.extend(["", heading, "", calendar_body])

    if order.get("explanation"):
        lines.extend(["", "Execution chain: " + order["explanation"]])
    if final_state.get("memory_note"):
        lines.append(f"- Memory log: {final_state['memory_note']}")
    return "\n".join(lines) + "\n\n"


# The report's sections in order: (heading, folder, [(agent, file, state path)]).
_SECTIONS = (
    ("I. Analyst Team Reports", "1_analysts", (
        ("Market Analyst", "market.md", ("market_report",)),
        ("Sentiment Analyst", "sentiment.md", ("sentiment_report",)),
        ("News Analyst", "news.md", ("news_report",)),
        ("Fundamentals Analyst", "fundamentals.md", ("fundamentals_report",)),
    )),
    ("II. Research Team Decision", "2_research", (
        ("Bull Researcher", "bull.md", ("investment_debate_state", "bull_history")),
        ("Bear Researcher", "bear.md", ("investment_debate_state", "bear_history")),
        ("Research Manager", "manager.md", ("investment_plan",)),
    )),
    ("III. Trading Team Plan", "3_trading", (
        ("Trader", "trader.md", ("trader_investment_plan",)),
    )),
    ("IV. Risk Management Team Decision", "4_risk", (
        ("Aggressive Analyst", "aggressive.md", ("risk_debate_state", "aggressive_history")),
        ("Conservative Analyst", "conservative.md", ("risk_debate_state", "conservative_history")),
        ("Neutral Analyst", "neutral.md", ("risk_debate_state", "neutral_history")),
    )),
    ("V. Portfolio Manager Decision", "5_portfolio", (
        ("Portfolio Manager", "decision.md", ("final_trade_decision",)),
    )),
)


def _report_parts(final_state: dict) -> list[tuple[str, str, list[tuple[str, str, str]]]]:
    """The sections with something to say: (heading, folder, [(agent, file, text)])."""
    parts = []
    for heading, folder, agents in _SECTIONS:
        written = []
        for agent, filename, path in agents:
            value = final_state
            for key in path:
                value = (value or {}).get(key)
            if value:
                written.append((agent, filename, value))
        if written:
            parts.append((heading, folder, written))
    return parts


_AUDIT_CELL_ESCAPES = str.maketrans({char: f"&#{ord(char)};" for char in "|\\`*_[]~"})


def render_tool_audit_appendix(records: Sequence[dict] | None, *, enabled: bool = False) -> str:
    if not enabled and not records:
        return ""

    lines = [
        "## Appendix: Tool & Data Retrieval Audit", "",
        "This appendix records retrieval activity and reported sources. Claims in the analysis require separate verification.",
        "",
        "| Analyst | Round | Call ID | Tool | Origin | Status | Source | Args | Note/Error |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    columns = ("analyst", "round_idx", "tool_call_id", "tool_name", "origin", "status", "source",
               "args_summary", "error_summary")
    for row in sort_audit_records(records or []):
        cells = [escape(sanitize_audit_text(str(row[key]))).translate(_AUDIT_CELL_ESCAPES) for key in columns]
        lines.append("| " + " | ".join(cells) + " |")
    if not records:
        lines.extend(["", "No retrievals were recorded."])
    return "\n".join(lines)


def write_report_tree(final_state: dict, ticker: str, save_path, settings: dict | None = None,
                      html: bool = True) -> Path:
    """Save a completed run's reports to ``save_path``; return the complete-report path.

    ``settings`` (``TradingAgentsGraph.run_settings()``) adds what produced the run
    to the report's header. ``html`` also writes ``complete_report.html``, one
    self-contained page of the same report (#1419).
    Reusing a directory replaces the generated report files, removing sections
    absent from this run and disabled HTML. Other files and directories are kept.
    """
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    parts = _report_parts(final_state)
    sections = [render_quantitative_diagnostics(final_state.get("quantitative_diagnostics"))]
    for heading, folder, written in parts:
        (save_path / folder).mkdir(exist_ok=True)
        for _agent, filename, text in written:
            (save_path / folder / filename).write_text(text, encoding="utf-8")
        content = "\n\n".join(f"### {agent}\n{text}" for agent, _filename, text in written)
        sections.append(f"## {heading}\n\n{content}")

    appendix = render_tool_audit_appendix(
        final_state.get("tool_audit_records"), enabled=bool((settings or {}).get("report_tool_audit_enabled")),
    )
    if appendix:
        sections.append(appendix)

    (save_path / "complete_report.md").write_text(
        _header(ticker, final_state, settings) + "\n\n".join(sections), encoding="utf-8"
    )
    calendar_text = str(final_state.get("event_calendar") or "").strip()
    if calendar_text:
        (save_path / "event_calendar.md").write_text(calendar_text, encoding="utf-8")
    else:
        (save_path / "event_calendar.md").unlink(missing_ok=True)
    if html:
        from tradingagents.report_html import render_report

        (save_path / "complete_report.html").write_text(
            render_report(ticker, final_state, settings, parts), encoding="utf-8"
        )
    else:
        (save_path / "complete_report.html").unlink(missing_ok=True)

    # Reconcile only the filenames owned by this writer; never clear the tree,
    # since callers may keep notes or other artifacts alongside the reports.
    current_files = {
        (folder, filename)
        for _heading, folder, written in parts
        for _agent, filename, _text in written
    }
    for _heading, folder, agents in _SECTIONS:
        for _agent, filename, _path in agents:
            if (folder, filename) not in current_files:
                (save_path / folder / filename).unlink(missing_ok=True)
    return save_path / "complete_report.md"
