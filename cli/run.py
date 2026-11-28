"""Running one analysis from the CLI: build the graph, stream it into the live view, save the report."""

import logging
import os
import sys
import time
import webbrowser
from functools import wraps
from pathlib import Path

import typer
from rich.live import Live

from cli.display import (
    ANALYST_ORDER,
    AnalystWallTimeTracker,
    classify_message_type,
    console,
    create_layout,
    display_complete_report,
    message_buffer,
    update_analyst_statuses,
    update_display,
    update_research_team_status,
)
from cli.news_prefetch import prefetch_news_if_needed, should_collect_news
from cli.selections import get_user_selections, unattended_gaps
from cli.stats_handler import StatsCallbackHandler
from tradingagents.agents.rating import is_review, run_rating
from tradingagents.dataflows.symbols import safe_ticker_component
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.analyst_execution import (
    build_analyst_execution_plan,
)
from tradingagents.graph.trading_graph import TradingAgentsGraph

logger = logging.getLogger(__name__)


def _run_directory(config: dict, ticker: str, trade_date: str) -> Path:
    """Where this run writes, with the ticker validated as a path component.

    Every other path that interpolates a ticker checks it first; a value of
    ".." here would place the run outside the results directory.
    """
    return Path(config["results_dir"]) / safe_ticker_component(ticker) / trade_date


def _announce_checkpoint_state(graph, ticker: str, trade_date: str) -> None:
    """Say whether this run resumed a saved one, where the user can see it.

    The graph logs this, but nothing in the CLI configures logging and the live
    view owns the screen, so a resume was invisible.
    """
    if getattr(graph, "_resuming", False):
        message_buffer.add_message(
            "System", f"Resuming the saved run for {ticker} on {trade_date}"
        )
    else:
        message_buffer.add_message("System", f"Starting fresh for {ticker} on {trade_date}")


def _build_run_config(selections: dict, checkpoint: bool | None, flags: dict | None = None) -> dict:
    """Assemble the run config honoring strict precedence:
    CLI flags > Environment variables > Interactive selections (or prefs) > Config defaults.
    """
    flags = flags or {}
    config = DEFAULT_CONFIG.copy()

    # Determine max_debate_rounds
    if flags.get("debate_rounds") is not None:
        config["max_debate_rounds"] = int(flags["debate_rounds"])
        src_debate = "CLI --debate-rounds"
    elif flags.get("research_depth") is not None:
        config["max_debate_rounds"] = int(flags["research_depth"])
        src_debate = "CLI --research-depth"
    elif os.environ.get("TRADINGAGENTS_MAX_DEBATE_ROUNDS"):
        config["max_debate_rounds"] = int(os.environ["TRADINGAGENTS_MAX_DEBATE_ROUNDS"])
        src_debate = "Env TRADINGAGENTS_MAX_DEBATE_ROUNDS"
    elif flags.get("from_cli", False):
        config["max_debate_rounds"] = DEFAULT_CONFIG.get("max_debate_rounds", 1)
        src_debate = "default"
    elif "research_depth" in selections:
        config["max_debate_rounds"] = int(selections["research_depth"])
        src_debate = "interactive selection"
    else:
        config["max_debate_rounds"] = DEFAULT_CONFIG.get("max_debate_rounds", 1)
        src_debate = "default"

    # Determine max_risk_discuss_rounds
    if flags.get("risk_rounds") is not None:
        config["max_risk_discuss_rounds"] = int(flags["risk_rounds"])
        src_risk = "CLI --risk-rounds"
    elif flags.get("research_depth") is not None:
        config["max_risk_discuss_rounds"] = max(2, int(flags["research_depth"]))
        src_risk = "CLI --research-depth"
    elif os.environ.get("TRADINGAGENTS_MAX_RISK_ROUNDS"):
        config["max_risk_discuss_rounds"] = int(os.environ["TRADINGAGENTS_MAX_RISK_ROUNDS"])
        src_risk = "Env TRADINGAGENTS_MAX_RISK_ROUNDS"
    elif flags.get("from_cli", False):
        config["max_risk_discuss_rounds"] = DEFAULT_CONFIG.get("max_risk_discuss_rounds", 2)
        src_risk = "default"
    elif "research_depth" in selections:
        config["max_risk_discuss_rounds"] = max(2, int(selections["research_depth"]))
        src_risk = "interactive selection"
    else:
        config["max_risk_discuss_rounds"] = DEFAULT_CONFIG.get("max_risk_discuss_rounds", 2)
        src_risk = "default"

    logger.info("Configured debate rounds: max_debate_rounds=%d (%s), max_risk_discuss_rounds=%d (%s)",
                config["max_debate_rounds"], src_debate, config["max_risk_discuss_rounds"], src_risk)
    console.print(
        f"[green]✓ Configured debate rounds:[/green] research debate={config['max_debate_rounds']} ({src_debate}), "
        f"risk debate={config['max_risk_discuss_rounds']} ({src_risk})"
    )

    config["quick_think_llm"] = selections["quick_think_llm"]
    config["deep_think_llm"] = selections["deep_think_llm"]
    config["backend_url"] = selections["backend_url"]
    config["llm_provider"] = selections["llm_provider"].lower()
    # Provider-specific thinking configuration. Only the main provider's is
    # asked; a tier on another provider keeps its configured value (#1440).
    for key in ("google_thinking_level", "openai_reasoning_effort", "anthropic_effort"):
        if selections.get(key) is not None:
            config[key] = selections[key]
    config["output_language"] = selections.get("output_language", DEFAULT_CONFIG["output_language"])
    # --checkpoint/--no-checkpoint overrides only when explicitly given; omitting
    # the flag preserves TRADINGAGENTS_CHECKPOINT_ENABLED / the default (#976).
    if checkpoint is not None:
        config["checkpoint_enabled"] = checkpoint
    if flags.get("collect_news") is not None:
        config["collect_news_before_run"] = bool(flags["collect_news"])
    return config


def run_analysis(checkpoint: bool | None = None, portfolio=None, flags=None):
    flags = flags or {}
    if flags.get("compare"):
        compare_val = flags["compare"]
        cmp_tickers = [t.strip().upper() for t in compare_val.split(",") if t.strip()]
        if len(cmp_tickers) >= 2:
            from tradingagents.compare_flow import run_compare_analysis
            trade_date = flags.get("date") or "2026-10-21"
            from_cache = bool(flags.get("from_cache"))
            cfg = dict(DEFAULT_CONFIG)
            if flags.get("language"):
                cfg["output_language"] = flags["language"]
            if flags.get("debate_rounds"):
                cfg["max_debate_rounds"] = int(flags["debate_rounds"])
            if flags.get("risk_rounds"):
                cfg["max_risk_discuss_rounds"] = int(flags["risk_rounds"])
            console.print(f"\n[bold cyan]=== Starting Joint Comparative Analysis: {', '.join(cmp_tickers)} (as of {trade_date}) ===[/bold cyan]\n")
            if should_collect_news(flags, cfg):
                console.print(
                    "[dim]Note: --collect-news applies to single-ticker/ETF/futures runs; "
                    "compare mode uses its built-in union news cache.[/dim]"
                )
            if from_cache:
                console.print("[dim]Option --from-cache enabled: Reusing valid cached reports...[/dim]")
            stats_handler = StatsCallbackHandler()
            res = run_compare_analysis(
                cmp_tickers,
                trade_date=trade_date,
                portfolio=portfolio,
                from_cache=from_cache,
                config=cfg,
                callbacks=[stats_handler],
            )
            console.print("\n[bold green]✓ Joint Comparative Analysis Complete![/bold green]")
            console.print(f"Report saved to: [cyan]{res['complete_report_path']}[/cyan]\n")
            console.print(res["pm_decision_text"])
            return res

    # With no terminal nothing can answer a prompt: name every question still
    # open before any model is called, rather than stopping at the first one.
    if not (sys.stdin and sys.stdin.isatty()):
        gaps = unattended_gaps(flags)
        if gaps:
            console.print("[red]No terminal to answer the setup questions. Set:[/red]")
            for gap in gaps:
                console.print(f"  {gap}")
            raise typer.Exit(code=1)

    selections = get_user_selections(flags)

    try:
        config = _build_run_config(selections, checkpoint, flags=flags)
    except TypeError:
        config = _build_run_config(selections, checkpoint)

    stats_handler = StatsCallbackHandler()

    # Normalize analyst selection to predefined order (selection is a 'set', order is fixed)
    selected_set = {analyst.value for analyst in selections["analysts"]}
    selected_analyst_keys = [a for a in ANALYST_ORDER if a in selected_set]
    analyst_execution_plan = build_analyst_execution_plan(selected_analyst_keys)
    analyst_wall_time_tracker = AnalystWallTimeTracker(analyst_execution_plan)

    if should_collect_news(flags, config):
        console.print(
            f"[cyan]Pre-collecting news for {selections['ticker']} ({selections['analysis_date']})...[/cyan]"
        )
        try:
            prefetch_status, cache_path = prefetch_news_if_needed(
                selections["ticker"],
                selections["analysis_date"],
                config["data_cache_dir"],
                aliases=flags.get("news_alias"),
                selected_analysts=selected_analyst_keys,
                from_cache=bool(flags.get("from_cache")),
            )
        except RuntimeError as exc:
            console.print(f"[red]News pre-collection failed:[/red] {exc}")
            console.print("[yellow]Tip: pass --no-collect-news to run without pre-collection.[/yellow]")
            raise typer.Exit(code=1) from None
        if prefetch_status == "cache_hit":
            console.print(f"[green]✓ News cache already exists:[/green] {cache_path} (skipping collection)")
        elif prefetch_status == "collected":
            console.print(f"[green]✓ Pre-collected news cache:[/green] {cache_path}")
        elif prefetch_status == "skipped_no_news_analyst":
            console.print("[dim]Skipping news pre-collection (neither news nor sentiment analyst selected).[/dim]")
        elif prefetch_status == "skipped_from_cache":
            console.print("[dim]Skipping news pre-collection (--from-cache enabled).[/dim]")

    graph = TradingAgentsGraph(
        selected_analyst_keys,
        config=config,
        debug=True,
        callbacks=[stats_handler],
    )

    message_buffer.init_for_analysis(selected_analyst_keys)

    # Track start time for elapsed display
    start_time = time.time()

    results_dir = _run_directory(config, selections["ticker"], selections["analysis_date"])
    results_dir.mkdir(parents=True, exist_ok=True)
    report_dir = results_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    log_file = results_dir / "message_tool.log"
    log_file.touch(exist_ok=True)

    def save_message_decorator(obj, func_name):
        func = getattr(obj, func_name)

        @wraps(func)
        def wrapper(*args, **kwargs):
            func(*args, **kwargs)
            timestamp, message_type, content = obj.messages[-1]
            content = content.replace("\n", " ")  # Replace newlines with spaces
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"{timestamp} [{message_type}] {content}\n")
        return wrapper

    def save_tool_call_decorator(obj, func_name):
        func = getattr(obj, func_name)

        @wraps(func)
        def wrapper(*args, **kwargs):
            func(*args, **kwargs)
            timestamp, tool_name, args = obj.tool_calls[-1]
            args_str = ", ".join(f"{k}={v}" for k, v in args.items())
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"{timestamp} [Tool Call] {tool_name}({args_str})\n")
        return wrapper

    def save_report_section_decorator(obj, func_name):
        func = getattr(obj, func_name)

        @wraps(func)
        def wrapper(section_name, content):
            func(section_name, content)
            if section_name in obj.report_sections and obj.report_sections[section_name] is not None:
                content = obj.report_sections[section_name]
                if content:
                    file_name = f"{section_name}.md"
                    text = "\n".join(str(item) for item in content) if isinstance(content, list) else content
                    with open(report_dir / file_name, "w", encoding="utf-8") as f:
                        f.write(text)
        return wrapper

    message_buffer.add_message = save_message_decorator(message_buffer, "add_message")
    message_buffer.add_tool_call = save_tool_call_decorator(message_buffer, "add_tool_call")
    message_buffer.update_report_section = save_report_section_decorator(message_buffer, "update_report_section")

    total_runs = int(flags.get("runs", 1))
    run_records = []

    for run_idx in range(1, total_runs + 1):
        if total_runs > 1:
            console.print(f"\n[bold cyan]=== Multi-Run Stability Test: Run {run_idx}/{total_runs} ===[/bold cyan]\n")
            if run_idx > 1:
                graph.clear_checkpoint_on_success(
                    selections["ticker"], selections["analysis_date"], selections["asset_type"], portfolio
                )
                message_buffer.init_for_analysis(selected_analyst_keys)
                start_time = time.time()
                stats_handler = StatsCallbackHandler()
                analyst_wall_time_tracker = AnalystWallTimeTracker(analyst_execution_plan)

        layout = create_layout()

        # The alternate screen keeps a layout taller than the window from redrawing
        # by scrolling; the final report prints after this block, on the normal screen.
        with Live(layout, refresh_per_second=4, screen=True):
            # Initial display
            update_display(layout, stats_handler=stats_handler, start_time=start_time)

            message_buffer.add_message("System", f"Selected ticker: {selections['ticker']}")
            if selections["asset_type"] != "stock":
                message_buffer.add_message("System", f"Detected asset type: {selections['asset_type']}")
            message_buffer.add_message(
                "System", f"Analysis date: {selections['analysis_date']}"
            )
            message_buffer.add_message(
                "System",
                f"Selected analysts: {', '.join(analyst.value for analyst in selections['analysts'])}",
            )
            update_display(layout, stats_handler=stats_handler, start_time=start_time)

            # The analysts start together.
            for spec in analyst_execution_plan.specs:
                message_buffer.update_agent_status(spec.agent_node, "in_progress")
                analyst_wall_time_tracker.mark_started(spec.key)
            update_display(layout, stats_handler=stats_handler, start_time=start_time)

            spinner_text = (
                f"Analyzing {selections['ticker']} on {selections['analysis_date']}..."
            )
            update_display(layout, spinner_text, stats_handler=stats_handler, start_time=start_time)

            # Pass callbacks to graph config for tool execution tracking
            # (LLM tracking is handled separately via LLM constructor)
            args = graph.propagator.get_graph_args(callbacks=[stats_handler])

            # Recompile with a checkpointer and inject the thread_id so --checkpoint
            # actually saves and resumes on the CLI path (#1249); a no-op when
            # checkpointing is disabled. Resume from stored inputs without
            # refetching or replacing any of the initial state.
            trace = []
            checkpoint_tid = graph.begin_checkpoint(
                selections["ticker"], selections["analysis_date"], selections["asset_type"], portfolio
            )
            try:
                if checkpoint_tid is not None:
                    args.setdefault("config", {}).setdefault("configurable", {})["thread_id"] = checkpoint_tid
                    _announce_checkpoint_state(graph, selections["ticker"], selections["analysis_date"])
                graph_input = None if graph.resuming else graph.create_run_state(
                    selections["ticker"], selections["analysis_date"], selections["asset_type"], portfolio
                )
                for messages, chunk in graph.stream_run(graph_input, **args):
                    for message in messages:
                        msg_id = getattr(message, "id", None)
                        if msg_id is not None:
                            if msg_id in message_buffer._processed_message_ids:
                                continue
                            message_buffer._processed_message_ids.add(msg_id)

                        msg_type, content = classify_message_type(message)
                        if content and content.strip():
                            message_buffer.add_message(msg_type, content)

                        if hasattr(message, "tool_calls") and message.tool_calls:
                            for tool_call in message.tool_calls:
                                if isinstance(tool_call, dict):
                                    message_buffer.add_tool_call(tool_call["name"], tool_call["args"])
                                else:
                                    message_buffer.add_tool_call(tool_call.name, tool_call.args)

                    if chunk is None:   # a step inside an analyst's graph: messages only
                        update_display(layout, stats_handler=stats_handler, start_time=start_time)
                        continue

                    update_analyst_statuses(
                        message_buffer,
                        chunk,
                        wall_time_tracker=analyst_wall_time_tracker,
                    )

                    # Research Team - Handle Investment Debate State
                    if chunk.get("investment_debate_state"):
                        debate_state = chunk["investment_debate_state"]
                        bull_hist = debate_state.get("bull_history", "").strip()
                        bear_hist = debate_state.get("bear_history", "").strip()
                        judge = (chunk.get("investment_plan") or "").strip()

                        # Only update status when there's actual content
                        if bull_hist or bear_hist:
                            update_research_team_status("in_progress")
                        if bull_hist:
                            message_buffer.update_report_section(
                                "investment_plan", f"### Bull Researcher Analysis\n{bull_hist}"
                            )
                        if bear_hist:
                            message_buffer.update_report_section(
                                "investment_plan", f"### Bear Researcher Analysis\n{bear_hist}"
                            )
                        if judge:
                            message_buffer.update_report_section(
                                "investment_plan", f"### Research Manager Decision\n{judge}"
                            )
                            update_research_team_status("completed")
                            message_buffer.update_agent_status("Trader", "in_progress")

                    # Trading Team
                    if chunk.get("trader_investment_plan"):
                        message_buffer.update_report_section(
                            "trader_investment_plan", chunk["trader_investment_plan"]
                        )
                        if message_buffer.agent_status.get("Trader") != "completed":
                            message_buffer.update_agent_status("Trader", "completed")
                            message_buffer.update_agent_status("Aggressive Analyst", "in_progress")

                    # Risk Management Team - Handle Risk Debate State
                    if chunk.get("risk_debate_state"):
                        risk_state = chunk["risk_debate_state"]
                        agg_hist = risk_state.get("aggressive_history", "").strip()
                        con_hist = risk_state.get("conservative_history", "").strip()
                        neu_hist = risk_state.get("neutral_history", "").strip()
                        judge = (chunk.get("final_trade_decision") or "").strip()

                        if agg_hist:
                            if message_buffer.agent_status.get("Aggressive Analyst") != "completed":
                                message_buffer.update_agent_status("Aggressive Analyst", "in_progress")
                            message_buffer.update_report_section(
                                "final_trade_decision", f"### Aggressive Analyst Analysis\n{agg_hist}"
                            )
                        if con_hist:
                            if message_buffer.agent_status.get("Conservative Analyst") != "completed":
                                message_buffer.update_agent_status("Conservative Analyst", "in_progress")
                            message_buffer.update_report_section(
                                "final_trade_decision", f"### Conservative Analyst Analysis\n{con_hist}"
                            )
                        if neu_hist:
                            if message_buffer.agent_status.get("Neutral Analyst") != "completed":
                                message_buffer.update_agent_status("Neutral Analyst", "in_progress")
                            message_buffer.update_report_section(
                                "final_trade_decision", f"### Neutral Analyst Analysis\n{neu_hist}"
                            )
                        if judge and message_buffer.agent_status.get("Portfolio Manager") != "completed":
                            message_buffer.update_agent_status("Portfolio Manager", "in_progress")
                            message_buffer.update_report_section(
                                "final_trade_decision", f"### Portfolio Manager Decision\n{judge}"
                            )
                            message_buffer.update_agent_status("Aggressive Analyst", "completed")
                            message_buffer.update_agent_status("Conservative Analyst", "completed")
                            message_buffer.update_agent_status("Neutral Analyst", "completed")
                            message_buffer.update_agent_status("Portfolio Manager", "completed")

                    update_display(layout, stats_handler=stats_handler, start_time=start_time)

                    trace.append(chunk)

                # Streamed chunks are per-node deltas, not full state. Merge them
                # so every report field populated across the run is present.
                final_state = {}
                for chunk in trace:
                    final_state.update(chunk)

                # Clean run: log the decision, then drop this run's checkpoint so a
                # later run starts fresh. A mid-stream failure skips both, keeping
                # the checkpoint for resume.
                graph.record_decision(selections["ticker"], selections["analysis_date"], final_state)
                graph.clear_checkpoint_on_success(
                    selections["ticker"], selections["analysis_date"], selections["asset_type"], portfolio
                )
            finally:
                # Always restore the plain uncheckpointed graph, even on failure.
                graph.end_checkpoint()

            for agent in message_buffer.agent_status:
                message_buffer.update_agent_status(agent, "completed")

            message_buffer.add_message(
                "System", f"Completed analysis for {selections['analysis_date']}"
            )
            message_buffer.add_message("System", analyst_wall_time_tracker.format_summary())

            for section in message_buffer.report_sections:
                if section in final_state:
                    message_buffer.update_report_section(section, final_state[section])

            update_display(layout, stats_handler=stats_handler, start_time=start_time)

        r_rating = run_rating(final_state)
        r_order = final_state.get("final_order") or {}
        r_dec = final_state.get("final_decision") or {}
        from tradingagents.reporting import build_multi_run_summary, format_shares

        req_target = r_order.get("requested_target")
        r_delta = r_order.get("intended_delta") or final_state.get("intended_delta")
        if not r_delta and r_dec.get("target_value") is not None and r_dec.get("target_type") == "delta_pct":
            val_pct = float(r_dec["target_value"])
            r_delta = f"{val_pct:+.0%}".replace("-", "−")

        parts = [r_rating]
        if r_delta and not str(r_delta).endswith("shares") and not str(r_delta).endswith("share"):
            parts.append(str(r_delta))
        if req_target is not None:
            parts.append(f"(target {format_shares(req_target)})")
        elif r_dec.get("target_value") is not None and r_dec.get("target_type") == "shares":
            parts.append(f"(target {format_shares(r_dec['target_value'])})")
        elif r_dec.get("target_value") is not None and r_dec.get("target_type"):
            parts.append(f"({r_dec['target_value']:g} {r_dec['target_type']})")
        target_str = " ".join(parts)

        act = r_order.get("action", "NO_TRADE")
        raw_qty = r_order.get("order_quantity", 0)
        try:
            qty_val = float(raw_qty)
            clean_qty = "0" if abs(qty_val) < 1e-7 else f"{qty_val:g}"
        except (ValueError, TypeError):
            clean_qty = str(raw_qty)
        pos_after = r_order.get("position_after")
        pos_str = f" (position after: {format_shares(pos_after)})" if pos_after is not None else ""
        eff_act = f"{act} {format_shares(clean_qty)}{pos_str}".strip()

        run_records.append({
            "run_idx": run_idx,
            "final_state": final_state,
            "rating": r_rating,
            "target": target_str,
            "action": act,
            "effective": eff_act,
            "order_quantity": clean_qty,
            "pos_after": format_shares(pos_after) if pos_after is not None else "-",
        })

    if total_runs > 1:
        is_divergent, multi_run_text = build_multi_run_summary(run_records)
        console.print("\n[bold cyan]=== Multi-Run Stability Summary ===[/bold cyan]")
        console.print(f"Total runs: {total_runs}")
        if is_divergent:
            console.print("[bold yellow]⚠️ 【临界决策，低置信度】多轮运行结果出现分歧！[/bold yellow]")
        else:
            console.print("[bold green]✓ 【高置信度】多轮运行结果完全一致！[/bold green]")

        from collections import Counter
        r_counts = Counter(r["rating"] for r in run_records)
        modal_rating = r_counts.most_common(1)[0][0]
        modal_run = next(r for r in run_records if r["rating"] == modal_rating)
        final_state = modal_run["final_state"]
        final_state["final_trade_decision"] = multi_run_text + final_state.get("final_trade_decision", "")
        final_state["multi_run_summary"] = multi_run_text

    # Post-analysis prompts (outside Live context for clean interaction)
    console.print("\n[bold cyan]Analysis Complete![/bold cyan]\n")

    # A decision nobody can read is not a position. Say so here rather than
    # leaving the run to look like a normal result.
    if is_review(run_rating(final_state)):
        console.print(
            "[yellow]No rating could be read from the final decision, so this run "
            "is recorded for review rather than as a position. Re-run, or read the "
            "decision text below and judge it yourself.[/yellow]\n"
        )
    console.print(f"[dim]{analyst_wall_time_tracker.format_summary()}[/dim]")

    _offer_reports(final_state, graph, selections["ticker"],
                   save=flags.get("save"), show=flags.get("show"), html=flags.get("html"))


def _yes(question: str) -> bool:
    return typer.prompt(question, default="Y").strip().upper() in ("Y", "YES", "")


def _graphical_browser():
    """A browser that opens a page in its own window on this machine, or None.

    Over SSH the page sits on the remote machine, and a terminal browser (lynx,
    w3m, elinks) would take over the terminal, so neither is offered.
    """
    if os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"):
        return None
    try:
        browser = webbrowser.get()
    except webbrowser.Error:
        return None
    if type(browser) is webbrowser.GenericBrowser or isinstance(browser, webbrowser.Elinks):
        return None
    return browser


def _open_page(page: Path) -> None:
    """Offer to open the saved page in a browser window, and say where it is if opening fails."""
    browser = _graphical_browser()
    if browser is None or not _yes("Open it in your browser?"):
        return
    try:
        opened = browser.open(page.as_uri())
    except (webbrowser.Error, OSError):
        opened = False
    if not opened:
        console.print(f"  [dim]Could not open a browser; the page is at:[/dim] {page}")


def _offer_reports(final_state, graph, ticker, save=None, show=None, html=None):
    """Save the report tree and show it; ``save``/``show``/``html`` answer the questions when given.

    A saved report includes the HTML page unless ``html`` is False. Someone
    answering the save question at the prompt is also asked about the page and
    offered to open it; a run whose flags answer the save question asks neither.
    """
    asked = save is None
    if asked:
        save = typer.prompt("Save report?", default="Y").strip().upper() in ("Y", "YES", "")
    if save:
        # Under results_dir, not the working directory: in Docker the working
        # directory is inside the container and the report goes with it, while
        # results_dir is the mounted volume the rest of the run already writes to.
        save_path = graph.default_report_path(ticker)
        if asked:   # someone at the prompt may pick another folder
            save_path = Path(typer.prompt(
                "Save path (press Enter for default)", default=str(save_path)
            ).strip())
        if html is None:
            html = _yes("Also save it as an HTML page?") if asked else True
        saved = False
        try:
            report_file = graph.save_reports(final_state, ticker, save_path, html=html)
            saved = True
            console.print(f"\n[green]✓ Report saved to:[/green] {save_path.resolve()}")
            console.print(f"  [dim]Complete report:[/dim] {report_file.name}")
        except Exception as e:
            console.print(f"[red]Error saving report: {e}[/red]")
        if saved and html:
            page = (save_path / "complete_report.html").resolve()
            console.print(f"  [dim]HTML report:[/dim] {page.name}")
            if asked:
                _open_page(page)

    if show is None:
        show = typer.prompt("\nDisplay full report on screen?", default="Y").strip().upper() in ("Y", "YES", "")
    if show:
        display_complete_report(final_state)
