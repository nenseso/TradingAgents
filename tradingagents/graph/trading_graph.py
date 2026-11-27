import hashlib
import json
import logging
import math
import os
import uuid
from contextlib import ExitStack, contextmanager, suppress
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any

import tradingagents
from tradingagents.agents.context import build_instrument_context, resolve_instrument_identity
from tradingagents.agents.rating import extract_rating, run_rating
from tradingagents.dataflows.config import run_config, run_config_context, set_config
from tradingagents.dataflows.date_window import get_current_date, is_historical
from tradingagents.dataflows.errors import VendorError
from tradingagents.dataflows.session_cutoff import as_utc, utc_now
from tradingagents.dataflows.symbols import safe_ticker_component
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients import create_tier_client, tier_provider
from tradingagents.memory import TradingMemoryLog, settlement
from tradingagents.memory.reflection import Reflector
from tradingagents.reporting import write_report_tree

from .checkpointer import (
    CheckpointLockError,
    checkpoint_run_lock,
    clear_checkpoint,
    get_checkpointer,
    thread_id,
)
from .conditional_logic import ConditionalLogic
from .propagation import Propagator
from .setup import GraphSetup

logger = logging.getLogger(__name__)


def _validate_trade_date(trade_date) -> str:
    """The run date as a canonical ``YYYY-MM-DD`` string no later than today."""
    value = str(trade_date)
    try:
        canonical = datetime.strptime(value, "%Y-%m-%d").strftime("%Y-%m-%d") == value
    except ValueError:
        canonical = False
    if not canonical:
        raise ValueError(f"trade_date must be a date in YYYY-MM-DD format, got {trade_date!r}")
    if value > get_current_date():
        raise ValueError(f"trade_date cannot be in the future: {value}")
    return value


# Config keys that do not change what a run writes: where it keeps its files,
# whether it checkpoints, and how often it retries a provider.
_NOT_IN_SIGNATURE = frozenset({
    "results_dir", "data_cache_dir", "memory_log_path", "checkpoint_enabled", "llm_max_retries",
    "report_tool_audit_enabled",
})


class TradingAgentsGraph:
    """Main class that orchestrates the trading agents framework."""

    def __init__(
        self,
        selected_analysts=("market", "social", "news", "fundamentals"),
        debug=False,
        config: dict[str, Any] = None,
        callbacks: list | None = None,
    ):
        """Initialize the trading agents graph and components.

        Args:
            selected_analysts: List of analyst types to include
            debug: Whether to run in debug mode
            config: Configuration dictionary. If None, uses default config
            callbacks: Optional list of callback handlers (e.g., for tracking LLM/tool stats)
        """
        from tradingagents.track_record import code_commit, code_hash
        code_hash()
        code_commit()

        self.debug = debug
        self.config = config or DEFAULT_CONFIG
        self.callbacks = callbacks or []

        set_config(self.config)

        os.makedirs(self.config["data_cache_dir"], exist_ok=True)
        os.makedirs(self.config["results_dir"], exist_ok=True)

        extra = {"callbacks": self.callbacks} if self.callbacks else {}
        self.deep_thinking_llm = create_tier_client(self.config, "deep", **extra).get_llm()
        self.quick_thinking_llm = create_tier_client(self.config, "quick", **extra).get_llm()

        self.memory_log = TradingMemoryLog(self.config)

        self.conditional_logic = ConditionalLogic(
            max_debate_rounds=self.config["max_debate_rounds"],
            max_risk_discuss_rounds=self.config["max_risk_discuss_rounds"],
        )
        # An analyst takes two graph steps per tool round, plus its first turn
        # and its wrap-up; a limit past the recursion limit would end the run
        # there instead.
        max_tool_rounds, max_recur_limit = self.config["max_tool_rounds"], self.config["max_recur_limit"]
        if 2 * max_tool_rounds + 2 >= max_recur_limit:
            raise ValueError(
                f"max_tool_rounds={max_tool_rounds} needs max_recur_limit above {2 * max_tool_rounds + 2}"
            )
        self.graph_setup = GraphSetup(
            self.quick_thinking_llm,
            self.deep_thinking_llm,
            self.conditional_logic,
            max_tool_rounds,
            audit_enabled=bool(self.config.get("report_tool_audit_enabled", False)),
        )

        self.propagator = Propagator(
            max_recur_limit=max_recur_limit,
        )
        self.reflector = Reflector(self.quick_thinking_llm)

        # Graph-shape-affecting run choices, kept for the checkpoint signature.
        self.selected_analysts = tuple(selected_analysts)

        # Set up the graph: keep the workflow for recompilation with a checkpointer.
        self.workflow = self.graph_setup.setup_graph(selected_analysts, memory_node=self._memory_step)
        self.graph = self.workflow.compile()
        self._checkpoint_guard = Lock()
        self._checkpointer_ctx = None
        self._checkpoint_address = None
        self._resuming = False

    def resolve_instrument_context(self, ticker: str, asset_type: str = "stock",
                                   trade_date: str | None = None) -> str:
        """Resolve ticker identity once and return the full instrument context.

        Deterministic yfinance lookup (cached, fail-open) injected into a
        context string so every agent anchors to the real company instead of
        hallucinating one from the price chart (#814). Both the propagate()
        path and the CLI call this so the resolved identity reaches the whole
        graph regardless of entry point.
        """
        identity = resolve_instrument_identity(ticker)
        if asset_type == "stock":
            from tradingagents.agents.context import is_etf_instrument
            if is_etf_instrument(ticker, self.config, identity):
                asset_type = "etf"
        return build_instrument_context(ticker, asset_type, identity, trade_date)

    def _memory_as_of(self, trade_date) -> str | None:
        """Point-in-time cutoff for past-context lessons (#1251).

        A historical/backtest run (trade date before today) filters lessons to
        those already resolved by the trade date. A current-date run returns
        None, disabling the filter so live behavior and pre-migration entries
        (which have no stored resolution date) are unaffected.
        """
        return str(trade_date) if is_historical(trade_date) else None

    def _run_signature(self, asset_type: str, portfolio=None) -> str:
        """Run inputs that must invalidate a checkpoint if changed.

        Keyed into the checkpoint thread ID so a resume under a different analyst
        selection, debate/risk depth, or asset mode starts fresh instead of
        silently continuing the previous graph (#1089). The rest of the config
        counts too (provider, models, endpoint, language, vendors, limits): a
        resume must not carry reports that other settings produced. Only where
        the run keeps its files and how it retries are left out.
        """
        settings = {k: v for k, v in self.config.items() if k not in _NOT_IN_SIGNATURE}
        digest = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:12]
        signature = [
            "analysts=" + ",".join(self.selected_analysts),
            f"debate={self.config['max_debate_rounds']}",
            f"risk={self.config['max_risk_discuss_rounds']}",
            f"asset={asset_type}",
            # None, an empty book and a changed book are three different runs.
            f"portfolio={portfolio.fingerprint() if portfolio is not None else 'none'}",
            # The layout itself: a checkpoint saved when analysts ran one after
            # another has pending nodes this graph no longer has, and one saved
            # before the Memory Log step would resume without the lessons.
            "analysts=parallel",
            "memory=parallel",
            "decisions=strict-target-v2",
            "prompt_boundary=v1",
            "price_cutoff=v1",
        ]
        if self.config.get("report_tool_audit_enabled", False):
            signature.append("audit=v1")
        return "|".join([*signature, f"settings={digest}"])

    def propagate(self, company_name, trade_date, asset_type: str = "stock", portfolio=None):
        """Run the trading agents graph for a company on a specific date.

        ``asset_type`` selects between the stock pipeline (default) and the
        crypto pipeline (``"crypto"``) shipped in #567 — the CLI auto-detects
        from the ticker; programmatic callers pass it explicitly. When
        ``checkpoint_enabled`` is set in config, the graph is recompiled with
        a per-ticker SqliteSaver so a crashed run can resume from the last
        successful node on a subsequent invocation with the same ticker+date.

        Returns ``(final_state, signal)`` where ``signal`` is one of the 5-tier
        ratings (Buy / Overweight / Hold / Underweight / Sell) or ``"REVIEW"``
        when the decision had no parseable rating (#1170); guard with
        ``tradingagents.agents.rating.is_review`` before mapping it to the
        PortfolioRating enum.
        """
        trade_date = _validate_trade_date(trade_date)

        with run_config(self.config), \
                self.checkpoint_scope(company_name, trade_date, asset_type, portfolio) as thread_id_value:
            return self._run_graph(
                company_name, trade_date, asset_type=asset_type,
                checkpoint_thread_id=thread_id_value, portfolio=portfolio,
            )

    def begin_checkpoint(self, company_name, trade_date, asset_type: str = "stock", portfolio=None) -> str | None:
        """Recompile the graph with a per-ticker checkpointer and return the
        ``thread_id`` to inject into the stream/invoke ``config`` (or ``None``
        when checkpointing is disabled).

        Pair a successful call with :meth:`end_checkpoint` in a ``finally``. Both
        ``propagate`` (via :meth:`checkpoint_scope`) and the CLI stream path use
        this so ``--checkpoint`` actually resumes (#1249); previously the setup
        lived only inside ``propagate`` and the CLI streamed the checkpointer-less
        graph, making the flag a no-op.
        """
        if not self.config.get("checkpoint_enabled"):
            self._resuming = False
            return None
        with ExitStack() as stack:
            guard = getattr(self, "_checkpoint_guard", None)
            if guard is not None:
                if not guard.acquire(blocking=False):
                    raise CheckpointLockError("This graph instance already has an active checkpoint run.")
                stack.callback(guard.release)
            elif getattr(self, "_checkpointer_ctx", None) is not None:
                raise CheckpointLockError("This graph instance already has an active checkpoint run.")
            tid = thread_id(company_name, str(trade_date), self._run_signature(asset_type, portfolio))
            cache_dir = self.config["data_cache_dir"]
            stack.enter_context(checkpoint_run_lock(cache_dir, company_name, tid))
            # On teardown close SQLite, restore the original graph, then release the run locks.
            stack.callback(setattr, self, "graph", getattr(self, "graph", None))
            saver = stack.enter_context(get_checkpointer(cache_dir, company_name, lock_held=True))
            compiled = self.workflow.compile(checkpointer=saver)
            checkpoint = saver.get_tuple({"configurable": {"thread_id": tid}})
            step = checkpoint.metadata.get("step") if checkpoint is not None else None
            self.graph = compiled
            self._checkpoint_address = (Path(cache_dir).resolve(), company_name.upper(), tid)
            self._checkpointer_ctx = stack.pop_all()
        self._resuming = step is not None
        if step is not None:
            logger.info("Resuming from step %d for %s on %s", step, company_name, trade_date)
        else:
            logger.info("Starting fresh for %s on %s", company_name, trade_date)
        return tid

    @property
    def resuming(self) -> bool:
        return self._resuming

    def checkpoint_input(self, init_state):
        """The value to stream/invoke: ``None`` to resume an existing checkpoint,
        else the initial state for a fresh run.

        LangGraph resumes an interrupted thread when invoked with ``None``;
        re-passing the initial state instead appends it through the message
        reducer, duplicating messages in the resumed state (#1249).
        """
        return None if self._resuming else init_state

    def end_checkpoint(self):
        """Restore the plain uncheckpointed graph after a checkpointed run."""
        stack = getattr(self, "_checkpointer_ctx", None)
        self._checkpointer_ctx = None
        self._checkpoint_address = None
        self._resuming = False
        if stack is not None:
            stack.close()

    @contextmanager
    def checkpoint_scope(self, company_name, trade_date, asset_type: str = "stock", portfolio=None):
        """Context-manager form of begin/end_checkpoint for the propagate path."""
        tid = self.begin_checkpoint(company_name, trade_date, asset_type, portfolio)
        try:
            yield tid
        finally:
            self.end_checkpoint()

    def clear_checkpoint_on_success(self, company_name, trade_date, asset_type: str = "stock", portfolio=None):
        """Drop a completed run's checkpoint so a later run starts fresh (#1249)."""
        if self.config.get("checkpoint_enabled"):
            signature = self._run_signature(asset_type, portfolio)
            cache_dir = self.config["data_cache_dir"]
            address = (Path(cache_dir).resolve(), company_name.upper(), thread_id(company_name, str(trade_date), signature))
            lock_options = {"lock_held": True} if getattr(self, "_checkpoint_address", None) == address else {}
            clear_checkpoint(cache_dir, company_name, str(trade_date), signature, **lock_options)

    def run_settings(self) -> dict:
        """What produces this graph's runs, for the saved report and state log.

        An allowlist: endpoints (a backend_url can carry credentials), keys and
        local paths are never recorded.
        """
        cfg = self.config
        settings = {
            "version": tradingagents.__version__,
            "llm_provider": cfg.get("llm_provider"),
            "deep_think_provider": tier_provider(cfg, "deep") if cfg.get("llm_provider") else None,
            "deep_think_llm": cfg.get("deep_think_llm"),
            "quick_think_provider": tier_provider(cfg, "quick") if cfg.get("llm_provider") else None,
            "quick_think_llm": cfg.get("quick_think_llm"),
            "analysts": list(getattr(self, "selected_analysts", [])),
            "max_debate_rounds": cfg.get("max_debate_rounds"),
            "max_risk_discuss_rounds": cfg.get("max_risk_discuss_rounds"),
            "output_language": cfg.get("output_language"),
            "benchmark_ticker": cfg.get("benchmark_ticker"),
            "execution": dict(cfg.get("execution") or {}),
            "investor_profile": dict(cfg.get("investor_profile") or {}),
            "data_vendors": dict(cfg.get("data_vendors") or {}),
            "tool_vendors": dict(cfg.get("tool_vendors") or {}),
        }
        for key in ("evaluation_horizon_days", "max_position_weight", "benchmark_expected_return", "benchmark_history_years", "sec_earnings_release_enabled", "sec_earnings_release_max_chars",
                    "metric_reconciliation_enabled", "calibration_enabled", "execution_enabled",
                    "news_coverage_enabled", "news_recent_days", "news_event_days",
                    "news_enriched_article_limit", "news_body_max_chars", "related_entities",
                    "stocktwits_baseline_enabled", "stocktwits_baseline_days", "event_calendar_enabled",
                    "inflation_yoy_enabled", "prediction_market_min_volume", "max_tool_rounds",
                    "earnings_remarks_enabled", "earnings_remarks_max_chars", "portfolio_classifications"):
            if key in cfg:
                settings[key] = cfg[key]
        from tradingagents.track_record import code_commit, code_hash, config_hash
        settings["config_hash"] = config_hash(settings)
        settings["code_hash"] = code_hash()
        settings["code_commit"] = code_commit()
        if cfg.get("report_tool_audit_enabled", False):
            settings["report_tool_audit_enabled"] = True
        return settings

    def save_reports(self, final_state, ticker, save_path=None, html=True) -> Path:
        """Write the report tree for a completed run, like the CLI does.

        Programmatic callers get the same on-disk reports the CLI produces. Pass
        an explicit ``save_path`` or let it default under ``results_dir``; the
        report is also written as one HTML page unless ``html`` is False.
        """
        if save_path is None:
            save_path = self.default_report_path(ticker)
        return write_report_tree(final_state, ticker, save_path, settings=self.run_settings(), html=html)

    def default_report_path(self, ticker) -> Path:
        """Where a run's reports go unless told otherwise: under results_dir, stamped now."""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return Path(self.config["results_dir"]) / "reports" / f"{safe_ticker_component(ticker)}_{stamp}"

    def create_run_state(
        self, company_name, trade_date, asset_type: str = "stock", portfolio=None, *, now_utc: datetime | None = None,
    ):
        """Build a run's initial state; propagate() and the CLI both start here.

        Injects the resolved instrument identity for every agent (#814). The
        memory log's lessons are not here: the graph's Memory Log step settles
        and loads them alongside the analysts (see ``_memory_step``).
        """
        moment = as_utc(now_utc) if now_utc is not None else utc_now()
        trade_date = _validate_trade_date(trade_date)
        if asset_type == "stock":
            from tradingagents.agents.context import is_etf_instrument
            if is_etf_instrument(company_name, self.config):
                asset_type = "etf"
        if portfolio is None and self.config.get("portfolio") is not None:
            from tradingagents.portfolio import PortfolioContext
            portfolio = PortfolioContext.model_validate(self.config["portfolio"])
        cap = self.config.get("max_position_weight")
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (float, int)) or not 0 <= cap <= 1):
            raise ValueError("max_position_weight must be null or a fraction between 0 and 1")
        from tradingagents.execution import ExecutionConfig
        ExecutionConfig.model_validate(self.config.get("execution") or {})
        position = portfolio.position_in(company_name) if portfolio is not None else None
        current_quantity = (
            position.quantity if position is not None else (0.0 if portfolio is not None else None)
        )
        execution = self.config.get("execution", {})
        execution_context = (
            "Execution constraints: " + ", ".join(f"{key}={value}" for key, value in execution.items())
            + (f"; current quantity={current_quantity:g}" if current_quantity is not None else "; current quantity=not supplied")
            + "; investor profile: " + ", ".join(
                f"{key}={value}" for key, value in (self.config.get("investor_profile") or {}).items() if key != "horizon"
            )
        )
        state = self.propagator.create_initial_state(
            company_name,
            trade_date,
            asset_type=asset_type,
            instrument_context=self.resolve_instrument_context(company_name, asset_type, trade_date),
            portfolio_context=portfolio.render(company_name) if portfolio is not None else "",
            current_position_quantity=current_quantity,
            execution_config=execution,
        )
        from tradingagents.agents.context import build_run_context
        from tradingagents.benchmark import benchmark_estimate, render_benchmark
        from tradingagents.dataflows.portfolio_valuation import (
            latest_price,
            render_valuation,
            stock_look_through_exposure,
            value_portfolio,
        )
        with run_config(self.config):
            valuation = value_portfolio(portfolio, trade_date, self.config, now_utc=moment) if portfolio else {}
            if valuation:
                held = next((row for row in valuation["positions"]
                             if row["ticker"].upper() == company_name.upper()), {})
                valuation["instrument_price"] = held.get("price")
                if valuation["instrument_price"] is None:
                    with suppress(Exception):
                        valuation["instrument_price"] = latest_price(company_name, trade_date, now_utc=moment)["price"]
            from tradingagents.dataflows.reference_price import get_reference_price

            reference = get_reference_price(company_name, trade_date, now_utc=moment)
            if reference.price is None or not math.isfinite(reference.price) or reference.price <= 0:
                raise ValueError(
                    f"No reference price for {company_name} on {trade_date}: no valid completed daily close "
                    f"from any vendor (got {reference.price!r}). Check the ticker symbol."
                )
            from tradingagents.compute.risk import compute_single_asset_diagnostics
            from tradingagents.dataflows.adjusted_series import load_adjusted_series

            try:
                series = load_adjusted_series(company_name, trade_date, now_utc=moment, asset_type=asset_type)
                diagnostics = compute_single_asset_diagnostics(series, series.expected_sessions)
            except (ValueError, VendorError) as exc:
                diagnostics = {"status": "unavailable", "reason": str(exc)}
            except Exception as exc:
                diagnostics = {"status": "unavailable", "reason": f"Adjusted closes unavailable ({type(exc).__name__})."}
            if valuation:
                if reference.price is not None:
                    valuation["instrument_price"] = reference.price
                valuation["reference_info"] = reference.as_dict()
            benchmark = benchmark_estimate(
                str(trade_date), self.config, target_ticker=company_name,
                current_position=current_quantity, completed_through=reference.price_date,
            )
            stock_exposure = (
                stock_look_through_exposure(
                    valuation, company_name, str(trade_date),
                    output_language=self.config.get("output_language", "zh-CN"),
                )
                if asset_type == "stock" and valuation else ""
            )
        state["portfolio_valuation"] = valuation
        state["run_started_at"] = moment.astimezone().strftime("%Y-%m-%d %H:%M:%S")
        state["run_now_utc"] = moment.isoformat()
        state["quantitative_diagnostics"] = diagnostics
        state["reference_price"] = reference.price
        state["current_price"] = reference.price
        state["reference_price_info"] = reference.as_dict()
        from tradingagents.dataflows.reference_price import render_reference_block
        base_context = state.get("instrument_context") or ""
        if "Reference price (unified" not in base_context:
            state["instrument_context"] = (base_context + "\n" + render_reference_block(reference)).strip()
        state["portfolio_valuation_context"] = render_valuation(valuation) if valuation else "Portfolio not supplied; valuation unavailable."
        if stock_exposure:
            state["look_through_context"] = stock_exposure
            state["portfolio_valuation_context"] += "\n\n" + stock_exposure
        state["benchmark_estimate"] = benchmark
        state["evaluation_horizon_days"] = self.config.get("evaluation_horizon_days", 60)
        state["output_language"] = self.config.get("output_language", "zh-CN")
        state["run_context"] = build_run_context(self.config, state["portfolio_valuation_context"], render_benchmark(benchmark))
        state["run_id"] = uuid.uuid4().hex
        try:
            from tradingagents.dataflows.event_calendar import get_event_calendar
            with run_config(self.config):
                state["event_calendar"] = get_event_calendar(
                    company_name, str(trade_date),
                    (self.config.get("related_entities") or {}).get(company_name.upper(), []),
                )
        except Exception as exc:
            logger.warning("Event calendar unavailable for %s: %s", company_name, type(exc).__name__)
            state["event_calendar"] = "Event calendar unavailable."

        from tradingagents.execution import compute_actionable_rungs
        actionable_rungs = compute_actionable_rungs(
            current_quantity,
            current_price=valuation.get("instrument_price") if valuation else None,
            total_assets=valuation.get("total_assets") if valuation else None,
            cash=valuation.get("cash") if valuation else None,
            max_position_weight=self.config.get("max_position_weight"),
            config=execution,
        )
        state["actionable_rungs"] = actionable_rungs
        state["execution_context"] = execution_context + "\n\n" + actionable_rungs
        return state

    def _memory_step(self, state):
        """The graph's Memory Log step, alongside the analysts (#1428): settle every
        ticker's due decisions (#1445), then return the lessons known by the
        trade date for the Portfolio Manager (#1251).

        Settling fetches prices and asks the model for a reflection per decision,
        so it runs beside the analysts instead of before them. A failure here
        does not end the run: the analysts' work is kept, the lessons already in
        the log are used, and the report says what could not be settled.
        """
        note = ""
        try:
            # Another run settling the same log does the work; this one goes on.
            done = self.settle_all_pending(wait=False)
            if done.failed:
                note = (f"{len(done.failed)} past decision(s) could not be settled this run "
                        "and stay pending.")
        except Exception as exc:
            logger.warning("Settling past decisions failed: %s", exc)
            note = f"Past decisions could not be settled this run ({type(exc).__name__}); they stay pending."
        try:
            past_context = self.memory_log.get_past_context(
                state["company_of_interest"], as_of=self._memory_as_of(state["trade_date"]))
        except Exception as exc:
            logger.warning("Reading the memory log failed: %s", exc)
            past_context = ""
            note = note or f"The memory log could not be read this run ({type(exc).__name__})."
        return {"past_context": past_context, "memory_note": note}

    def settle_pending(self, company_name) -> settlement.Settlement:
        """Settle this ticker's decisions whose holding window has now traded.

        A run settles every due decision alongside its analysts, so its own
        decision stays pending until a later run. A caller that is done
        analyzing a ticker (a backtest sweep, a scheduled job) calls this to
        settle it now. Returns what was settled and what failed.
        """
        with run_config(self.config):
            return settlement.settle_pending(company_name, self.memory_log, self.reflector, self.config)

    def settle_all_pending(self, wait: bool = True) -> settlement.Settlement:
        """Settle every ticker's decisions whose holding window has now traded (#1445).

        For a scheduler whose tickers rotate: a ticker it stops analysing would
        otherwise keep its decisions pending, and their lessons out of later runs.
        With ``wait=False`` a pass already running on the same log is not waited for.
        """
        with run_config(self.config):
            return settlement.settle_all_pending(self.memory_log, self.reflector, self.config, wait=wait)

    def record_decision(self, company_name, trade_date, final_state):
        """Record a finished run: its state log, and its decision in the memory log
        for reflection on the next same-ticker run. propagate() and the CLI both end here."""
        self._log_state(trade_date, final_state)
        decision = final_state.get("final_trade_decision")
        if not decision:
            logger.warning("No final decision for %s on %s; nothing added to the memory log",
                           company_name, trade_date)
            return
        self._record_track(company_name, trade_date, final_state)
        if run_rating(final_state) == "PARSE_ERROR":
            return
        self.memory_log.store_decision(
            ticker=company_name, trade_date=trade_date, final_trade_decision=decision,
            rating=run_rating(final_state),
        )

    def _record_track(self, ticker, as_of_date, state):
        if not self.config.get("track_record_enabled", True):
            return
        from tradingagents.agents.scenario_math import compute_scenario_metrics
        from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv
        from tradingagents.track_record import append_record
        valuation = state.get("portfolio_valuation") or {}
        instrument = next((row for row in valuation.get("positions", [])
                           if row.get("ticker", "").upper() == ticker.upper()), {})
        price = instrument.get("price")
        price_source = instrument.get("source") if price is not None else None
        if price is None:
            try:
                frame = load_ohlcv(ticker, str(as_of_date))
                frame = frame[frame["Date"].astype(str).str[:10] <= str(as_of_date)]
                if not frame.empty:
                    price = float(frame.iloc[-1]["Close"])
                    price_source = "Yahoo dated OHLCV"
            except Exception as exc:
                logger.warning("Track-record price unavailable for %s (%s)", ticker, type(exc).__name__)
        settings = self.run_settings()
        order = state.get("final_order") or {}
        rating = run_rating(state)
        is_parse_error = (rating == "PARSE_ERROR")
        action = "PARSE_ERROR" if is_parse_error else order.get("action", "NO_TRADE")
        decision = state.get("final_decision") or {}
        scenarios = decision.get("scenarios") or []
        reference_price = decision.get("reference_price")
        metrics = {} if is_parse_error else compute_scenario_metrics(
            scenarios, reference_price, state.get("benchmark_estimate"))
        append_record(self.config.get("track_record_path") or
                      str(Path(self.config.get("results_dir") or
                               str(Path(self.config.get("memory_log_path", "/tmp/tradingagents-memory.md")).parent))
                          / "runs" / "track_record.jsonl"), {
            "run_id": state.get("run_id") or uuid.uuid4().hex,
            "ticker": ticker, "as_of_date": str(as_of_date), "price": price,
            "rating": rating, "action": action,
            "current_quantity": state.get("current_position_quantity"),
            # Upstream raw ratings, not aligned to the position; None when unreadable, never Hold.
            "research_rating": (state.get("research_target") or {}).get("rating")
            or extract_rating(state.get("investment_plan")),
            "trader_rating": (state.get("trader_order") or {}).get("rating")
            or extract_rating(state.get("trader_investment_plan")),
            "target": {key: (state.get("final_decision") or {}).get(key)
                       for key in ("target_type", "target_value")},
            "status": "PARSE_ERROR" if is_parse_error else "OK",
            "horizon_days": (state.get("final_decision") or {}).get("horizon_days"),
            "rounding_affected": order.get("rounding_affected"),
            "order_quantity": order.get("order_quantity"),
            "intended_delta": order.get("intended_delta") or state.get("intended_delta"),
            "effective_action": order.get("effective_action") or state.get("effective_action"),
            "price_source": price_source or "unavailable",
            "benchmark": self.config.get("benchmark_ticker") or "QQQ",
            "benchmark_estimate": state.get("benchmark_estimate", {}),
            "horizon": state.get("final_time_horizon") or self.config.get("investor_profile", {}).get("horizon"),
            "version": settings["version"], "config_hash": settings["config_hash"],
            "code_hash": settings["code_hash"], "code_commit": settings["code_commit"],
            "forecast": {
                "reference_price": reference_price,
                "scenarios": [{key: scenario.get(key) for key in
                               ("name", "probability", "price_low", "price_high")}
                              for scenario in scenarios],
                "expected_return": metrics.get("expected_return"),
                "excess_vs_cash": metrics.get("excess_vs_cash"),
                "method": metrics.get("method"),
                "scenario_stats": metrics.get("scenario_stats"),
                "benchmark_expected_return": metrics.get("cash_yield") if metrics.get("primary_is_cash")
                else metrics.get("primary_benchmark_return"),
                "excess_vs_benchmark": metrics.get(metrics.get("primary_excess_key")),
            },
        })

    def _run_graph(self, company_name, trade_date, asset_type: str = "stock",
                   checkpoint_thread_id: str | None = None, portfolio=None):
        """Execute the graph and write the resulting state to disk and memory log."""
        graph_input = None if self._resuming else self.create_run_state(company_name, trade_date, asset_type, portfolio)
        args = self.propagator.get_graph_args()

        # Inject the checkpoint thread_id (from checkpoint_scope) so the same
        # ticker+date+graph-shape resumes; a different one starts fresh (#1089).
        if checkpoint_thread_id is not None:
            args.setdefault("config", {}).setdefault("configurable", {})["thread_id"] = checkpoint_thread_id
            args["durability"] = "sync"

        if self.debug:
            # A state repeats the messages before it, so each prints once (#1027).
            final_state, printed = {}, set()
            for messages, state in self.stream_run(graph_input, **args):
                for msg in messages:
                    key = getattr(msg, "id", None) or (type(msg).__name__, getattr(msg, "content", None))
                    if key not in printed:
                        printed.add(key)
                        msg.pretty_print()
                if state is not None:
                    final_state.update(state)
        else:
            final_state = self.graph.invoke(graph_input, **args)

        self.record_decision(company_name, trade_date, final_state)

        # Clear checkpoint on successful completion to avoid stale state.
        self.clear_checkpoint_on_success(company_name, trade_date, asset_type, portfolio)

        return final_state, run_rating(final_state)

    def stream_run(self, graph_input, **args):
        """Stream a run as ``(messages, state)`` pairs.

        ``messages`` are the agents' messages, the analysts' included. ``state``
        is the run's state after a top-level step; for a step inside an analyst's
        graph it is that analyst's report once filed, else None.

        Each analyst works in a graph of its own, and the run's state takes the
        analysts' reports only when the slowest has finished, so their messages
        and reports come from their own finished steps ("tasks") as they happen.
        """
        args = {**args, "stream_mode": ["values", "tasks"]}
        configurable = (args.get("config") or {}).get("configurable") or {}
        if self.config.get("checkpoint_enabled") or configurable.get("thread_id"):
            args["durability"] = "sync"
        # The graph's own config serves every tool call, as in propagate(), even
        # when the process-wide config has changed since. Each step runs in the
        # run's context, so the caller keeps its own between steps.
        context = run_config_context(self.config)
        stream = context.run(self.graph.stream, graph_input, subgraphs=True, **args)
        try:
            while (step := context.run(next, stream, None)) is not None:
                namespace, mode, chunk = step
                if namespace:
                    result = chunk.get("result") if mode == "tasks" else None
                    if isinstance(result, dict):
                        report = {k: v for k, v in result.items() if k not in {"messages", "tool_audit_records"} and v}
                        if result.get("messages") or report:
                            yield result.get("messages", []), report or None
                elif mode == "values":
                    yield chunk.get("messages", []), chunk
        finally:
            context.run(stream.close)

    def _log_state(self, trade_date, final_state):
        """Write a run's final state to JSON under the run's own ticker."""
        entry = {
            "company_of_interest": final_state["company_of_interest"],
            "trade_date": final_state["trade_date"],
            "market_report": final_state["market_report"],
            "sentiment_report": final_state["sentiment_report"],
            "news_report": final_state["news_report"],
            "fundamentals_report": final_state["fundamentals_report"],
            "investment_debate_state": {
                "bull_history": final_state["investment_debate_state"]["bull_history"],
                "bear_history": final_state["investment_debate_state"]["bear_history"],
                "history": final_state["investment_debate_state"]["history"],
                "current_response": final_state["investment_debate_state"][
                    "current_response"
                ],
            },
            "trader_investment_plan": final_state["trader_investment_plan"],
            "risk_debate_state": {
                "aggressive_history": final_state["risk_debate_state"]["aggressive_history"],
                "conservative_history": final_state["risk_debate_state"]["conservative_history"],
                "neutral_history": final_state["risk_debate_state"]["neutral_history"],
                "history": final_state["risk_debate_state"]["history"],
            },
            "investment_plan": final_state["investment_plan"],
            "final_trade_decision": final_state["final_trade_decision"],
            "final_rating": run_rating(final_state),
            "final_order": final_state.get("final_order", {}),
            "final_decision": final_state.get("final_decision", {}),
            "final_parse_error": final_state.get("final_parse_error", ""),
            "portfolio_valuation": final_state.get("portfolio_valuation", {}),
            "look_through_context": final_state.get("look_through_context", ""),
            "benchmark_estimate": final_state.get("benchmark_estimate", {}),
            "output_language": final_state.get("output_language"),
            "run_settings": self.run_settings(),
        }

        # A ticker that would escape the results directory is rejected.
        safe_ticker = safe_ticker_component(final_state["company_of_interest"])
        directory = Path(self.config["results_dir"]) / safe_ticker / "TradingAgentsStrategy_logs"
        directory.mkdir(parents=True, exist_ok=True)

        log_path = directory / f"full_states_log_{trade_date}.json"
        with open(log_path, "w", encoding="utf-8") as f:
            # Reports can be in any language and this file is read by a person.
            json.dump(entry, f, indent=4, ensure_ascii=False)
