import os

_TRADINGAGENTS_HOME = os.path.join(os.path.expanduser("~"), ".tradingagents")

# Single source of truth for env-var → config-key overrides. To expose
# a new config key for environment-based override, add a row here — no
# entry-point script changes required. Coercion is driven by the type
# of the existing default, so users can keep writing plain strings in
# their .env file.
_ENV_OVERRIDES = {
    "TRADINGAGENTS_LLM_PROVIDER":         "llm_provider",
    "TRADINGAGENTS_DEEP_THINK_LLM":       "deep_think_llm",
    "TRADINGAGENTS_QUICK_THINK_LLM":      "quick_think_llm",
    "TRADINGAGENTS_DEEP_THINK_PROVIDER":       "deep_think_provider",
    "TRADINGAGENTS_QUICK_THINK_PROVIDER":      "quick_think_provider",
    "TRADINGAGENTS_DEEP_THINK_BACKEND_URL":    "deep_think_backend_url",
    "TRADINGAGENTS_QUICK_THINK_BACKEND_URL":   "quick_think_backend_url",
    "TRADINGAGENTS_LLM_BACKEND_URL":      "backend_url",
    "TRADINGAGENTS_SEC_EARNINGS_RELEASE_ENABLED": "sec_earnings_release_enabled",
    "TRADINGAGENTS_SEC_EARNINGS_RELEASE_MAX_CHARS": "sec_earnings_release_max_chars",
    "TRADINGAGENTS_METRIC_RECONCILIATION_ENABLED": "metric_reconciliation_enabled",
    "TRADINGAGENTS_NEWS_COVERAGE_ENABLED": "news_coverage_enabled",
    "TRADINGAGENTS_COLLECT_NEWS": "collect_news_before_run",
    "TRADINGAGENTS_CALIBRATION_ENABLED": "calibration_enabled",
    "TRADINGAGENTS_EVALUATION_HORIZON_DAYS": "evaluation_horizon_days",
    "TRADINGAGENTS_MAX_POSITION_WEIGHT": "max_position_weight",
    "TRADINGAGENTS_BENCHMARK_EXPECTED_RETURN": "benchmark_expected_return",
    "TRADINGAGENTS_BENCHMARK_HISTORY_YEARS": "benchmark_history_years",
    "TRADINGAGENTS_EARNINGS_REMARKS_ENABLED": "earnings_remarks_enabled",
    "TRADINGAGENTS_EARNINGS_REMARKS_MAX_CHARS": "earnings_remarks_max_chars",
    "TRADINGAGENTS_STOCKTWITS_DATABASE_PATH": "stocktwits_database_path",
    "TRADINGAGENTS_EXECUTION_ENABLED": "execution_enabled",
    "TRADINGAGENTS_PREDICTION_MARKET_MIN_VOLUME": "prediction_market_min_volume",
    "TRADINGAGENTS_TRACK_RECORD_ENABLED": "track_record_enabled",
    "TRADINGAGENTS_TRACK_RECORD_PATH": "track_record_path",
    "TRADINGAGENTS_EARNINGS_OVERRIDES": "earnings_overrides_path",
    "TRADINGAGENTS_EVENT_CALENDAR_ENABLED": "event_calendar_enabled",
    "TRADINGAGENTS_OUTPUT_LANGUAGE":      "output_language",
    "TRADINGAGENTS_MAX_DEBATE_ROUNDS":    "max_debate_rounds",
    "TRADINGAGENTS_MAX_RISK_ROUNDS":      "max_risk_discuss_rounds",
    "TRADINGAGENTS_MAX_TOOL_ROUNDS":      "max_tool_rounds",
    "TRADINGAGENTS_CHECKPOINT_ENABLED":   "checkpoint_enabled",
    "TRADINGAGENTS_REPORT_TOOL_AUDIT_ENABLED": "report_tool_audit_enabled",
    "TRADINGAGENTS_BENCHMARK_TICKER":     "benchmark_ticker",
    "TRADINGAGENTS_TEMPERATURE":          "temperature",
    "TRADINGAGENTS_STREAMING":            "streaming",
    "TRADINGAGENTS_LLM_MAX_RETRIES":      "llm_max_retries",
    "TRADINGAGENTS_MAX_TOKENS":           "max_tokens",
    # Provider-specific reasoning/thinking knobs (None = each provider's own
    # default). Settable here for non-interactive runs; the CLI also offers an
    # interactive choice, which is skipped when the matching var is set.
    "TRADINGAGENTS_GOOGLE_THINKING_LEVEL":   "google_thinking_level",
    "TRADINGAGENTS_OPENAI_REASONING_EFFORT": "openai_reasoning_effort",
    "TRADINGAGENTS_ANTHROPIC_EFFORT":        "anthropic_effort",
    "TRADINGAGENTS_CLAUDE_CODE_PATH":        "claude_code_path",
    "TRADINGAGENTS_STOP_LOSS_ATR_MULTIPLE":  "stop_loss_atr_multiple",
    "TRADINGAGENTS_ETF_BENCHMARK":          "etf_benchmark",
}


_BOOL_TRUE = ("true", "1", "yes", "on")
_BOOL_FALSE = ("false", "0", "no", "off")


def _coerce(value: str, reference):
    """Coerce env-var string to the type of the existing default value.

    Invalid values raise ``ValueError`` rather than silently falling back to a
    default — a misspelled boolean (e.g. ``treu``) or non-numeric int should fail
    loudly at startup, not quietly misconfigure an unattended run.
    """
    if isinstance(reference, bool):
        normalized = value.strip().lower()
        if normalized in _BOOL_TRUE:
            return True
        if normalized in _BOOL_FALSE:
            return False
        raise ValueError(
            f"expected a boolean ({'/'.join(_BOOL_TRUE + _BOOL_FALSE)}), got {value!r}"
        )
    if isinstance(reference, int) and not isinstance(reference, bool):
        return int(value)
    if isinstance(reference, float):
        return float(value)
    return value


def _apply_env_overrides(config: dict) -> dict:
    """Apply TRADINGAGENTS_* env vars to the config dict in-place."""
    for env_var, key in _ENV_OVERRIDES.items():
        raw = os.environ.get(env_var)
        if raw is None or raw == "":
            continue
        try:
            if key in {"max_position_weight", "benchmark_expected_return"}:
                config[key] = None if raw.strip().lower() in {"null", "none"} else float(raw)
            else:
                config[key] = _coerce(raw, config.get(key))
        except ValueError as exc:
            raise ValueError(f"Invalid value for {env_var}: {exc}") from exc
    return config


def build_default_config() -> dict:
    """The built-in defaults with the TRADINGAGENTS_* environment folded in.

    Read when the package is imported, as DEFAULT_CONFIG; call it again to see
    the environment as it is now.
    """
    return _apply_env_overrides({
        "results_dir": os.getenv("TRADINGAGENTS_RESULTS_DIR") or os.path.join(_TRADINGAGENTS_HOME, "logs"),
        "data_cache_dir": os.getenv("TRADINGAGENTS_CACHE_DIR") or os.path.join(_TRADINGAGENTS_HOME, "cache"),
        "memory_log_path": os.getenv("TRADINGAGENTS_MEMORY_LOG_PATH") or os.path.join(_TRADINGAGENTS_HOME, "memory", "trading_memory.md"),
        # Optional cap on the number of resolved memory log entries. When set,
        # the oldest resolved entries are pruned once this limit is exceeded.
        # Pending entries are never pruned. None disables rotation entirely.
        "memory_log_max_entries": None,
        # LLM settings
        "llm_provider": "openai",
        "deep_think_llm": "gpt-6-sol",
        "quick_think_llm": "gpt-6-luna",
        # When None, each provider's client falls back to its own default endpoint
        # (api.openai.com for OpenAI, generativelanguage.googleapis.com for Gemini, ...).
        # The CLI overrides this per provider when the user picks one. Keeping a
        # provider-specific URL here would leak (e.g. OpenAI's /v1 was previously
        # being forwarded to Gemini, producing malformed request URLs).
        "backend_url": None,
        # A tier may name its own provider and endpoint (#1440): the quick tier serves
        # the analysts, researchers, debaters and trader, the deep tier the managers.
        # None means the tier uses llm_provider and backend_url.
        "quick_think_provider": None,
        "deep_think_provider": None,
        "quick_think_backend_url": None,
        "deep_think_backend_url": None,
        # Provider-specific thinking configuration
        "google_thinking_level": None,      # "high", "minimal", etc.
        "openai_reasoning_effort": None,    # "medium", "high", "low"
        "anthropic_effort": None,           # "high", "medium", "low"
        # Claude Code CLI for the claude_code provider; None finds `claude` on PATH.
        "claude_code_path": None,
        # Sampling temperature, forwarded to every provider when set. None leaves
        # each provider at its own default. Lower values reduce run-to-run
        # variation on models that honor it; reasoning models largely ignore it
        # and no setting makes LLM output bit-identical across runs (see README).
        "temperature": None,
        # Streaming LLM output (SSE / stream: true). When True, the underlying
        # chat model requests streaming responses so intermediate tokens are sent
        # over the wire, avoiding reverse-proxy/CDN gateway timeouts (e.g. Cloudflare 524).
        "streaming": False,
        # SDK retry budget forwarded to every provider chat client. None leaves each
        # provider/SDK at its own default (usually 2). Raise it to ride out bursty
        # 429 throttling on rate-limited deployments instead of aborting a run (#1091).
        "llm_max_retries": None,
        # Cap on output tokens forwarded to every provider chat client. None leaves
        # each provider at its own default. Set it to bound a model that emits
        # unbounded reasoning/output and hangs or trips a gateway idle timeout
        # (e.g. some deepseek-v4-flash deployments, #1204).
        "max_tokens": None,
        # Checkpoint/resume: when True, LangGraph saves state after each node
        # so a crashed run can resume from the last successful step.
        "checkpoint_enabled": False,
        "collect_news_before_run": False,
        "report_tool_audit_enabled": False,
        # Output language for analyst reports and final decision
        "output_language": "zh-CN",
        # Debate and discussion settings
        "max_debate_rounds": 1,
        "max_risk_discuss_rounds": 2,
        "max_recur_limit": 100,
        # Rounds of tool calls an analyst may make before it is asked for its report.
        "max_tool_rounds": 20,
        # Maximum filing text passed to the fundamentals analyst. The source
        # remains cached in full; this only bounds the LLM context.
        "inflation_yoy_enabled": True,
        "prediction_market_liquidity_filter_enabled": True,
        "prediction_market_min_volume": 10000,
        "execution_enabled": True,
        "calibration_enabled": True,
        "track_record_enabled": True,
        "track_record_path": None,
        # Optional JSON list of user-verified earnings dates (ticker/date/timing/
        # source_url/verified_on). Not a data source on its own: entries are
        # surfaced as "user-verified" and never as a vendor confirmation.
        "earnings_overrides_path": None,
        "metric_reconciliation_enabled": True,
        "stop_loss_atr_multiple": 2.0,
        "max_position_weight": None,
        "evaluation_horizon_days": 60,
        "benchmark_expected_return": None,
        "benchmark_history_years": 10,
        "portfolio_classifications": {
            "MU": "semiconductor", "NVDA": "semiconductor", "AVGO": "semiconductor",
            "AMD": "semiconductor", "INTC": "semiconductor", "TSM": "semiconductor",
            "MRVL": "semiconductor", "SNDK": "semiconductor", "CBRS": "semiconductor",
            "AAPL": "technology", "MSFT": "technology", "GOOGL": "technology",
            "GOOG": "technology", "ORCL": "technology", "AMZN": "technology",
            "BABA": "technology", "META": "technology", "QQQ": "technology",
            "MCD": "other", "NKE": "other",
        },
        "execution": {
            "allow_fractional": False,
            "allow_short": False,
            "rounding": "nearest",
            "tie_break": "toward_hold",
        },
        "investor_profile": {
            "risk_tolerance": "medium",
            "horizon": "3-6m",
            "objective": "growth_with_drawdown_control",
        },
        "sec_earnings_release_enabled": True,
        "earnings_remarks_enabled": True,
        "earnings_remarks_max_chars": 25000,
        "issuer_ir_pages": {
            "MU": "https://investors.micron.com",
        },
        "issuer_remarks_urls": {
            "MU": "https://s25.q4cdn.com/621799436/files/doc_financials/2026/q4/Q4-FY26-Prepared-Remarks.pdf",
            "GOOGL": "https://abc.xyz/investor/events/event-details/2026/2026-Q3-Earnings-Call-2026-Ujou16CTw9/",
            "GOOG": "https://abc.xyz/investor/events/event-details/2026/2026-Q3-Earnings-Call-2026-Ujou16CTw9/",
        },
        "earnings_release_history": {},
        "exchange_holidays": [],
        "stocktwits_database_path": None,
        "sec_earnings_release_max_chars": 30_000,
        # News / data fetching parameters
        # Increase for longer lookback strategies or to broaden macro coverage;
        # decrease to reduce token usage in agent prompts.
        "news_coverage_enabled": True,
        "news_recent_days": 7,
        "news_event_days": 60,
        "news_enriched_article_limit": 8,
        "news_body_max_chars": 4000,
        "news_context_max_chars": 40000,
        "news_fetch_body": True,
        "related_entities": {},
        "event_calendar_enabled": True,
        "event_calendar": {},
        "stocktwits_enabled": True,
        "stocktwits_baseline_enabled": True,
        "stocktwits_baseline_days": [90, 180],
        "stocktwits_max_retries": 3,
        "news_article_limit": 20,             # max articles per ticker (ticker-news)
        "global_news_article_limit": 10,      # max articles for global/macro news
        "global_news_lookback_days": 7,       # macro news lookback window
        # Search queries used by get_global_news for macro headlines. Extend or
        # replace to broaden geographic / sector coverage.
        "global_news_queries": [
            "Federal Reserve interest rates inflation",
            "S&P 500 earnings GDP economic outlook",
            "geopolitical risk trade war sanctions",
            "ECB Bank of England BOJ central bank policy",
            "oil commodities supply chain energy",
        ],
        # Data vendor configuration
        # Category-level configuration (default for all tools in category).
        # The configured value is the exact vendor chain — requests are NOT silently
        # routed to vendors you didn't choose. For ordered fallback, list several,
        # e.g. "yfinance,alpha_vantage". "default" uses all available vendors.
        "data_vendors": {
            "core_stock_apis": "alpha_vantage,yfinance",       # Options: alpha_vantage, yfinance
            "technical_indicators": "alpha_vantage,yfinance",  # Options: alpha_vantage, yfinance
            # Statements come from SEC EDGAR as filed (US filers), then Yahoo; the
            # overview and insider tools, which SEC EDGAR does not serve, from Yahoo.
            "fundamental_data": "sec_edgar,alpha_vantage,yfinance",  # Options: sec_edgar, alpha_vantage, yfinance
            "news_data": "alpha_vantage,yfinance",             # Options: alpha_vantage, yfinance
            "macro_data": "fred",                # Options: fred (needs FRED_API_KEY)
            "prediction_markets": "polymarket",  # Options: polymarket (keyless)
        },
        # Tool-level configuration (takes precedence over category-level)
        "tool_vendors": {
            # Example: "get_stock_data": "alpha_vantage",  # Override category default
        },
        # Benchmark for alpha calculation in the reflection layer.
        # ``benchmark_ticker`` (when set) overrides the suffix map for all
        # tickers; leave it None to use ``benchmark_map`` for auto-detection
        # based on the ticker's exchange suffix. QQQ is the default explicit
        # benchmark; set this to None to restore regional benchmark mapping.
        # Trading days from the first close after the analysis date over which a
        # decision's outcome is measured, for reflection and for the backtest figures.
        "holding_period_days": 5,
        "benchmark_ticker": "QQQ",
        "etf_benchmark": "SPY",
        "etf_tickers": ["QQQ", "SPY", "IWM", "DIA", "QQEW", "RSP", "SOXX", "SMH", "XLK", "XLF", "XLE", "VOO", "IVV", "VTI"],
        "benchmark_map": {
            ".NS":  "^NSEI",       # NSE India (Nifty 50)
            ".BO":  "^BSESN",      # BSE India (Sensex)
            ".T":   "^N225",       # Tokyo (Nikkei 225)
            ".TW":  "^TWII",       # Taiwan (TAIEX)
            ".TWO": "^TWII",       # Taipei OTC (TPEx has no Yahoo index; TAIEX)
            ".KS":  "^KS11",       # Korea (KOSPI)
            ".KQ":  "^KQ11",       # Korea (KOSDAQ)
            ".HK":  "^HSI",        # Hong Kong (Hang Seng)
            ".SI":  "^STI",        # Singapore (Straits Times)
            ".L":   "^FTSE",       # London (FTSE 100)
            ".DE":  "^GDAXI",      # Germany (DAX)
            ".PA":  "^FCHI",       # Paris (CAC 40)
            ".AS":  "^AEX",        # Amsterdam (AEX)
            ".SW":  "^SSMI",       # Switzerland (SMI)
            ".MI":  "FTSEMIB.MI",  # Milan (FTSE MIB)
            ".TO":  "^GSPTSE",     # Toronto (TSX Composite)
            ".AX":  "^AXJO",       # Australia (ASX 200)
            ".SS":  "000001.SS",   # Shanghai (SSE Composite)
            ".SZ":  "399001.SZ",   # Shenzhen (SZSE Component)
            ".SA":  "^BVSP",       # B3 Brazil (Ibovespa)
            "":     "SPY",         # default for US-listed tickers (no suffix)
        },

    })


DEFAULT_CONFIG = build_default_config()
