<p align="center">
  <img src="tradingagents/assets/tauric-logo.svg" width="60%" alt="Tauric Research">
</p>

<div align="center" style="line-height: 1;">
  <a href="https://arxiv.org/abs/2412.20138" target="_blank"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2412.20138-B31B1B?logo=arxiv"/></a>
  <a href="https://discord.com/invite/hk9PGKShPK" target="_blank"><img alt="Discord" src="https://img.shields.io/badge/Discord-TradingResearch-7289da?logo=discord&logoColor=white&color=7289da"/></a>
  <a href="https://x.com/TauricResearch" target="_blank"><img alt="X Follow" src="https://img.shields.io/badge/X-TauricResearch-white?logo=x&logoColor=white"/></a>
  <a href="https://github.com/TauricResearch/" target="_blank"><img alt="Community" src="https://img.shields.io/badge/GitHub_Community-TauricResearch-14C290?logo=discourse"/></a>
</div>
<br>
<div align="center">
  <a href="https://github.com/TauricResearch" target="_blank"><img alt="TradingAgents #1 Repository of the Day" src="https://trendshift.io/api/badge/repositories/16192" width="250" height="55"/></a>
</div>
<br>
<div align="center">
  <!-- Keep these links. Translations will automatically update with the README. -->
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=de">Deutsch</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=es">Español</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=fr">français</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=ja">日本語</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=ko">한국어</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=pt">Português</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=ru">Русский</a> | 
  <a href="https://www.readme-i18n.com/TauricResearch/TradingAgents?lang=zh">中文</a>
</div>

---

# TradingAgents: Multi-Agents LLM Financial Trading Framework

## News

<!-- news:start -->
- [2026-10] **TradingAgents v0.7.1** released with decisions scored only on final closes and settled across long market holidays, a fix for model dates that could read filings made after the run date, and fixes to portfolios, prices, SEC statements and reports.
- [2026-10] **TradingAgents v0.7.0** released with runs on your own ChatGPT Plus or Pro plan, backtests scored from the first close after each decision, a note at start-up when a newer release is out, and a wheel attached to each GitHub release.
- [2026-10] **TradingAgents v0.6.0** released with reports saved as one HTML page, a provider per model tier so the managers and analysts can run on different models, past decisions settled for every ticker while the analysts work, and company news read from Yahoo search while Yahoo's news feed is down.

Full release notes are in [CHANGELOG.md](CHANGELOG.md).

<details>
<summary>Earlier news</summary>

- [2026-09] **TradingAgents v0.5.2** released with parallel analysts for a faster analysis, a CLI that runs without prompts from flags such as `--ticker` and `--date`, the run's settings recorded in every report, and backtests that see only data published by each analysis date.
- [2026-09] **TradingAgents v0.5.1** released with a package layout organised by what each module holds (import paths moved), optional Jev screening of social posts, GPT-6 Sol and Luna as the default models, and fixes to run isolation and SEC EDGAR statements.
- [2026-09] **TradingAgents v0.5.0** released with point-in-time integrity across every dated path, SEC EDGAR fundamentals served as filed, backtesting over a ticker and date grid, portfolio-aware runs, and current model lineups across every provider.
- [2026-08] **TradingAgents v0.4.0** released with look-ahead / point-in-time fixes across FRED macro, social sentiment, and the decision-log memory; clearer decision signals; working CLI checkpoint resume; Trader price grounding; and the GPT-5.6 and GLM-5.3 models.
- [2026-07] **TradingAgents v0.3.1** released with correctness and stability fixes: Alpha Vantage look-ahead filtering, graph-router crash-safety, graph-shape-aware checkpoint resume, working crypto sentiment sources, a configurable LLM retry budget, Bedrock API-key auth, and Claude Sonnet 5 / Fable 5 support.
- [2026-06] **TradingAgents v0.3.0** released with a verified data-access contract, an expanded provider registry (NVIDIA, Kimi, Groq, Mistral, Bedrock, and any OpenAI-compatible endpoint), FRED and Polymarket data vendors, a current-generation model catalog, and a CI gate.
- [2026-05] **TradingAgents v0.2.5** released with the grounded Sentiment Analyst, GPT-5.5 etc. model coverage, Qwen/GLM/MiniMax dual-region support, `TRADINGAGENTS_*` env-var configurability with API-key auto-detection, remote Ollama support, non-US alpha benchmarks, and ticker path-traversal hardening.
- [2026-04] **TradingAgents v0.2.4** released with structured-output agents (Research Manager, Trader, Portfolio Manager), LangGraph checkpoint resume, persistent decision log, DeepSeek/Qwen/GLM/Azure provider support, Docker, and a Windows UTF-8 encoding fix.
- [2026-03] **TradingAgents v0.2.3** released with multi-language support, GPT-5.4 family models, unified model catalog, backtesting date fidelity, and proxy support.
- [2026-03] **TradingAgents v0.2.2** released with GPT-5.4/Gemini 3.1/Claude 4.6 model coverage, five-tier rating scale, OpenAI Responses API, Anthropic effort control, and cross-platform stability.
- [2026-02] **TradingAgents v0.2.0** released with multi-provider LLM support (GPT-5.x, Gemini 3.x, Claude 4.x, Grok 4.x) and improved system architecture.
- [2026-01] **Trading-R1** [Technical Report](https://arxiv.org/abs/2509.11420) released, with [Terminal](https://github.com/TauricResearch/Trading-R1) expected to land soon.

</details>
<!-- news:end -->

<div align="center">

🚀 [TradingAgents](#tradingagents-framework) | ⚡ [Installation & CLI](#installation-and-cli) | 🎬 [Demo](https://www.youtube.com/watch?v=90gr5lwjIho) | 📦 [Package Usage](#tradingagents-package) | 🤝 [Contributing](#contributing) | 📄 [Citation](#citation)

</div>

> 🎉 **TradingAgents** officially released! We have received numerous inquiries about the work, and we would like to express our thanks for the enthusiasm in our community.
>
> So we decided to fully open-source the framework. Looking forward to building impactful projects with you!

## TradingAgents Framework

TradingAgents is a multi-agent trading framework that mirrors the dynamics of real-world trading firms. By deploying specialized LLM-powered agents: from fundamental analysts, sentiment experts, and technical analysts, to trader, risk management team, the platform collaboratively evaluates market conditions and informs trading decisions. Moreover, these agents engage in dynamic discussions to pinpoint the optimal strategy.

<p align="center">
  <img src="assets/schema.png" style="width: 100%; height: auto;">
</p>

> TradingAgents framework is designed for research purposes. Trading performance may vary based on many factors, including the chosen backbone language models, model temperature, trading periods, the quality of data, and other non-deterministic factors. [It is not intended as financial, investment, or trading advice.](https://tauric.ai/disclaimer/)

Our framework decomposes complex trading tasks into specialized roles.

### Analyst Team
- Fundamentals Analyst: Evaluates company financials and performance metrics, identifying intrinsic values and potential red flags.
- Sentiment Analyst: Aggregates news headlines, StockTwits, and Reddit chatter into a single sentiment read to gauge short-term market mood.
- News Analyst: Monitors global news and macroeconomic indicators, interpreting the impact of events on market conditions.
- Technical Analyst: Utilizes technical indicators (like MACD and RSI) to detect trading patterns and forecast price movements.

The selected analysts work at the same time, each on its own tools, and the research debate starts once all of their reports are in.

<p align="center">
  <img src="assets/analyst.png" width="100%" style="display: inline-block; margin: 0 2%;">
</p>

### Researcher Team
- Comprises both bullish and bearish researchers who critically assess the insights provided by the Analyst Team. Through structured debates, they balance potential gains against inherent risks.

<p align="center">
  <img src="assets/researcher.png" width="70%" style="display: inline-block; margin: 0 2%;">
</p>

### Trader Agent
- Composes reports from the analysts and researchers to make informed trading decisions, determining the timing and magnitude of trades.

<p align="center">
  <img src="assets/trader.png" width="70%" style="display: inline-block; margin: 0 2%;">
</p>

### Risk Management and Portfolio Manager
- Continuously evaluates portfolio risk by assessing market volatility, liquidity, and other risk factors. The risk management team evaluates and adjusts trading strategies, providing assessment reports to the Portfolio Manager for final decision.
- The Portfolio Manager approves/rejects the transaction proposal. If approved, the order will be sent to the simulated exchange and executed.

<p align="center">
  <img src="assets/risk.png" width="70%" style="display: inline-block; margin: 0 2%;">
</p>

## Installation and CLI

### Installation

Clone TradingAgents:
```bash
git clone https://github.com/TauricResearch/TradingAgents.git
cd TradingAgents
```

TradingAgents needs Python 3.11 or later. Create a virtual environment in any of your favorite environment managers:
```bash
conda create -n tradingagents python=3.13
conda activate tradingagents
```

Or with [uv](https://docs.astral.sh/uv/):
```bash
uv venv --python 3.13
source .venv/bin/activate
```

Install the package and its dependencies (`uv pip install .` with uv):
```bash
pip install .
```

### Docker

Alternatively, run with Docker:
```bash
cp .env.example .env  # add your API keys
docker compose run --rm tradingagents
```

After updating the repository, rebuild the image with `docker compose build`. For a clean release image built strictly from tracked Git files (excluding any untracked local files), build from an audited archive or fresh clone:

```bash
git archive --format=tar HEAD | docker build -t tradingagents -
```

Results, reports, the memory log and the cache live in the `tradingagents_data` volume. To keep them in a folder on the host instead, create the folder and point `TRADINGAGENTS_DATA_DIR` at it, in `.env` or the shell: `mkdir -p data && TRADINGAGENTS_DATA_DIR=./data docker compose run --rm tradingagents`.

For local models with Ollama:
```bash
docker compose --profile ollama run --rm tradingagents-ollama
```

### Required APIs

TradingAgents supports multiple LLM providers. Set the API key for your chosen provider:

```bash
export OPENAI_API_KEY=...          # OpenAI (GPT)
export GOOGLE_API_KEY=...          # Google (Gemini)
export ANTHROPIC_API_KEY=...       # Anthropic (Claude)
export XAI_API_KEY=...             # xAI (Grok)
export DEEPSEEK_API_KEY=...        # DeepSeek
export DASHSCOPE_API_KEY=...       # Qwen (international, dashscope-intl.aliyuncs.com)
export DASHSCOPE_CN_API_KEY=...    # Qwen (China, dashscope.aliyuncs.com)
export ZHIPU_API_KEY=...           # GLM via Z.AI (international)
export ZHIPU_CN_API_KEY=...        # GLM via BigModel (China, open.bigmodel.cn)
export MINIMAX_API_KEY=...         # MiniMax (global, api.minimax.io)
export MINIMAX_CN_API_KEY=...      # MiniMax (China, api.minimaxi.com)
export OPENROUTER_API_KEY=...      # OpenRouter
export MISTRAL_API_KEY=...         # Mistral
export MOONSHOT_API_KEY=...        # Kimi (Moonshot)
export GROQ_API_KEY=...            # Groq
export NVIDIA_API_KEY=...          # NVIDIA NIM
export FRED_API_KEY=...            # FRED macro data (free, optional)
export ALPHA_VANTAGE_API_KEY=...   # Alpha Vantage
export TYPESAFE_API_KEY=...        # Jev social-post screening (optional)
```

For Azure OpenAI, copy `.env.enterprise.example` to `.env.enterprise` and fill in your credentials. With Docker, put these keys in `.env` instead: the image does not include `.env` files.

To run on an eligible ChatGPT plan instead of an API key, choose "Subscription" in the CLI's provider menu, or set `llm_provider: "chatgpt"`. Sign in once with `tradingagents login chatgpt`: it prints an address to open in your browser, which returns to this machine on `127.0.0.1`. When the browser runs on another machine, or TradingAgents runs in Docker (`docker compose run --rm tradingagents login chatgpt`), paste the address the browser ends up on. The sign-in is kept in `~/.tradingagents/chatgpt-auth.json`, and `tradingagents logout chatgpt` revokes it. Runs count toward your plan's usage limits, and the plan does not accept `temperature` or `max_tokens`.

For ChatGPT Business, select the intended workspace on OpenAI's authorization page if it is offered. OpenAI determines [plan eligibility](https://developers.openai.com/siwc/token-sharing-open-source); a Business subscription alone does not guarantee access. An existing connection is [bound to its workspace](https://developers.openai.com/siwc/token-sharing-open-source/sign-in). Only when changing an existing connection's workspace, run `tradingagents logout chatgpt` and then `tradingagents login chatgpt`; this revokes this machine's current connection and registers a new one. If OpenAI returns `subscription_sharing_user_not_eligible`, stop and follow its [eligibility guidance](https://developers.openai.com/siwc/token-sharing-open-source/errors-and-recovery).

If authorization returns `3p_delegated_access_policy_denied` ("Your organization has not enabled access for this app"), ask an authorized organization administrator to confirm the selected workspace belongs to the organization being managed, then review [Admin Console > External Access](https://admin.openai.com/external-access). Review **Access** if TradingAgents is listed, or inspect **Organization defaults**. OpenAI's [tenant administration guidance](https://help.openai.com/en/articles/12289294-managing-your-tenant-in-admin-console) does not guarantee that dynamically registered apps appear here or that a plan-usage permission is available; identity sign-in permission alone does not establish plan access. If the app or relevant permission is unavailable, contact OpenAI Support with the app name, workspace, error code, and request ID. A ChatGPT workspace owner is not automatically a tenant Global Admin. Repeated sign-ins or TradingAgents configuration changes cannot override this organization policy.

Eligible Business workspace owners who also own the receiving API organization can claim [separate API credits](https://developers.openai.com/api/docs/guides/chatgpt-api-credits). After activation, use `llm_provider: "openai"` with an `OPENAI_API_KEY` from the linked API organization. This consumes that organization's API credits; it does not automatically draw from your signed-in ChatGPT plan allowance.

To run on your own Claude subscription instead of an API key, install [Claude Code](https://code.claude.com/docs), sign in once with `claude`, and choose "Claude Code" in the CLI's provider menu, or set `llm_provider: "claude_code"` (`TRADINGAGENTS_LLM_PROVIDER` in `.env`) with Claude model IDs such as `claude-opus-5-5`. Each model call runs the unmodified `claude` binary once in print mode, with your Claude Code settings, CLAUDE.md, hooks, MCP servers and tools left out; `anthropic_effort` sets its effort, and `claude_code_path` points at a `claude` that is not on `PATH`. Claude Code keeps the sign-in, and TradingAgents leaves `ANTHROPIC_API_KEY` out of its environment so the calls stay on the plan. It is meant for your own local use under [Anthropic's terms](https://code.claude.com/docs/en/legal-and-compliance), and runs count toward your plan's usage limits. There is no token streaming, sampling and length settings are not sent, and Claude Code tells the model the real current date, so a run for a past date sees a conflicting "today".

To run on a ChatGPT plan through the Codex CLI instead, including ChatGPT Business, where the sign-in above stops at `3p_delegated_access_policy_denied`, install [Codex](https://developers.openai.com/codex), sign in once with `codex login`, and choose "Codex" in the CLI's provider menu, or set `llm_provider: "codex"` with Codex model IDs such as `gpt-6.1-sol`. Each model call runs the unmodified `codex exec` once, read-only and ephemeral in an empty temporary directory, with your Codex config, rules, shell, web search and other built-in tools left out; `openai_reasoning_effort` sets its reasoning effort. Codex keeps the sign-in, and TradingAgents leaves `OPENAI_API_KEY`, `CODEX_API_KEY` and `OPENAI_BASE_URL` out of its environment so the calls stay on the plan. Runs count toward your plan's Codex usage limits, and past them a Business workspace may draw on its credits. There is no token streaming, sampling and length settings are not sent, and strict output schemas make the model fill every tool argument itself.

For AWS Bedrock, install the extra with `pip install ".[bedrock]"`, set `llm_provider: "bedrock"`, configure AWS credentials (environment variables, `~/.aws/credentials`, or an IAM role) and `AWS_DEFAULT_REGION`, and use a Bedrock model ID, e.g. `us.anthropic.claude-opus-5-5`.

For local models, configure Ollama with `llm_provider: "ollama"`. The default endpoint is `http://localhost:11434/v1`; set `OLLAMA_BASE_URL` to point at a remote `ollama-serve`. Pull models with `ollama pull <name>`, and pick "Custom model ID" in the CLI for any model not listed by default.

For any other OpenAI-compatible server (vLLM, LM Studio, llama.cpp, or a custom relay), use `llm_provider: "openai_compatible"` and set the endpoint via `backend_url` (or `TRADINGAGENTS_LLM_BACKEND_URL`), e.g. `http://localhost:8000/v1` for vLLM or `http://localhost:1234/v1` for LM Studio. The model is whatever your server serves. No key is needed for local servers; set `OPENAI_COMPATIBLE_API_KEY` when the endpoint requires one.

With `TYPESAFE_API_KEY` set, the Sentiment Analyst screens StockTwits and Reddit posts with TypeSafe's Jev before reading them. Posts that are not about the company are dropped, and each source opens with a count of the remaining posts by stance: bullish, bearish, neutral, or unclear. Without the key, posts pass through unscreened. `jev-latest` moves with new releases; set `TYPESAFE_DEFAULT_MODEL` to a versioned ID such as `jev-1.13.0` to hold it fixed across runs. To reach Jev through OpenRouter, put an OpenRouter key in `TYPESAFE_API_KEY` and set `TYPESAFE_BASE_URL=https://openrouter.ai/api`.

For [approved Reddit Data API access](https://support.reddithelp.com/hc/en-us/articles/42728983564564-Responsible-Builder-Policy), set `REDDIT_USER_AGENT` and either `REDDIT_CLIENT_ID` plus `REDDIT_CLIENT_SECRET` for a confidential app, or `REDDIT_ACCESS_TOKEN` for an existing token with read access. TradingAgents searches each community through the official API when credentials are present. Runs without credentials try public RSS, followed by one public HTML search page if RSS fails. The HTML fallback reads dated post cards and their links, reuses the date filter and optional screening, and marks coverage as potentially incomplete. Blocked requests and unrecognized pages are reported as unavailable. Test the API independently of the analysts with:

```bash
.venv/bin/python -c 'from tradingagents.dataflows.vendors.reddit import fetch_reddit_posts; print(fetch_reddit_posts("GOOGL", require_oauth=True))'
```

To check the configured source and its anonymous fallbacks, omit `require_oauth=True`. This fetches posts without running the analysts or generating a research report.

For persistent browser collection, install `pip install ".[reddit-browser]"` and run `.venv/bin/python -m tradingagents.dataflows.vendors.reddit_browser --login`. Sign into Reddit in the ordinary Chrome window that opens, then press Enter in the terminal. TradingAgents closes that window and verifies the saved session. The profile is stored in `reddit-browser` under its data cache directory. Set `TRADINGAGENTS_REDDIT_BROWSER_ENABLED=true` in `.env` to select this source during normal analysis. `TRADINGAGENTS_REDDIT_BROWSER_PROFILE_DIR` can select a dedicated profile directory. This uses the installed Google Chrome and requires a graphical desktop session.

Each collection opens the saved profile, searches the requested communities, reads body excerpts for the per-community output quota, and closes Chrome. If login expires, refresh it with the login command. A busy profile, blocked page or failed community is reported as unavailable. Browser searches cover one rendered page per community, so the output explicitly reports limited coverage. The Codex in-app browser session has a separate profile and requires its own sign-in for this Python collector. Verify the browser source alone with `.venv/bin/python -m tradingagents.dataflows.vendors.reddit_browser GOOGL`.

Alternatively, copy `.env.example` to `.env` and fill in your keys:
```bash
cp .env.example .env
```

### CLI Usage

Launch the interactive CLI:
```bash
tradingagents          # installed command
python -m cli.main     # alternative: run directly from source
```
You will see a screen where you can select your desired tickers, analysis date, LLM provider, research depth, and more. Your previous run's answers come back as the defaults, so pressing Enter accepts them. The `TRADINGAGENTS_*` variables in `.env` still skip their step entirely.

To run without questions, for a scheduled job or a script, answer the per-run steps with flags and the rest with `TRADINGAGENTS_*` variables:
```bash
export TRADINGAGENTS_LLM_PROVIDER=openai TRADINGAGENTS_QUICK_THINK_LLM=gpt-6-luna TRADINGAGENTS_DEEP_THINK_LLM=gpt-6-sol
export TRADINGAGENTS_OUTPUT_LANGUAGE=English TRADINGAGENTS_MAX_DEBATE_ROUNDS=1 TRADINGAGENTS_MAX_RISK_ROUNDS=1
tradingagents --ticker NVDA --date 2026-09-23 --analysts market,news,fundamentals --save --no-show
```
Each flag skips only its own question. Run without a terminal, a missing answer stops the run before it starts and names the flag or variable to set.

At start-up the interactive CLI mentions a newer release and notices from Tauric Research. It checks at most once a day, in the background, and sends nothing about your runs; set `TRADINGAGENTS_NO_UPDATE_CHECK=1` to turn it off. Runs without a terminal never check.

A saved report also includes `complete_report.html`, the report as one page with its sections listed beside the text, for reading in a browser, on a phone or in print. Answering the save question at the prompt also asks about the page and can open it in your browser; `--no-html` skips it, and so does `ta.save_reports(state, "NVDA", html=False)` from Python.

### Markets and tickers

TradingAgents works with any market Yahoo Finance covers, using the exchange-suffixed ticker. Company identity and the alpha benchmark resolve automatically per market.

- US: `AAPL`, `SPY`
- Hong Kong: `0700.HK` · Tokyo: `7203.T` · London: `AZN.L`
- India: `RELIANCE.NS`, `.BO` · Canada: `.TO` · Australia: `.AX`
- China A-shares: Shanghai `.SS`, Shenzhen `.SZ` (e.g. `600519.SS` for Kweichow Moutai)
- Crypto: `BTC-USD`, `ETH-USD`

<p align="center">
  <img src="assets/cli/cli_init.png" width="100%" style="display: inline-block; margin: 0 2%;">
</p>

An interface will appear showing results as they load, letting you track the agent's progress as it runs.

<p align="center">
  <img src="assets/cli/cli_news.png" width="100%" style="display: inline-block; margin: 0 2%;">
</p>

<p align="center">
  <img src="assets/cli/cli_transaction.png" width="100%" style="display: inline-block; margin: 0 2%;">
</p>

## TradingAgents Package

### Implementation Details

We built TradingAgents with LangGraph to ensure flexibility and modularity. The framework supports multiple LLM providers: OpenAI, Google, Anthropic, xAI, DeepSeek, Qwen (Alibaba DashScope, international and China endpoints), GLM (Zhipu), MiniMax (global + China), OpenRouter, Ollama for local models, Azure OpenAI for enterprise, and your own ChatGPT plan.

### Python Usage

To use TradingAgents inside your code, you can import the `tradingagents` module and initialize a `TradingAgentsGraph()` object. The `.propagate()` function will return a decision. You can run `main.py`, here's also a quick example:

```python
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

ta = TradingAgentsGraph(debug=True, config=DEFAULT_CONFIG.copy())

# forward propagate
state, decision = ta.propagate("NVDA", "2026-09-01")
print(decision)

# the same report tree the CLI saves, under results_dir/reports
ta.save_reports(state, "NVDA")
```

You can also adjust the default configuration to set your own choice of LLMs, debate rounds, etc.

```python
from tradingagents.graph.trading_graph import TradingAgentsGraph
from tradingagents.default_config import DEFAULT_CONFIG

config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "openai"        # e.g. openai, google, anthropic, deepseek, groq, ollama; openai_compatible covers any OpenAI-compatible endpoint (vLLM, LM Studio, llama.cpp, ...)
config["deep_think_llm"] = "gpt-6-sol"    # Model for complex reasoning
config["quick_think_llm"] = "gpt-6-luna"   # Model for quick tasks
config["max_debate_rounds"] = 2

ta = TradingAgentsGraph(debug=True, config=config)
_, decision = ta.propagate("NVDA", "2026-09-01")
print(decision)
```

The quick model serves the analysts, researchers, debaters and trader; the deep model serves the research and portfolio managers. Each can run on its own provider, for example the managers on Claude while the rest run on OpenAI:

```python
config["deep_think_provider"] = "anthropic"
config["deep_think_llm"] = "claude-opus-5-5"
```

A tier on its own provider uses that provider's key and default endpoint; set `quick_think_backend_url` or `deep_think_backend_url` for a local or relay endpoint. The `TRADINGAGENTS_DEEP_THINK_PROVIDER` and `TRADINGAGENTS_QUICK_THINK_PROVIDER` variables set them for the CLI, together with the tier's model variable.

See `tradingagents/default_config.py` for all configuration options.

### Fundamentals as filed

US company statements come from SEC EDGAR, which records the date every figure was filed. A run dated in the past reads the statements exactly as they stood that day: a fiscal year that has ended but has not been filed yet is not served, and a figure restated later still reads as first reported. Apple's 2008 total assets were filed as $39.6B and restated to $36.2B in 2010, so a run dated in between reads $39.6B. EDGAR needs no account or API key.

Other companies' statements come from Yahoo Finance, which dates a statement by the period it covers rather than by when it was published. A run dated today reads them; a run dated in the past is told they are withheld, since Yahoo cannot say which figures were public by then.

Insider trades are dated by when they happened, not when they were filed, so a run dated in the past is told they are withheld as well.

SEC asks callers to identify themselves and refuses requests that carry no contact address, so a default one is sent. Set your own so SEC can reach you rather than the project:

```bash
SEC_USER_AGENT="Your Name your@email.com"  # SEC_EDGAR_USER_AGENT remains an alias
```

It covers companies that file with the SEC, including foreign companies listed in the US. Anything else, such as Hong Kong or A-share listings, falls through to the next vendor in the chain. EDGAR's machine-readable filings begin in 2009, and a fourth quarter is reported as unavailable rather than derived, because filers publish it only inside the annual figure.

### Current holdings

By default the agents do not know what you hold, so their guidance is written for a reader who applies it to their own position. Pass a portfolio to have the trader, the risk analysts and the portfolio manager work against your actual book.

```python
from tradingagents.portfolio import PortfolioContext

portfolio = PortfolioContext.model_validate({
    "cash": 25000.0,
    "currency": "USD",
    "positions": [{"ticker": "NVDA", "quantity": 120, "average_price": 150.0}],
})
_, decision = ta.propagate("NVDA", "2026-09-01", portfolio=portfolio)
```

The CLI takes the same content as a JSON file: `tradingagents --portfolio my_book.json`.

An empty `positions` list means a flat book, which is different from passing nothing. A run without a portfolio is never treated as flat.

## Persistence and Recovery

TradingAgents persists two kinds of state across runs.

### Memory log

The memory log is always on. Each completed run appends its decision to `~/.tradingagents/memory/trading_memory.md`. While the analysts of a later run work, TradingAgents settles every logged decision whose holding period has passed: it fetches the realised return (raw, and alpha against the instrument's regional benchmark) and generates a one-paragraph reflection. The Portfolio Manager then reads the most recent decisions for the same ticker plus recent lessons from other tickers, so each analysis carries forward what worked and what didn't. If settling fails, the run goes on and its report says so.

Override the path with `TRADINGAGENTS_MEMORY_LOG_PATH`.

To settle decisions without running an analysis, for a scheduled job, call `ta.settle_all_pending()`; it returns the decisions it settled and any it could not.

### Checkpoint resume

Checkpoint resume is opt-in via `--checkpoint`. When enabled, LangGraph saves state after each node so a crashed or interrupted run resumes from the last successful step instead of starting over. The run view says whether it resumed a saved run or started fresh. Checkpoints are cleared automatically on successful completion.

Per-ticker SQLite databases live at `~/.tradingagents/cache/checkpoints/<TICKER>.db` (override the base with `TRADINGAGENTS_CACHE_DIR`). Use `--clear-checkpoints` to reset all of them before a run.

```bash
tradingagents --checkpoint           # enable for this run
tradingagents --clear-checkpoints    # reset before running
```

```python
config = DEFAULT_CONFIG.copy()
config["checkpoint_enabled"] = True
ta = TradingAgentsGraph(config=config)
_, decision = ta.propagate("NVDA", "2026-09-01")
```

## Evaluating decisions over time

One run gives one decision, which cannot tell you whether the system decides well. `run_backtest` runs the same pipeline over a grid of tickers and dates, writes to a memory log of its own, and scores the decisions whose holding window has since traded.

```python
from tradingagents.backtest import iter_grid, run_backtest, summarize

dates = iter_grid("2026-06-01", "2026-08-01", every_n_days=7)
result = run_backtest(["NVDA", "AAPL"], dates, config, selected_analysts=["market", "news"])
print(summarize(result).render())
```

From the CLI:

```bash
tradingagents backtest NVDA,AAPL --start 2026-06-01 --end 2026-08-01 --every 7
```

Each cell is scored on realized alpha against the instrument's regional benchmark, grouped by rating. A decision is entered at the first close after its date, because a run reads news published after that day's close. Your own memory log is never written to, and re-running the same grid with `run_id=result.run_id` skips the cells that already ran, so an interrupted sweep continues where it stopped.

## Daily swing strategy baseline

For a deterministic price-based baseline, run the daily swing backtest separately
from the LLM decision evaluator:

```bash
python -m tradingagents.swing --ticker QQQ --start 2020-01-01 --end 2026-11-12
```

It buys after a close above both the 50-session moving average and the preceding
20-session high. It exits after a close below the preceding 10-session low or the
50-session average. There is no default time-based exit: positions can stay open
past 20 sessions while their strategy exit signals remain false. Every signal fills at the
following available open; the last close's signal remains unfilled. This is a
research baseline, not a strategy with verified profitability.

The defaults are $10,000 of simulated capital, a 25% allocation **at each entry**,
1 basis point in fees and 5 basis points of adverse slippage **per side**. These
costs are illustrative. There is one long position, no borrowing or shorting,
and no daily rebalancing. Change the assumptions with `--capital`,
`--position-fraction`, `--fee-bps`, and `--slippage-bps`.

Yahoo prices are split/dividend-adjusted. The simulation uses synthetic
fractional units and implies dividend reinvestment; adjusted fill prices are
not historical broker quotes or executable order prices. Cash earns no interest.
An open final position is marked to the last close, with no assumed exit fee.
The full-allocation and allocation-matched buy-and-hold benchmarks enter at the
first evaluated open using the same costs. Returns and drawdowns use every
available daily bar, including initial entry costs.

Each run creates a new directory under `results/swing` containing `prices.csv`
(including indicator warmup), `daily.csv`, `trades.csv`, and `summary.json`.
`--end` is inclusive and Yahoo downloads must end before today in New York, to
exclude partial daily bars. Rerun saved data without a network request:

```bash
RUN_DIR="results/swing/example_run"
python -m tradingagents.swing --ticker QQQ --start 2020-01-01 --end 2026-11-12 \
  --prices-csv "${RUN_DIR}/prices.csv"
```

CSV inputs must contain ordered, unique, timezone-naive `Date` values and
adjusted `Open`, `High`, `Low`, `Close` columns. The default strategy requires
at least 50 price bars before `--start`. Missing OHLC cells and invalid prices
are rejected, never filled. Supplied bars define the trading sessions; this
baseline does not detect omitted sessions using an exchange calendar.
Use separate chronological development, validation and untouched
test periods before prospective paper trading. This command does not connect
to a broker or use LLM API calls.

The default remains `--strategy breakout`. Two research alternatives are
`--strategy trend` (enter above the trend average, exit below it) and
`--strategy pullback` (enter below a short close average while above the trend
average, exit on recovery or trend failure). Configure the windows with
`--trend-days`, `--entry-days`, `--exit-days`, and `--max-holding-days`.
Entry/exit windows are unused by `trend`. Use `--max-holding-days 20` to replay
the old forced-exit rule; omit the option for signal-based exits only. Next-open
execution applies to all three strategies. Summary output also reports market
exposure and the allocation-matched benchmark's drawdown.

For the fixed 23-candidate QQQ comparison, supply adjusted prices from QQQ's
1999 inception, including warmup before 2000:

```bash
python scripts/research_swing.py \
  --prices-csv results/swing_research/QQQ_1999-01-01_2026-11-12_prices.csv \
  --end 2026-11-12 --max-drawdown-pct 10
```

Add `--no-time-limit` to remove the time caps from that same pool. The duplicate
pullback variants then collapse to 17 unique candidates. The comparison retains
the original 20-session baseline and also reruns the original entry/exit rules
with no time cap, so the effect of removing the cap can be inspected separately.
The selected strategy also receives a continuous full-history check. Even if no
candidate passes the early-period filter, later-period diagnostics are saved and
clearly labeled as post-hoc results.

The research script filters on 2000–2014 risk and positive returns, then selects
on 2015–2019 returns subject to the same drawdown limit. It saves the candidate
list before any runs, and freezes selection before checking 2020 onward. Every
candidate keeps the same 25% entry allocation. The legacy pool has holding limits
of at most 20 sessions; `--no-time-limit` removes them. The later-period baseline
was already examined during development;
these are retrospective checks, not untouched evidence. A separate post-hoc
ranking inspects the same pool without changing the selection or default.
All candidates, rules, selection, fills, daily equity, and increased-cost results
are saved under `results/swing_research`. Failure to beat the benchmark or meet
the drawdown target is retained in `comparison.json`.

For the 200-day trend with dynamic sizing, enable `--target-volatility`:

```bash
python -m tradingagents.swing --ticker QQQ --strategy trend --trend-days 200 \
  --target-volatility 0.08 --volatility-days 20 --max-position-fraction 0.5 \
  --start 2020-01-01 --end 2026-11-12
```

Each initial entry still spends 25% of current equity. Subsequent target weights
are `min(50%, volatility target / realized annualized volatility)`, halved when
the 50-session average is at or below the 200-session average. The volatility
estimate uses past close-to-close returns. Signals below the 200-session average
exit the position. Target deviations of at least five percentage points, or
exposure above the cap, trigger next-open rebalancing. Fees and slippage are
charged on every adjustment; cost basis and whole-position P/L include partial
sales. The cap applies after fills; prices can carry exposure above 50% between
fills. A volatility target is a sizing input, not a drawdown guarantee.

Use `python scripts/research_swing.py --dynamic-sizing` with the same data and
date arguments for the fixed six-candidate pool: volatility targets of 4%, 6%,
8%, each estimated over 20 or 60 sessions. The reference is the 200-day trend
with fixed 25% entries. Buy-and-hold still invests 25% initially; average and
maximum exposure are reported for both. Later-period post-hoc winners receive
separate increased-cost and full-history checks. This research does not change
the default strategy.

For selection and reporting over one continuous account since 2000, use:

```bash
python scripts/research_swing.py --full-history \
  --prices-csv results/swing_research/QQQ_1999-01-01_2026-11-12_prices.csv \
  --end 2026-11-12 --max-drawdown-pct 10
```

This fixes a 48-candidate grid before running: 6%, 8%, or 10% volatility targets;
20- or 60-session volatility estimates; 0% or 1% trend buffers; latest-close or
5-close trend signals; and an optional 6% account drawdown brake. Every candidate
starts with a 25% entry, has a 50% target cap and uses no leverage. Selection
maximizes full-history net return subject to the full-history drawdown limit.
Every headline result in this mode covers the entire 2000-to-end account, with
no resets at calendar or evaluation boundaries. All candidates and cost stress
results are retained in `candidates.json` and `candidates.csv`.

`--signal-days 5` compares the last five completed closes' average to the trend
average. `--trend-buffer 0.01` requires an entry above 101% of the trend average
and an exit below 99%. `--drawdown-brake 0.06` halves dynamic target weights and
later entries at a 6% account drawdown; normal sizing resumes after recovery to
3%. The high-water mark is never reset on liquidation. New braked entries are
12.5%; the first entry remains 25%. Signals still fill at the next open and
retain overnight gaps; the brake cannot guarantee a future drawdown ceiling.
These are optional research controls and do not change the default strategy.

The original 24 unsmoothed combinations were evaluated before the additional
24 five-close variants. The full-history results are explicitly historical
optimization on already examined data, with no untouched validation claim.

Uninvested money earns nothing unless the prices CSV has a `CashReturn`
column. That column holds the decimal return of uninvested money from the
prior close to each close, from T-bills or a bond fund. It is applied after
the open fills, to strategy cash and the matched benchmark's cash alike, and
`summary.json` reports `cash_sleeve_pnl`. The research script builds the
column from frozen files. To freeze FRED DTB3 (needs `FRED_API_KEY`) and run
the pre-registered rising-trend entry-filter test:

```bash
python scripts/research_swing.py --save-dtb3 \
  results/swing_research/DTB3_1999-01-01_2026-11-12.csv --end 2026-11-12
python scripts/research_swing.py --robustness \
  --prices-csv results/swing_research/QQQ_1999-01-01_2026-11-12_prices.csv \
  --cash-csv results/swing_research/DTB3_1999-01-01_2026-11-12.csv --end 2026-11-12
```

The test uses DTB3 minus 10 basis points as cash. It compares a 75-point
neighborhood around the 6%/5-close/200-day candidate, with and without
`--entry-slope-days 20`. That option blocks new entries until the trend
average exceeds its value 20 sessions earlier. The decision rule is saved in
`manifest.json` before any backtest runs. On the 2026-11-12 data the filter was
rejected: the drawdown-within-10% share rose only from 29% to 39%, short of the
required +25 percentage points, and the goal-with-cash share fell from 31% to
28%.

A second pre-registered test compares what uninvested money holds: T-bills,
the intermediate Treasury fund VFITX at all times, or VFITX only while its
prior close is above its 200-session average (otherwise T-bills). The matched
benchmark's 75% sleeve holds the same thing as each arm.

```bash
python scripts/research_swing.py --save-prices VFITX \
  results/swing_research/VFITX_1998-01-01_2026-11-12_prices.csv --end 2026-11-12
python scripts/research_swing.py --treasury \
  --prices-csv results/swing_research/QQQ_1999-01-01_2026-11-12_prices.csv \
  --cash-csv results/swing_research/DTB3_1999-01-01_2026-11-12.csv \
  --bond-csv results/swing_research/VFITX_1998-01-01_2026-11-12_prices.csv --end 2026-11-12
```

An arm is adopted only if, against T-bills, its drawdown-within-10% share does
not fall and its median annualized return rises by at least 0.5 percentage
points. On the 2026-11-12 data:

- The always-Treasury arm failed: no point stayed within 10%, mainly
  because of 2022.
- The trend-gated arm was adopted. Its drawdown share rose from 51% to 97%
  and its median annualized return from 4.7% to 6.3%.

Its gains come from falling-rate years. The trend-gated sleeve trailed T-bills
in 2023–2026, and sleeve switching is modelled without trading costs.

The adopted rule had one holdout run on Nasdaq-100 index prices for
1993–1999, a period no earlier search evaluated. `--save-prices` and
`--save-dtb3` download from 1985, or from inception if later. The index file
was trimmed to start at VFITX's inception (1991-10-28) so the bond sleeve is
always defined.

```bash
python scripts/research_swing.py --holdout 1993-01-04 --end 1999-12-31 \
  --prices-csv results/swing_research/NDX_1991-10-28_1999-12-31_prices.csv \
  --cash-csv results/swing_research/DTB3_1985-01-01_1999-12-31.csv \
  --bond-csv results/swing_research/VFITX_1991-10-28_1999-12-31_prices.csv
```

The pass rule is saved before the run. Recorded index opens before 1999
mostly repeat the prior close, so the primary run fills at the next close.

- The drawdown limit held: −5.3% at both cost levels.
- The run did not beat the matched benchmark: +127% versus +277%, against
  +940% for the index alone.
- The trend-gated Treasury sleeve beat a T-bill sleeve: +127% versus +107%.

The index excludes dividends.

`--risk-budget 20` (with the same `--prices-csv`, `--cash-csv`, `--bond-csv`
and `--end` as `--treasury`) keeps that rule fixed and varies only the
position cap and the volatility target, 40 combinations in all.

- **Qualifies:** the worst drawdown stays within the budget over the full
  history (base and stress costs) and in every monthly-start 5- and 10-year
  window.
- **Selected:** the highest median 10-year CAGR among qualifying points whose
  adjacent grid points also qualify.

On the 2026-11-12 data every combination qualified. The neighbour guard
therefore never applied, and the rule chose the grid corner: 100% cap, 20%
target, worst drawdown −19.5%, median 10-year CAGR 10.6%. The 75% cap row
(targets 10–18%) is a flatter area, with a worst drawdown around −14.5% and
a median 10-year CAGR of 8.2–8.7%.

After seeing these results, the user chose a 75% cap and a 14% target as the
research candidate. This post-hoc override is recorded in that run's
`user_choice.json`, together with its daily and trade files.

- **From 2000:** +908%, worst drawdown −13.3% (−14.2% under stress costs),
  versus +749% for QQQ held throughout.
- **From 2010:** +411%, versus +440% for the matched benchmark and +1614% for
  QQQ.

The candidate does not change the default strategy.

`--cross-market NAME=CSV ... --config-json <user_choice.json>` tests that frozen
candidate once on other indexes. It uses zero-interest cash and fills at the
next close, because old index opens are fake. A market passes only if the
worst drawdown stays within 20% for the continuous account (base and stress
costs) and in every monthly 10-year window. A cross-market reference run
(`results/swing_research/<cross_market_run>`) failed in all three markets:

| Market | Worst drawdown | Where it happened |
|---|---:|---|
| Nikkei 225 (from 1966) | −32.9% | 2005–2012 sideways market |
| S&P 500 (from 1929, price only) | −31.6% | 1937–1942 |
| DAX (from 1989) | −21.0% | 1998–1999 |

The QQQ drawdown of −14% therefore understates the rule's risk. Do not retune
the candidate on these results.

Those three indexes then became development data, with FTSE 100, Hang Seng
and CAC 40 kept untouched for validation. A development run
(`results/swing_research/<development_run>`) is reproduced by:

```bash
python scripts/research_swing.py --max-drawdown-pct 20 --end YYYY-MM-DD \
  --develop nikkei=results/swing_research/N225_prices.csv \
            sp500=results/swing_research/GSPC_prices.csv \
            dax=results/swing_research/GDAXI_prices.csv \
  --prices-csv results/swing_research/QQQ_prices.csv \
  --cash-csv results/swing_research/DTB3.csv \
  --bond-csv results/swing_research/VFITX_prices.csv
```

The grid covers a 25–100% cap and a 4–20% target (63 points). It requires
the worst drawdown to stay within 20% on QQQ and all three development indexes
(quarterly-start 10-year windows). The rule chose a 37.5% cap and a 6%
target:

- **Development:** worst drawdown −17.5%, from Nikkei in the window starting
  2006.
- **QQQ:** median 10-year CAGR 5.7% (QQQ 15.2%); since 2000, +388% with a
  −7.7% drawdown.

The one-time validation with `--cross-market ... --config-json
<development_run>/selection.json` failed. Hang Seng
passed at −18.7% and CAC 40 at −12.7%, but FTSE 100 breached the budget:
−20.2% at base cost and −23.9% under stress. FTSE's drawdown is a slow
1985–2025 bleed with zero-interest cash, while UK rates were often well above
zero, so that assumption accounts for part of the breach. In non-US indexes the
rule earned only about 1–3% a year at the median, against 3.5–4.3% for the
indexes.

### Forward paper trading

A frozen strategy config can be tracked with an append-only forward journal.
Run this once each weekday after the previous close and before the 09:30 New
York open:

```bash
RUN_DIR="results/swing_research/example_run"
JOURNAL_DIR="results/paper_swing/example_journal"
python scripts/research_swing.py --paper 2026-01-05 --end 2026-01-02 \
  --config-json "${RUN_DIR}/selection.json" \
  --journal-dir "${JOURNAL_DIR}"
```

`--end` is only a formality here; the run always uses the last complete New
York session. Each run downloads QQQ, VFITX and FRED DTB3, saves them under
`snapshots/<date>/`, and replays the frozen rule from the start date.

It appends one row to `journal.csv` with:

- equity and drawdown;
- the next-open action and target weight;
- whether idle money holds the Treasury fund;
- whether the row was written before the open;
- a SHA-256 hash of the data;
- a `stop` flag once the paper drawdown breaches the configured limit.

The row for the session before the start date records the opening decision.
A second run on the same data adds nothing, and rows are never rewritten.
Weekdays stand in for the exchange calendar, so `next_session` is wrong before
market holidays.

`scripts/paper_swing_daily.sh` wraps that command for scheduled execution
(for example via a macOS `launchd` LaunchAgent or cron). Configure the run
via environment variables (`PAPER_START_DATE`, `PAPER_END_DATE`,
`PAPER_CONFIG_JSON`, `PAPER_JOURNAL_DIR`, and optional `PAPER_LABEL` /
`PAPER_STOP_LABEL`)—either in your LaunchAgent plist's `EnvironmentVariables`
dict or via a local untracked wrapper script:

```bash
PAPER_START_DATE="2026-01-05" \
PAPER_END_DATE="2026-01-02" \
PAPER_CONFIG_JSON="results/swing_research/example_run/selection.json" \
PAPER_JOURNAL_DIR="results/paper_swing/example_journal" \
PAPER_LABEL="Swing paper track" \
  scripts/paper_swing_daily.sh
```

It appends to `run.log` in the journal folder and emits a macOS notification
on failure or a drawdown stop.

If you schedule it with a macOS LaunchAgent (e.g.
`~/Library/LaunchAgents/com.tradingagents.paper-swing.plist`) and your
checkout lives inside a macOS-protected folder such as `~/Desktop` or
`~/Documents`, grant `/bin/zsh` Full Disk Access in System Settings →
Privacy & Security so background jobs can read the repository. To trigger or
unload a custom LaunchAgent:

```bash
launchctl kickstart gui/$(id -u)/com.tradingagents.paper-swing
```

```bash
launchctl bootout gui/$(id -u)/com.tradingagents.paper-swing
rm ~/Library/LaunchAgents/com.tradingagents.paper-swing.plist
```

## Reproducibility

TradingAgents is LLM-driven, so two runs of the same ticker and date can differ. This is expected for a research tool built on language models, not a defect. The variation comes from a few distinct sources, and it helps to separate them.

Language model sampling is non-deterministic. Even at a fixed temperature, providers do not guarantee byte-identical output across calls, and reasoning models (the default GPT-6 family, and any thinking-mode model) vary the most because their internal reasoning is itself sampled.

Live data moves. News, StockTwits, and Reddit return different content as time passes, so a run today sees different inputs than a run last week even for the same historical trade date. Pin the analysis date to hold the price and indicator window fixed, but the social and news sources still reflect "now".

To reduce variation you can lower the sampling temperature. Set `temperature` in your config (or `TRADINGAGENTS_TEMPERATURE` in `.env`); lower values make models that honor it more repeatable. The current curated models are reasoning-first and largely ignore temperature, so for tighter reproducibility name a non-reasoning model in your config, or in `TRADINGAGENTS_DEEP_THINK_LLM` and `TRADINGAGENTS_QUICK_THINK_LLM`. Any model ID your provider serves is accepted, whether or not the picker lists it.

```python
config = DEFAULT_CONFIG.copy()
config["llm_provider"] = "openai"
config["temperature"] = 0.0
# Reasoning models ignore temperature. For tighter reproducibility, name a
# non-reasoning model in deep_think_llm / quick_think_llm.
```

What does not vary anymore: the analyzed company identity is resolved deterministically from the ticker before any agent runs, and the market analyst grounds exact price and indicator claims in a verified data snapshot. Earlier reports of "different companies" or fabricated price levels across runs are addressed by these two mechanisms.

Backtest results are not guaranteed to match any published figure. Returns depend on the model, the temperature, the date range, data quality, and the sampling above. Treat the framework as a research scaffold for studying multi-agent analysis, not as a strategy with a fixed, replicable return.

## Contributing

Contributions are welcome: bug fixes, documentation, and feature ideas; past contributions are credited per release in [`CHANGELOG.md`](CHANGELOG.md).

## Citation

Please reference our work if you find *TradingAgents* provides you with some help :)

```
@misc{xiao2025tradingagentsmultiagentsllmfinancial,
      title={TradingAgents: Multi-Agents LLM Financial Trading Framework}, 
      author={Yijia Xiao and Edward Sun and Di Luo and Wei Wang},
      year={2025},
      eprint={2412.20138},
      archivePrefix={arXiv},
      primaryClass={q-fin.TR},
      url={https://arxiv.org/abs/2412.20138}, 
}
```

### Earnings releases as filed

The fundamentals analyst reads the latest Item 2.02 Form 8-K Exhibit 99.1 before
vendor snapshots. `get_latest_earnings_release(ticker, as_of_date)` filters by
filing date, preserves tables as Markdown, caches source documents, and limits
SEC requests within the process. Set `SEC_USER_AGENT` to your name and contact
email (legacy `SEC_EDGAR_USER_AGENT` is accepted). Set
`sec_earnings_release_enabled=False` to disable this tool, or adjust
`sec_earnings_release_max_chars` (default 30,000) to bound context. A filing or
exhibit that cannot be retrieved is reported as unavailable, never reconstructed.

Metric reconciliation is enabled by `metric_reconciliation_enabled` (default
`True`). The analyst supplies source, period, definition, units and publication
date to `reconcile_fundamental_metrics`; future/undated observations are withheld.
A documented bridge or explicitly different periods is Class A; unresolved
immaterial differences are B, and unresolved material differences are C. Only C
is eligible as a data-conflict risk. The tool does not verify an LLM-supplied
source: reports must retain source citations and component arithmetic.

### Portfolio-aware execution

The five-tier research rating is separate from the executable order. Configure
`execution.allow_fractional`, `execution.allow_short`, and
`execution.rounding` (`nearest`, `floor`, or `ceil`). The Portfolio Manager may
return either `target_shares` or `target_delta_pct`; deterministic code computes
the delta and reports the resulting action, quantity, and rounding impact.
With a flat portfolio, `Underweight` and `Sell` produce `NO_TRADE`, not `SELL`.
A `SHORT` order requires both `allow_short=True` and an explicit short thesis.

### Scenarios and decision tracking

`calibration_enabled=True` asks every decision viewpoint to apply symmetric
standards of evidence, estimate the opportunity cost of waiting, and supply
bull/base/bear scenarios and verifiable reversal conditions. Structured managers
validate probabilities and render probability-weighted returns using scenario
midpoints; benchmark estimates must use the same horizon.

`track_record_enabled=True` appends each run to `results_dir/runs/track_record.jsonl`
(or `track_record_path`). The record contains ticker/date, available close,
rating, action, target, horizon, version, benchmark and a safe settings hash.
It also records the package source hash, a best-effort Git description, and the PM's scenario probabilities, price ranges and computed expected and cash-excess returns; unavailable forecasts remain null.
Evaluate with `python scripts/evaluate_track_record.py --path PATH --output PATH`.
The output JSON has 5/20/60-session returns, excess returns, rating groups and a
recent direction warning. Missing data and incomplete windows remain explicit.
`python scripts/scoreboard.py` compares the ratings with always holding, with the
same-state historical prior alone and with the system's own average position, and
counts same-day reruns whose rating changed; it writes `runs/scoreboard.md`.
After the unchanged total, it groups comparisons by code version and reports daily forecast rank correlation and same-day forecast dispersion.

### News coverage

News analysis uses a configurable 7-day routine window and 60-day major-event
scan. `get_news_coverage(ticker, as_of_date, related_entities)` can include
competitors, customers and suppliers from `related_entities`; summaries are
preferred, article text is only fetched for current runs when enabled, and
headline-only records are labeled. Historical runs are filtered by publication
time and do not use current webpage text as if it were historical evidence.

StockTwits accepts optional `STOCKTWITS_TOKEN` and `STOCKTWITS_MAX_RETRIES`.
The fetcher logs HTTP status and a short, token-redacted body snippet, retries
with bounded exponential backoff, and reports failure reasons. Disable with
`stocktwits_enabled=False`. `stocktwits_baseline_enabled` and
`stocktwits_baseline_days` control local observed daily baselines (90/180 days).
New installations have no historical baseline; unavailable coverage is reported
rather than inferring sentiment from an absolute bullish-tag ratio.

### Event calendar

`get_event_calendar(ticker, as_of_date)` includes verifiable future FOMC, CPI,
employment and company/peer earnings events. Every row includes the event date,
status, schedule publication date and source. Historical runs only accept events
whose schedule was known by `as_of_date`; missing schedule vintages are explicitly
reported as unavailable. Trader and Portfolio Manager prompts receive the nearest
1–3 events and must describe pre/post-event position handling.

### Improvement switches

The improvement features are enabled by default and can be disabled with the
matching `TRADINGAGENTS_*` variables in `.env`: SEC earnings release retrieval,
metric reconciliation, expanded news coverage, calibration guidance,
deterministic execution, event calendar and track-record logging. Long SEC/news
content is bounded by configuration before it reaches an agent. Prediction
markets below `prediction_market_min_volume` (default `$10,000`) are displayed
as reference-only and cannot enter conclusions. Inflation series use same-month
YoY when `inflation_yoy_enabled` is true. Run settings include version, model,
data-vendor, debate-round and configuration-hash fields.


### Strict decision targets and one evaluation horizon

Research Manager, Trader and Portfolio Manager now require native structured
output. All three use `rating`, `target_type` (`shares`, `weight`, `delta_pct`),
`target_value`, `horizon_days`, and `one_line_reason`, plus their role's narrative
fields. A failed parse is retried once against the same schema. A second failure
produces **PARSE_ERROR**, a non-executable `NO_TRADE` record, and a visible report
header. It never becomes a guessed Hold. A model without structured-output
support cannot produce an executable final decision. Prose parsers remain only
for reading old standalone memory entries; the current decision path does not
extract ratings or targets with regular expressions.

```python
config["evaluation_horizon_days"] = 60  # trading sessions, shared by every role
config["max_position_weight"] = None   # no hard position cap; agents cannot invent one
config["benchmark_expected_return"] = None  # or a decimal return, e.g. 0.04
config["benchmark_history_years"] = 3
config["execution"] = {
    "allow_fractional": False,
    "allow_short": False,
    "rounding": "nearest",  # floor and ceil act on absolute order quantity
    "tie_break": "down",    # exact half shares: down=smaller order, up=larger order
}
```

The LLM specifies an unrounded target. Code converts `shares` directly,
`weight` as `total_assets * target_value / price`, or `delta_pct` as
`current_shares * (1 + target_value)`. Code then computes the difference from
current shares and rounds only that order. Reports show target → theoretical
shares → constraints/rounding/tie-break → actual action and quantity. For example,
a theoretical sale of 0.5 shares rounds to zero with `nearest/down`, or a sale of
one share with `nearest/up`. `floor` always reduces absolute quantity and `ceil`
increases it. Existing short-sale protections still apply.

A run values every supplied holding with an unadjusted close on or before the
analysis date and reports the actual price date/source. It adds cash to compute
net assets, position weights and semiconductor/technology exposure. Semiconductor
exposure is included once in technology exposure. `portfolio_classifications`
provides the classification policy. For current runs, missing classifications are
read from the current company industry/sector; historical runs withhold unknown
classifications instead of using a current profile. Extend the mapping using
`semiconductor`, `technology`, or `other`. Missing prices or cash keep total
assets/weights unavailable rather than assuming zero. All amounts must be in a
common portfolio currency; mixed quote currencies require FX conversion and are
not silently summed. The same valuation snapshot reaches every agent.

If no benchmark return is configured, the run uses the arithmetic mean of
completed, overlapping QQQ returns of `evaluation_horizon_days` over the configured
lookback. Benchmark prices are adjusted historical closes, bounded by the run
date. The report names the data source, sample dates and window count, and labels
this as a historical estimate. Insufficient data leaves the estimate unavailable.
The model cannot supply its own benchmark field. A configured return is labeled
as configuration input, using the same horizon. Environment overrides are in
`.env.example`; an explicitly set environment value still overrides defaults.

### Earnings remarks, calendar quality and data diagnostics

`earnings_remarks_enabled` (default true) follows transcript/prepared-remarks
links in SEC releases and issuer IR pages. Set `issuer_ir_pages={"TICKER":
"https://issuer.example/investors"}` when automatic link discovery cannot find
an IR page. The supplement prioritizes forward-looking gross margin, capex and
capital-return paragraphs and has its own `earnings_remarks_max_chars` budget
(default 8,000). HTML and PDF are supported (`pypdf` is installed with the
package). A PDF creation timestamp does not prove publication; undated or
post-cutoff documents are withheld. Fetch errors are shown as unavailable.

Estimated earnings dates are marked **suspicious / 可疑** for weekends, scheduled
US exchange holidays, or deviations of more than seven days from the seasonal
center of the previous four corresponding-quarter announcements. SEC filing
history supplies the dated release history; `earnings_release_history` can supply
verified dates when needed. `exchange_holidays` adds exceptional closures.
Missing history is shown explicitly. No ticker's expected earnings date is
hardcoded to satisfy a regression example.

Default peer mappings include the memory industry (Samsung Electronics, SK
hynix, CXMT, SanDisk and WDC); `related_entities` overrides the mapping per ticker.
Company names and valid ticker queries are handled separately. News diagnostics
write full-text attempts/success rate, source-summary count and headline-only
count to `data_cache_dir/news_coverage_metrics.jsonl` as well as the logging
interface and tool output. A summary is not counted as successful full text.

StockTwits observations now use
`data_cache_dir/stocktwits/sentiment.sqlite3` (override with
`stocktwits_database_path`). Every current run retains its actual labeled counts
and ratio; the latest sample for each day forms the 90/180-day baseline. Dated
legacy JSON samples are imported once. Historical queries never backfill today's
sample into an earlier date. Missing or insufficient samples remain unavailable.

Risk debate defaults to two rounds. Each perspective returns a typed target and
responds to new points without repeating earlier tables or numbers. The graph
checks consensus only after all three speakers finish a full round. It stops
when ratings, horizon and unrounded target agree; parse failures and different
targets cannot trigger consensus. `TRADINGAGENTS_MAX_RISK_ROUNDS` remains an
explicit override. Decision schema changes invalidate old checkpoints; a new run
starts with the new contract. `track_record.jsonl` stores the exact final action,
quantity, target and horizon; PARSE_ERROR records are retained for diagnosis and
excluded from return scoring and rating distributions.


### Follow-up strictness

The follow-up contract is fail-closed: a final decision agent that cannot return
its exact schema twice produces `PARSE_ERROR`; it cannot produce a free-text Hold,
write a normal memory entry, or create an executable order. The same typed target
and final order are copied into `runs/track_record.jsonl`. Existing checkpoints
are isolated by a strict target schema version and must be rerun.

### Standalone News Collector (`scripts/collect_news.py`) & One-Command Pre-Collection

`cli.collect_news` (also runnable via `scripts/collect_news.py`) pre-collects dated
news from Google News RSS, Yahoo Finance RSS, Federal Reserve Monetary Policy
releases, and SEC 8-K filings into the version-3 cache format
(`<TRADINGAGENTS_CACHE_DIR>/news/<TICKER>_<DATE>.json`) read directly by
`tradingagents/dataflows/news_cache.py`.

To automatically collect news **and then run analysis in a single command**, either
pass `--collect-news` per run or set `TRADINGAGENTS_COLLECT_NEWS=true` in `.env`
(existing same-day caches are reused without overwriting; pass `--no-collect-news`
to skip for a specific run):

```bash
# Single command: auto-collect news first, then run analysis (works with or without --ticker)
tradingagents --collect-news --ticker NVDA
tradingagents --collect-news --ticker QQQ
tradingagents --collect-news --ticker GC=F

# Or enable permanently in .env (TRADINGAGENTS_COLLECT_NEWS=true), then just run:
tradingagents --ticker NVDA

# Standalone collector usage & offline checks
python scripts/collect_news.py NVDA
python scripts/collect_news.py --selftest

# Offline replay / archive top-up
RAW_ARCHIVE="$HOME/.tradingagents/news-collector/raw/NVDA_2026-11-11"
python scripts/collect_news.py NVDA 2026-11-11 --replay "$RAW_ARCHIVE" --out /tmp/news-replay
```

Raw RSS archives and scratch SEC/ETF work caches default to
`${TRADINGAGENTS_NEWS_COLLECTOR_DIR:-$HOME/.tradingagents/news-collector}` so
running the collector never leaves untracked artifacts inside the Git repository.
Pass `--news-alias SYM=Name` on `tradingagents` (or `--alias SYM=Name` on
`scripts/collect_news.py`) for tickers absent from the built-in `NAMES` table.
