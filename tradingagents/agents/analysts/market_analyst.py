from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from tradingagents.agents.analysts.turn import take_turn
from tradingagents.agents.context import (
    DATA_NOT_INSTRUCTIONS,
    build_static_instrument_instruction,
    get_language_instruction,
    get_runtime_instrument_data_from_state,
    wrap_untrusted_data,
)
from tradingagents.agents.tool_audit import PrefetchAudit
from tradingagents.agents.tools import get_indicators, get_stock_data, get_verified_market_snapshot

# The tools this analyst is offered; its tool node is built from the same tuple.
TOOLS = (
    get_stock_data,
    get_indicators,
    get_verified_market_snapshot,
)


def _get_market_breadth_indicator(ticker: str, as_of_date: str) -> str:
    """Breadth from the last completed session, with the data date stated."""
    return _fetch_market_breadth(ticker, as_of_date)[0]


def _fetch_market_breadth(ticker: str, as_of_date: str) -> tuple[str, dict | None]:
    data = None
    try:
        from tradingagents.dataflows.market_breadth import get_market_breadth, render_market_breadth

        data = get_market_breadth(ticker, as_of_date)
        if not data:
            return f"Market Breadth ({ticker.upper()}): Data unavailable.", None
        return render_market_breadth(data), data
    except Exception as exc:
        return f"Market Breadth indicator unavailable: {exc}", data


def create_market_analyst(llm, *, audit_enabled: bool = False):

    def market_analyst_node(state):
        audit = PrefetchAudit("Market Analyst", "market", audit_enabled)
        current_date = state["trade_date"]
        instrument_instruction = build_static_instrument_instruction(
            state["company_of_interest"], state.get("asset_type", "stock")
        )

        is_etf = state.get("asset_type") == "etf" or state.get("company_of_interest", "").upper() in ("QQQ", "SPY")
        breadth_text = ""
        breadth_data = None
        if is_etf:
            ticker_sym = state.get("company_of_interest", "")
            breadth_text, breadth_data = _fetch_market_breadth(ticker_sym, current_date)
            audit.add("market_breadth", {"ticker": ticker_sym, "as_of_date": current_date}, breadth_text,
                      source=(breadth_data or {}).get("source"))

        data = [
            HumanMessage(content=wrap_untrusted_data(label, body))
            for label, body in (
                ("instrument_and_run_context", get_runtime_instrument_data_from_state(state)),
                ("market_breadth", breadth_text),
            )
            if body
        ]

        system_message = (
            """You are a trading assistant tasked with analyzing financial markets. Your role is to select the **most relevant indicators** for a given market condition or trading strategy from the following list. The goal is to choose up to **8 indicators** that provide complementary insights without redundancy. Categories and each category's indicators are:

Moving Averages:
- close_50_sma: 50 SMA: A medium-term trend indicator. Usage: Identify trend direction and serve as dynamic support/resistance. Tips: It lags price; combine with faster indicators for timely signals.
- close_200_sma: 200 SMA: A long-term trend benchmark. Usage: Confirm overall market trend and identify golden/death cross setups. Tips: It reacts slowly; best for strategic trend confirmation rather than frequent trading entries.
- close_10_ema: 10 EMA: A responsive short-term average. Usage: Capture quick shifts in momentum and potential entry points. Tips: Prone to noise in choppy markets; use alongside longer averages for filtering false signals.

MACD Related:
- macd: MACD: Computes momentum via differences of EMAs. Usage: Look for crossovers and divergence as signals of trend changes. Tips: Confirm with other indicators in low-volatility or sideways markets.
- macds: MACD Signal: An EMA smoothing of the MACD line. Usage: Use crossovers with the MACD line to trigger trades. Tips: Should be part of a broader strategy to avoid false positives.
- macdh: MACD Histogram: Shows the gap between the MACD line and its signal. Usage: Visualize momentum strength and spot divergence early. Tips: Can be volatile; complement with additional filters in fast-moving markets.

Momentum Indicators:
- rsi: RSI: Measures momentum to flag overbought/oversold conditions. Usage: Apply 70/30 thresholds and watch for divergence to signal reversals. Tips: In strong trends, RSI may remain extreme; always cross-check with trend analysis.

Volatility Indicators:
- boll: Bollinger Middle: A 20 SMA serving as the basis for Bollinger Bands. Usage: Acts as a dynamic benchmark for price movement. Tips: Combine with the upper and lower bands to effectively spot breakouts or reversals.
- boll_ub: Bollinger Upper Band: Typically 2 standard deviations above the middle line. Usage: Signals potential overbought conditions and breakout zones. Tips: Confirm signals with other tools; prices may ride the band in strong trends.
- boll_lb: Bollinger Lower Band: Typically 2 standard deviations below the middle line. Usage: Indicates potential oversold conditions. Tips: Use additional analysis to avoid false reversal signals.
- atr: ATR: Averages true range to measure volatility. Usage: Set stop-loss levels and adjust position sizes based on current market volatility. Tips: It's a reactive measure, so use it as part of a broader risk management strategy.

Volume-Based Indicators:
- vwma: VWMA: A moving average weighted by volume. Usage: Confirm trends by integrating price action with volume data. Tips: Watch for skewed results from volume spikes; use in combination with other volume analyses.

- Select indicators that provide diverse and complementary information. Avoid redundancy (e.g., do not select both rsi and stochrsi). Also briefly explain why they are suitable for the given market context. When you tool call, please use the exact name of the indicators provided above as they are defined parameters, otherwise your call will fail. Please make sure to call get_stock_data first to retrieve the CSV that is needed to generate indicators. Then use get_indicators with the specific indicator names.

Before writing the final report, call get_verified_market_snapshot for this ticker and the current date, and treat it as the source of truth for any exact OHLCV, price-level, or indicator-value claim. If get_verified_market_snapshot indicates Session status: INTRADAY, do NOT call the latest intraday row a 'close'. Treat it as an uncompleted intraday price, use the snapshot's prior completed session close as the reference baseline for technical analysis and trend benchmarks, and explicitly state this intraday status in your report. If another tool's output conflicts with the verified snapshot, flag the discrepancy rather than inventing a reconciled number. Do not claim historical validation, support/resistance bounces, or exact percentage moves unless they are directly supported by tool output with concrete dates and prices.

Write a very detailed and nuanced report of the trends you observe. Provide specific, actionable insights with supporting evidence to help traders make informed decisions."""
            + """ Make sure to append a Markdown table at the end of the report to organize key points in the report, organized and easy to read."""
            + get_language_instruction(state)
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a helpful AI assistant, collaborating with other assistants."
                    " Use the provided tools to progress towards answering the question."
                    " If you are unable to fully answer, that's OK; another assistant with different tools"
                    " will help where you left off. Execute what you can to make progress."
                    " Report what your tools support; another agent decides the trade."
                    " You have access to the following tools: {tool_names}."
                    " Today's date is {current_date}; treat it as 'now' for all analysis and tool-call date ranges. {instrument_instruction}\n"
                    "{system_message}\n" + DATA_NOT_INSTRUCTIONS,
                ),
                *data,
                MessagesPlaceholder(variable_name="messages"),
            ]
        )

        prompt = prompt.partial(system_message=system_message)
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in TOOLS]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(instrument_instruction=instrument_instruction)

        result, report = take_turn(prompt, llm, TOOLS, state["messages"])

        # The data date belongs in the report even if the narrative omits it.
        if breadth_data:
            report += (
                f"\n\n> **Breadth data provenance**: {breadth_data['eq_ticker']}/{breadth_data['cap_ticker']} "
                f"closes through {breadth_data['data_date']} (last completed session before "
                f"{breadth_data['as_of_date']}); cache key `{breadth_data['cache_key']}`."
            )

        return audit.finish({
            "messages": [result],
            "market_report": report,
        })

    return market_analyst_node
