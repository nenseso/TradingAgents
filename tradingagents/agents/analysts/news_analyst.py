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
from tradingagents.agents.tools import (
    get_event_calendar,
    get_global_news,
    get_macro_indicators,
    get_news,
    get_news_coverage,
    get_prediction_markets,
)

# The tools this analyst is offered; its tool node is built from the same tuple.
TOOLS = (
    get_news,
    get_news_coverage,
    get_event_calendar,
    get_global_news,
    get_macro_indicators,
    get_prediction_markets,
)


def create_news_analyst(llm, *, audit_enabled: bool = False):
    def news_analyst_node(state):
        audit = PrefetchAudit("News Analyst", "news", audit_enabled)
        current_date = state["trade_date"]
        asset_type = state.get("asset_type", "stock")
        asset_label = "company" if asset_type == "stock" else "asset"
        ticker = state.get("company_of_interest", "")
        end_date = state["trade_date"]
        instrument_instruction = build_static_instrument_instruction(ticker, asset_type)

        shared_news = state.get("shared_news")
        reused_news = bool(shared_news)
        news_meta = state.get("news_cache_metadata")
        if not shared_news:
            from tradingagents.dataflows.news_cache import get_or_cache_news
            shared_news, news_meta = get_or_cache_news(ticker, end_date, compare_tickers=state.get("compare_tickers"))
            state["shared_news"] = shared_news
            state["news_cache_metadata"] = news_meta
        dated_args = {"ticker": ticker, "as_of_date": end_date}
        audit.shared_news({**dated_args, "compare_tickers": state.get("compare_tickers")},
                          shared_news, news_meta, reused=reused_news)

        from tradingagents.agents.analysts.sentiment_analyst import (
            get_latest_earnings_release_date,
            tag_outdated_expectations,
        )
        latest_earnings_date = get_latest_earnings_release_date(ticker, end_date)
        audit.add("latest_earnings_date", dated_args, latest_earnings_date, empty_unavailable=True)
        data = [
            HumanMessage(content=wrap_untrusted_data(label, body))
            for label, body in (
                ("instrument_and_run_context", get_runtime_instrument_data_from_state(state)),
                ("shared_news", shared_news),
                ("latest_earnings_date", latest_earnings_date),
            )
            if body
        ]

        system_message = (
            f"You are a news researcher tasked with analyzing recent news and trends over the past week. Please write a comprehensive report of the current state of the world that is relevant for trading and macroeconomics. Use the available tools: get_news(start_date, end_date) for news about the {asset_label} under analysis, get_global_news(curr_date, look_back_days, limit) for broader macroeconomic news, get_macro_indicators(indicator, curr_date, look_back_days) to ground macro commentary in actual data from FRED (e.g. 'cpi', 'core_pce', 'unemployment', 'fed_funds_rate', '10y_treasury', 'yield_curve'), and get_prediction_markets(topic, limit) for live market-implied probabilities of forward-looking events. Call it once per short topic — e.g. 'recession 2026', then a separate call for 'Fed rate cut 2026' — rather than bundling several events into one query. Provide specific, actionable insights with supporting evidence to help traders make informed decisions."
            + """ Make sure to append a Markdown table at the end of the report to organize key points in the report, organized and easy to read."""
            + " Call get_news_coverage with 3–6 business-related competitor/customer/supplier symbols "
            "(or configured entities). Cover both 7-day routine news and the 60-day major-event scan: "
            "financing/guarantees, M&A, customer agreements, competitor partnerships/products, guidance, "
            "regulation and export controls. Separate company-specific events from sector/macro factors; "
            "each item needs its publication date, source and whether summary/body/headline-only."
            "\n\n### 预期时效与时间规范 (Expectation Vintage Requirement):\n"
            "When citing claims of 'beating analyst expectations' / '超预期' / '超出预期', you MUST explicitly specify the date/vintage of that expectation. "
            "Use the latest earnings release date when provided in the data. "
            "Any expectation formulated prior to this latest earnings release date MUST be explicitly labeled as `[发布前的旧预期]` (or `[发布前的旧预期 / Outdated pre-release expectation]`). A 'beat'/'miss' judgement also requires naming the consensus source and its date; without a sourced, dated consensus, make no beat/miss judgement.\n"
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
        report = tag_outdated_expectations(report, latest_earnings_date)

        return audit.finish({
            "messages": [result],
            "news_report": report,
            "shared_news": shared_news,
            "news_cache_metadata": news_meta,
        })

    return news_analyst_node
