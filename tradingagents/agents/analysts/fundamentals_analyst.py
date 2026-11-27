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
    etf_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_fundamentals,
    get_income_statement,
    get_insider_transactions,
    get_latest_earnings_release,
    reconcile_fundamental_metrics,
)
from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.reconciliation import RECONCILIATION_INSTRUCTION

STOCK_TOOLS = (
    get_fundamentals,
    get_balance_sheet,
    get_cashflow,
    get_income_statement,
    get_latest_earnings_release,
    get_insider_transactions,
    reconcile_fundamental_metrics,
)

ETF_TOOLS = (etf_fundamentals,)
TOOLS = (*STOCK_TOOLS, *ETF_TOOLS)


def tools_for_asset(asset_type):
    """Share the mode's tool list between the model binding and ToolNode."""
    return ETF_TOOLS if asset_type == "etf" else STOCK_TOOLS


def create_fundamentals_analyst(llm, *, audit_enabled: bool = False):
    def fundamentals_analyst_node(state):
        audit = PrefetchAudit("Fundamentals Analyst", "fundamentals", audit_enabled)
        current_date = state["trade_date"]
        asset_type = state.get("asset_type", "stock")
        instrument_instruction = build_static_instrument_instruction(
            state["company_of_interest"], asset_type
        )
        active_tools = tools_for_asset(asset_type)
        is_etf = asset_type == "etf"

        if is_etf:
            system_message = (
                "You are an ETF fundamental research analyst. Your role is to analyze the fundamental profile, valuation, "
                "and holdings of an Exchange-Traded Fund (ETF) to inform traders. Make sure to provide specific, actionable insights with supporting evidence.\n"
                "First call `etf_fundamentals` to retrieve comprehensive ETF metrics: top 10 holdings and their weights, sector distribution, "
                "holding-weighted trailing P/E and forward P/E, 10-year valuation historical percentiles, weighted earnings growth, "
                "Equity Risk Premium (ERP vs FRED 10-year Treasury yield DGS10), expense ratio, and fund assets/flows.\n"
                "In your report, explicitly cover:\n"
                "1. **Holdings & Concentration**: Top 10 holdings, combined weight, and sector distribution.\n"
                "2. **Valuation & Historical Percentile**: Holding-weighted trailing and forward P/E, and where the current P/E stands relative to the past 10 years (note if historical data is limited).\n"
                "3. **Earnings Growth & Quality**: Weighted forward earnings growth rate of core constituents.\n"
                "4. **Equity Risk Premium (ERP)**: Forward earnings yield minus 10-year Treasury yield (FRED DGS10). Discuss the risk-reward tradeoff vs risk-free government bonds.\n"
                "5. **Expense & Liquidity**: Management expense ratio and tracking quality.\n"
                "Do NOT attempt to look for single-stock 8-K filings, Form 4 insider transactions, or executive commentary, as they do not apply to an ETF basket.\n"
                "Make sure to append a Markdown table at the end of the report summarizing all key fundamental metrics, organized and easy to read."
                + get_language_instruction(state)
            )
        else:
            system_message = (
                "You are a researcher tasked with analyzing fundamental information over the past week about a company. Please write a comprehensive report of the company's fundamental information such as financial documents, company profile, basic company financials, and company financial history to gain a full view of the company's fundamental information to inform traders. Make sure to include as much detail as possible. Provide specific, actionable insights with supporting evidence to help traders make informed decisions."
                + " Make sure to append a Markdown table at the end of the report to organize key points in the report, organized and easy to read."
                + " First call `get_latest_earnings_release` and use the company's filed earnings release as the primary source. Then use `get_fundamentals`, `get_balance_sheet`, `get_cashflow`, and `get_income_statement` for structured cross-checks, and `get_insider_transactions` for recent insider buying and selling. Clearly label every key metric with its value, source, period type (FY/MRQ/TTM/YTD/NTM), and definition. If `get_fundamentals` provides Point-in-Time Valuation Metrics (trailing GAAP/Non-GAAP P/E, Market Cap), report them explicitly along with the calculation methodology. Reconcile conflicts before calling data unreliable."
                + " When management prepared remarks or earnings-call commentary are available, explicitly report management's qualitative statements and forward-looking guidance, specifically: gross margin trends (including FY27 / long-term trajectory), capex pacing and spending discipline, capital return / share buybacks, and secondary earnings call guidance with its source and date."
                + " In your report, explicitly provide: (1) 上季度业绩与发布前一致预期对比: only when the tool output supplies a dated pre-release consensus, compare actual vs consensus by segment and cite that consensus date; if no dated pre-release consensus is available, state that segment-level actual-vs-consensus is unavailable and do not infer or fabricate it; (2) 一致预期补充 0q: report 0q (current upcoming quarter) consensus EPS and revenue estimates in addition to +1q, 0y, +1y."
                + (RECONCILIATION_INSTRUCTION if get_config().get("metric_reconciliation_enabled", True) else "")
                + get_language_instruction(state)
            )

        context = get_runtime_instrument_data_from_state(state)
        data = [HumanMessage(content=wrap_untrusted_data("instrument_and_run_context", context))] if context else []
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
        prompt = prompt.partial(tool_names=", ".join([tool.name for tool in active_tools]))
        prompt = prompt.partial(current_date=current_date)
        prompt = prompt.partial(instrument_instruction=instrument_instruction)

        messages = state["messages"]
        prelude = []
        prefetch_id = "fundamentals:earnings_release"
        # Only inject 8-K earnings release for single-stock companies, skip completely for ETFs
        if not is_etf and get_config().get("sec_earnings_release_enabled", True) and not any(
                isinstance(message, HumanMessage) and message.id == prefetch_id for message in messages):
            release = get_latest_earnings_release.func(state["company_of_interest"], current_date, current_date)
            audit.add("earnings_release", {"ticker": state["company_of_interest"], "as_of_date": current_date}, release)
            prelude = [HumanMessage(id=prefetch_id, content=wrap_untrusted_data("earnings_release", release))]
        result, report = take_turn(prompt, llm, active_tools, [*messages, *prelude])

        return audit.finish({
            "messages": [*prelude, result],
            "fundamentals_report": report,
        })

    return fundamentals_analyst_node
