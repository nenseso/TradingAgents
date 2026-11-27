from typing import Annotated

from langgraph.graph import MessagesState
from typing_extensions import TypedDict

from tradingagents.agents.tool_audit import merge_audit_records


# Researcher team state
class InvestDebateState(TypedDict):
    bull_history: Annotated[
        str, "Bullish Conversation history"
    ]
    bear_history: Annotated[
        str, "Bearish Conversation history"
    ]
    history: Annotated[str, "Conversation history"]
    current_response: Annotated[str, "Latest response"]
    count: Annotated[int, "Length of the current conversation"]


# Risk management team state
class RiskDebateState(TypedDict):
    recommendations: dict
    consensus: bool
    aggressive_history: Annotated[
        str, "Aggressive Agent's Conversation history"
    ]
    conservative_history: Annotated[
        str, "Conservative Agent's Conversation history"
    ]
    neutral_history: Annotated[
        str, "Neutral Agent's Conversation history"
    ]
    history: Annotated[str, "Conversation history"]
    latest_speaker: Annotated[str, "Analyst that spoke last"]
    current_aggressive_response: Annotated[
        str, "Latest response by the aggressive analyst"
    ]
    current_conservative_response: Annotated[
        str, "Latest response by the conservative analyst"
    ]
    current_neutral_response: Annotated[
        str, "Latest response by the neutral analyst"
    ]
    count: Annotated[int, "Length of the current conversation"]


class AgentState(MessagesState):
    tool_audit_records: Annotated[list[dict], merge_audit_records]
    company_of_interest: Annotated[str, "Company that we are interested in trading"]
    asset_type: Annotated[str, "Asset type under analysis such as stock or crypto"]
    instrument_context: Annotated[str, "Deterministic ticker identity resolved at run start"]
    trade_date: Annotated[str, "The analysis date; data is served as of it"]
    run_now_utc: Annotated[str, "Frozen UTC clock for point-in-time price selection"]
    quantitative_diagnostics: Annotated[dict, "Code-owned quantitative diagnostics for the final report"]

    # research step
    market_report: Annotated[str, "Report from the Market Analyst"]
    sentiment_report: Annotated[str, "Report from the Sentiment Analyst"]
    news_report: Annotated[str, "Report from the News Analyst on company and world news"]
    fundamentals_report: Annotated[str, "Report from the Fundamentals Analyst"]

    # researcher team discussion step
    investment_debate_state: Annotated[
        InvestDebateState, "Current state of the debate on if to invest or not"
    ]
    investment_plan: Annotated[str, "Investment plan from the Research Manager"]

    trader_investment_plan: Annotated[str, "Transaction proposal from the Trader"]

    # risk management team discussion step
    risk_debate_state: Annotated[
        RiskDebateState, "Current state of the debate on evaluating risk"
    ]
    final_trade_decision: Annotated[str, "Final decision from the Portfolio Manager"]
    final_rating: Annotated[str, "The Portfolio Manager's 5-tier rating, or REVIEW when it has none"]
    past_context: Annotated[str, "Memory log context for the Portfolio Manager (same-ticker decisions + cross-ticker lessons), written by the Memory Log step"]
    memory_note: Annotated[str, "What the Memory Log step could not settle or read this run, for the report; empty when all went well"]
    portfolio_context: Annotated[str, "Caller-supplied holdings and cash, rendered at run start; empty when not provided"]
    execution_context: Annotated[str, "Deterministic execution settings and current position"]
    current_position_quantity: Annotated[float | None, "Current quantity for the analyzed instrument"]
    execution_config: Annotated[dict, "Execution constraints used for deterministic order resolution"]
    final_order: Annotated[dict, "Deterministic order resolved from rating and target"]
    final_time_horizon: Annotated[str | None, "Final investment horizon"]
    research_target: Annotated[dict, "Structured research target, before execution constraints"]
    final_decision: Annotated[dict, "Structured Portfolio Manager output"]
    final_parse_error: Annotated[str, "Required structured decision parse error, if any"]
    decision_error: Annotated[str, "Required decision schema failure propagated through final nodes"]
    event_calendar: Annotated[str, "Upcoming event calendar for the run"]
    run_id: Annotated[str, "Unique analysis run identity"]
    portfolio_valuation: Annotated[dict, "Point-in-time valuation of all supplied holdings"]
    portfolio_valuation_context: Annotated[str, "Prices, weights, and sector concentration shown to agents"]
    trader_decision: Annotated[dict, "Strict trader target decision"]
    run_context: Annotated[str, "Shared horizon, benchmark and portfolio valuation"]
    evaluation_horizon_days: Annotated[int, "One evaluation horizon for every role"]
    benchmark_estimate: Annotated[dict, "Sourced benchmark estimate fixed outside the model"]
    output_language: Annotated[str, "Explicit report language for this run"]
    shared_news: Annotated[str, "Pre-fetched news shared across analysts"]
    news_cache_metadata: Annotated[dict, "Provenance metadata for cached news"]
    look_through_context: Annotated[str, "Look-through portfolio constituent and sector exposure analysis"]
