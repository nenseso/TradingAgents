"""Trader: turns the Research Manager's investment plan into a concrete transaction proposal."""

from __future__ import annotations

from langchain_core.messages import AIMessage

from tradingagents.agents.context import (
    analysis_messages,
    get_decision_instruction,
    get_language_instruction,
    get_portfolio_context_from_state,
)
from tradingagents.agents.decision_contract import (
    decision_instructions,
    metric_placeholder_instructions,
    order_from_decision,
    parse_required,
)
from tradingagents.agents.schemas import TraderDecisionContract, render_target_decision
from tradingagents.agents.structured import (
    NO_EXTERNAL_TOOLS,
    StructuredParseError,
    bind_structured,
)
from tradingagents.dataflows.config import get_config


def create_trader(llm, quick_llm=None):
    structured_llm = bind_structured(llm, TraderDecisionContract, "Trader")

    def trader_node(state):
        if state.get("decision_error"):
            return {"trader_investment_plan": "PARSE_ERROR: upstream research decision failed",
                    "decision_error": state["decision_error"], "trader_decision": {}}
        company_name = state["company_of_interest"]
        investment_plan = state["investment_plan"]
        # The research plan digests the debate but loses exact price structure;
        # give the Trader the technical market report so entry/stop levels are
        # grounded in real ATR / support-resistance / current price (#1167). The
        # report is empty when the user did not select the market analyst, so
        # only offer it (and the grounding instruction) when it has content.
        market_report = (state["market_report"] or "").strip()
        portfolio_context = get_portfolio_context_from_state(state)
        event_calendar = state.get("event_calendar", "")

        if market_report:
            grounding = (
                "Ground concrete price levels (entry, stop-loss, position sizing) in the technical "
                "market report's price structure -- current price, support/resistance, ATR, and "
                "volatility -- and use the research plan for direction and strategy. "
            )
            report_section = f"Technical Market Report:\n{market_report}\n\n"
        else:
            grounding = ""
            report_section = ""

        instructions = (
            "You are a trading agent analyzing market data to make investment decisions. "
            "Based on your analysis, provide a specific recommendation to buy, sell, or hold. "
            + grounding
            + "State entry price as an absolute price level in the "
            "instrument's quote currency (for example 189.5), never a percentage "
            "or a range. Note that stop-loss is deterministically computed by code "
            f"as {get_config().get('stop_loss_atr_multiple', 2.0):g}x ATR; "
            "the 200-day SMA is strictly a trend reference, NOT a stop-loss level. "
            + NO_EXTERNAL_TOOLS
            + get_language_instruction(state) + get_decision_instruction()
            + "\n\nMake an informed, strategic trading decision.\n\n"
            "## Output\n\n"
            "Return rating, target_type, target_value, horizon_days and one_line_reason "
            "using the bound schema; include reasoning and available entry price. "
            "Stop-loss is calculated deterministically by code via ATR. "
            "Only code computes the executable order."
        )
        instructions += decision_instructions(state)
        instructions += metric_placeholder_instructions()
        evidence = (
            f"{report_section}"
            f"{portfolio_context}\n\n"
            f"Upcoming event calendar:\n{event_calendar}\n\n"
            f"Proposed Investment Plan:\n{investment_plan}"
        )
        messages = analysis_messages(state, instructions, evidence)
        try:
            decision = parse_required(
                structured_llm,
                messages,
                "Trader",
                TraderDecisionContract,
                state,
                base_llm=llm,
                quick_llm=quick_llm,
            )
            from tradingagents.dataflows.vendors.yahoo.snapshot import calculate_atr_stop_loss
            atr_mult = get_config().get("stop_loss_atr_multiple", 2.0)
            is_short = decision.rating.value == "Sell"
            trade_d = state.get("trade_date")
            if trade_d:
                atr_info = calculate_atr_stop_loss(
                    company_name,
                    trade_d,
                    entry_price=decision.entry_price,
                    is_short=is_short,
                    atr_multiple=atr_mult,
                )
                decision.stop_loss = atr_info["stop_loss"]
                if decision.entry_price <= 0 and atr_info["base_price"] > 0:
                    decision.entry_price = atr_info["base_price"]
            else:
                atr_info = {
                    "stop_loss": decision.stop_loss or (round(decision.entry_price * (1.05 if is_short else 0.95), 2) if decision.entry_price else 0.0),
                    "base_price": decision.entry_price,
                    "note": f"{atr_mult:g}x ATR stop; 200 SMA is reference only",
                }

            from tradingagents.agents.decision_contract import (
                calibrate_numerical_consistency,
                instrument_aliases_from_state,
                portfolio_tickers_from_state,
            )
            from tradingagents.agents.scenario_math import (
                compute_scenario_metrics,
                fill_metric_placeholders,
            )

            research_target = state.get("research_target") or {}
            rm_scenarios = research_target.get("scenarios") or []
            rm_reference = research_target.get("reference_price") or state.get("reference_price")
            benchmark = state.get("benchmark_estimate") or {}
            metrics = (
                compute_scenario_metrics(rm_scenarios, rm_reference, benchmark)
                if (rm_scenarios and rm_reference) else {}
            )
            lang = state.get("output_language")
            aliases = instrument_aliases_from_state(state)
            held_tickers = portfolio_tickers_from_state(state)
            for field in ("reasoning", "position_sizing", "staging_plan", "one_line_reason"):
                value = getattr(decision, field, None)
                if not value:
                    continue
                filled, placeholder_notes = fill_metric_placeholders(value, metrics, lang)
                calibrated, _ = calibrate_numerical_consistency(
                    filled,
                    reference_price=rm_reference,
                    scenarios=rm_scenarios,
                    benchmark_expected_return=benchmark,
                    output_language=lang,
                    extra_notes=placeholder_notes,
                    instrument_aliases=aliases,
                    other_tickers=held_tickers,
                )
                setattr(decision, field, calibrated)

            prefix = "*[由文本抽取]*\n\n" if getattr(decision, "_extracted_from_text", False) else ""
            trader_plan = (prefix + render_target_decision(decision, as_of_date=trade_d, output_language=lang) + f"\n**Reasoning**: {decision.reasoning}"
                           + f"\n**Entry Price**: {decision.entry_price:g}\n**Stop Loss**: {decision.stop_loss:g} ({atr_info['note']})")
            decision_error = ""
        except StructuredParseError as exc:
            decision = None
            decision_error = str(exc)
            trader_plan = f"PARSE_ERROR\n\n**Parse Error**: {decision_error}"

        if decision is not None and get_config().get("execution_enabled", True):
            try:
                order = order_from_decision(decision, state)
                trader_plan += (f"\n**Executable Action**: {order.action}\n"
                                f"**Order Quantity**: {order.order_quantity:g}\n"
                                f"**Execution Detail**: {order.explanation}")
            except ValueError as exc:
                trader_plan += f"\n**Execution unavailable**: {exc}"

        trader_order_dict = order.model_dump() if (decision is not None and "order" in locals()) else None
        return {
            "messages": [AIMessage(content=trader_plan)],
            "trader_investment_plan": trader_plan,
            "decision_error": decision_error,
            "trader_decision": decision.model_dump(mode="json") if decision else {},
            "trader_order": trader_order_dict,
        }

    return trader_node
