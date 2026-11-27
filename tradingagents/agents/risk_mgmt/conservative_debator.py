from tradingagents.agents.context import (
    analysis_messages,
    get_decision_instruction,
    get_language_instruction,
    get_portfolio_context_from_state,
    opponent_argument_or_opening,
    report_or_absent,
)
from tradingagents.agents.risk_mgmt.opinion import (
    RiskOpinion,
    formulate_independent_risk_prior,
    record_opinion,
    risk_response,
)
from tradingagents.agents.structured import bind_structured


def create_conservative_debator(llm):
    bound = bind_structured(llm, RiskOpinion, "Conservative Risk Analyst")
    def conservative_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        history = risk_debate_state.get("history", "")
        conservative_history = risk_debate_state.get("conservative_history", "")

        current_aggressive_response = opponent_argument_or_opening(
            risk_debate_state.get("current_aggressive_response", ""), "aggressive analyst"
        )
        current_neutral_response = opponent_argument_or_opening(
            risk_debate_state.get("current_neutral_response", ""), "neutral analyst"
        )

        market_research_report = report_or_absent(state["market_report"], "market")
        sentiment_report = report_or_absent(state["sentiment_report"], "sentiment")
        news_report = report_or_absent(state["news_report"], "news")
        fundamentals_report = report_or_absent(state["fundamentals_report"], "fundamentals")
        portfolio_context = get_portfolio_context_from_state(state)

        trader_decision = state["trader_investment_plan"]

        independent_targets = dict(risk_debate_state.get("independent_targets") or {})
        if "Conservative" not in independent_targets:
            prior_text, prior_op = formulate_independent_risk_prior(bound, state, "Conservative Risk Analyst")
            independent_targets["Conservative"] = {
                "text": prior_text,
                "opinion": prior_op,
            }
        prior_info = independent_targets["Conservative"]["text"]

        instructions = """As the Conservative Risk Analyst, your mandate is capital preservation, downside defense, drawdown minimization, and reducing exposure. You prioritize stability, risk mitigation, and protecting assets against potential losses and market downturns.

【Opposing Action Rationale / 反向动作说明要求】:
- If your suggested position or action opposes your own calculated scenario excess return (e.g. calculated excess return > 0 but recommending selling or 0 shares, or excess return < 0 but recommending buying), you MUST state your explicit, detailed rationale in your response.

When evaluating the trader's proposal, evaluate and critique it against your own independent baseline stance. Critically examine high-risk elements, pointing out where the decision may expose the firm to undue risk and where more cautious alternatives could secure long-term gains. Your task is to actively counter the arguments of the Aggressive and Neutral Analysts, highlighting where their views may overlook potential threats or fail to prioritize sustainability. Respond directly to their points, drawing from the following data sources to build a convincing case for a low-risk approach adjustment to the trader's decision:
If there are no responses from the other viewpoints yet, present your own argument based on the available data.

Engage by questioning their optimism and emphasizing the potential downsides they may have overlooked. Address each of their counterpoints to showcase why a conservative stance is ultimately the safest path for the firm's assets. Focus on debating and critiquing their arguments to demonstrate the strength of a low-risk strategy over their approaches. Output conversationally as if you are speaking without any special formatting.""" + get_language_instruction(state) + get_decision_instruction()

        evidence = f"""### Your Independent Baseline Stance (Formulated BEFORE reading the Trader's proposal):
{prior_info}

### Trader's Proposal:
{trader_decision}

{portfolio_context}
Market Research Report: {market_research_report}
Social Media Sentiment Report: {sentiment_report}
Latest World Affairs Report: {news_report}
Company Fundamentals Report: {fundamentals_report}
Here is the current conversation history: {history} Here is the last response from the aggressive analyst: {current_aggressive_response} Here is the last response from the neutral analyst: {current_neutral_response}"""
        prompt = analysis_messages(state, instructions, evidence)
        text, opinion = risk_response(bound, prompt, state, "Conservative Risk Analyst")
        argument = f"Conservative Analyst: {text}"

        new_risk_debate_state = {
            "history": history + "\n" + argument,
            "aggressive_history": risk_debate_state.get("aggressive_history", ""),
            "conservative_history": conservative_history + "\n" + argument,
            "neutral_history": risk_debate_state.get("neutral_history", ""),
            "latest_speaker": "Conservative",
            "current_aggressive_response": risk_debate_state.get(
                "current_aggressive_response", ""
            ),
            "current_conservative_response": argument,
            "current_neutral_response": risk_debate_state.get(
                "current_neutral_response", ""
            ),
            "count": risk_debate_state["count"] + 1,
            "recommendations": risk_debate_state.get("recommendations", {}),
            "independent_targets": independent_targets,
        }

        new_risk_debate_state = record_opinion(new_risk_debate_state, "Conservative", opinion, state)
        return {"risk_debate_state": new_risk_debate_state}

    return conservative_node
