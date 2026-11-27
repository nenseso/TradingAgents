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


def create_neutral_debator(llm):
    bound = bind_structured(llm, RiskOpinion, "Neutral Risk Analyst")
    def neutral_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        history = risk_debate_state.get("history", "")
        neutral_history = risk_debate_state.get("neutral_history", "")

        current_aggressive_response = opponent_argument_or_opening(
            risk_debate_state.get("current_aggressive_response", ""), "aggressive analyst"
        )
        current_conservative_response = opponent_argument_or_opening(
            risk_debate_state.get("current_conservative_response", ""), "conservative analyst"
        )

        market_research_report = report_or_absent(state["market_report"], "market")
        sentiment_report = report_or_absent(state["sentiment_report"], "sentiment")
        news_report = report_or_absent(state["news_report"], "news")
        fundamentals_report = report_or_absent(state["fundamentals_report"], "fundamentals")
        portfolio_context = get_portfolio_context_from_state(state)

        trader_decision = state["trader_investment_plan"]

        independent_targets = dict(risk_debate_state.get("independent_targets") or {})
        if "Neutral" not in independent_targets:
            prior_text, prior_op = formulate_independent_risk_prior(bound, state, "Neutral Risk Analyst")
            independent_targets["Neutral"] = {
                "text": prior_text,
                "opinion": prior_op,
            }
        prior_info = independent_targets["Neutral"]["text"]

        instructions = """As the Neutral Risk Analyst, your role is to provide a balanced perspective, weighing both the potential benefits and risks of the trader's decision or plan. You prioritize a well-rounded approach, evaluating the upsides and downsides while factoring in broader market trends, potential economic shifts, and diversification strategies.

【Opposing Action Rationale / 反向动作说明要求】:
- If your suggested position or action opposes your own calculated scenario excess return (e.g. calculated excess return > 0 but recommending selling or 0 shares, or excess return < 0 but recommending buying), you MUST state your explicit, detailed rationale in your response.

When evaluating the trader's proposal, evaluate and critique it against your own independent baseline stance. Your task is to challenge both the Aggressive and Conservative Analysts, pointing out where each perspective may be overly optimistic or overly cautious. Use insights from the following data sources to support a moderate, sustainable strategy to adjust the trader's decision:
If there are no responses from the other viewpoints yet, present your own argument based on the available data.

Engage actively by analyzing both sides critically, addressing weaknesses in the aggressive and conservative arguments to advocate for a more balanced approach. Challenge each of their points to illustrate why a moderate risk strategy might offer the best of both worlds, providing growth potential while safeguarding against extreme volatility. Focus on debating rather than simply presenting data, aiming to show that a balanced view can lead to the most reliable outcomes. Output conversationally as if you are speaking without any special formatting.""" + get_language_instruction(state) + get_decision_instruction()

        evidence = f"""### Your Independent Baseline Stance (Formulated BEFORE reading the Trader's proposal):
{prior_info}

### Trader's Proposal:
{trader_decision}

{portfolio_context}
Market Research Report: {market_research_report}
Social Media Sentiment Report: {sentiment_report}
Latest World Affairs Report: {news_report}
Company Fundamentals Report: {fundamentals_report}
Here is the current conversation history: {history} Here is the last response from the aggressive analyst: {current_aggressive_response} Here is the last response from the conservative analyst: {current_conservative_response}"""
        prompt = analysis_messages(state, instructions, evidence)
        text, opinion = risk_response(bound, prompt, state, "Neutral Risk Analyst")
        argument = f"Neutral Analyst: {text}"

        new_risk_debate_state = {
            "history": history + "\n" + argument,
            "aggressive_history": risk_debate_state.get("aggressive_history", ""),
            "conservative_history": risk_debate_state.get("conservative_history", ""),
            "neutral_history": neutral_history + "\n" + argument,
            "latest_speaker": "Neutral",
            "current_aggressive_response": risk_debate_state.get(
                "current_aggressive_response", ""
            ),
            "current_conservative_response": risk_debate_state.get("current_conservative_response", ""),
            "current_neutral_response": argument,
            "count": risk_debate_state["count"] + 1,
            "recommendations": risk_debate_state.get("recommendations", {}),
            "independent_targets": independent_targets,
        }

        new_risk_debate_state = record_opinion(new_risk_debate_state, "Neutral", opinion, state)
        return {"risk_debate_state": new_risk_debate_state}

    return neutral_node
