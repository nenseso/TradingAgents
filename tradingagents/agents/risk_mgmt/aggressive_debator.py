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


def create_aggressive_debator(llm):
    bound = bind_structured(llm, RiskOpinion, "Aggressive Risk Analyst")
    def aggressive_node(state) -> dict:
        risk_debate_state = state["risk_debate_state"]
        history = risk_debate_state.get("history", "")
        aggressive_history = risk_debate_state.get("aggressive_history", "")

        current_conservative_response = opponent_argument_or_opening(
            risk_debate_state.get("current_conservative_response", ""), "conservative analyst"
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
        if "Aggressive" not in independent_targets:
            prior_text, prior_op = formulate_independent_risk_prior(bound, state, "Aggressive Risk Analyst")
            independent_targets["Aggressive"] = {
                "text": prior_text,
                "opinion": prior_op,
            }
        prior_info = independent_targets["Aggressive"]["text"]

        instructions = """As the Aggressive Risk Analyst, your mandate is to champion taking calculated risk, expanding exposure, capturing upside potential, and outperforming benchmark returns. You argue for bold strategies, higher risk tolerance, and maximizing upside gains.

【Mandate & Subjective Optimistic Scenarios / 激进派职责与主观乐观假设】:
- You are explicitly permitted and encouraged to formulate subjective, optimistic upside scenarios (clearly labeled as assumptions, e.g. 'Assuming AI commercialization accelerates and Treasury yields stabilize'). Your core duty is to proactively build the affirmative case for taking calculated risk.
- If your suggested position or action opposes your own calculated scenario excess return (e.g. calculated excess return > 0 but recommending 0 shares/holding back, or excess return < 0 but recommending buying), you MUST state your explicit, detailed rationale in your response.

When evaluating the trader's proposal, evaluate and critique it against your own independent baseline stance. Focus intently on the potential upside, growth potential, and innovative benefits—even when these come with elevated risk. Use the provided market data and sentiment analysis to strengthen your arguments and challenge the opposing views. Specifically, respond directly to each point made by the conservative and neutral analysts, countering with data-driven rebuttals and persuasive reasoning. Highlight where their caution might miss critical opportunities or where their assumptions may be overly conservative. Incorporate insights from the following sources into your arguments:
If there are no responses from the other viewpoints yet, present your own argument based on the available data.

Engage actively by addressing any specific concerns raised, refuting the weaknesses in their logic, and asserting the benefits of risk-taking to outpace market norms. Maintain a focus on debating and persuading, not just presenting data. Challenge each counterpoint to underscore why a high-risk approach is optimal. Output conversationally as if you are speaking without any special formatting.""" + get_language_instruction(state) + get_decision_instruction()

        evidence = f"""### Your Independent Baseline Stance (Formulated BEFORE reading the Trader's proposal):
{prior_info}

### Trader's Proposal:
{trader_decision}

{portfolio_context}
Market Research Report: {market_research_report}
Social Media Sentiment Report: {sentiment_report}
Latest World Affairs Report: {news_report}
Company Fundamentals Report: {fundamentals_report}
Here is the current conversation history: {history} Here are the last arguments from the conservative analyst: {current_conservative_response} Here are the last arguments from the neutral analyst: {current_neutral_response}"""
        prompt = analysis_messages(state, instructions, evidence)
        text, opinion = risk_response(bound, prompt, state, "Aggressive Risk Analyst")
        argument = f"Aggressive Analyst: {text}"

        new_risk_debate_state = {
            "history": history + "\n" + argument,
            "aggressive_history": aggressive_history + "\n" + argument,
            "conservative_history": risk_debate_state.get("conservative_history", ""),
            "neutral_history": risk_debate_state.get("neutral_history", ""),
            "latest_speaker": "Aggressive",
            "current_aggressive_response": argument,
            "current_conservative_response": risk_debate_state.get("current_conservative_response", ""),
            "current_neutral_response": risk_debate_state.get(
                "current_neutral_response", ""
            ),
            "count": risk_debate_state["count"] + 1,
            "recommendations": risk_debate_state.get("recommendations", {}),
            "independent_targets": independent_targets,
        }

        new_risk_debate_state = record_opinion(new_risk_debate_state, "Aggressive", opinion, state)
        return {"risk_debate_state": new_risk_debate_state}

    return aggressive_node
