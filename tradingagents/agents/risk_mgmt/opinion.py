"""Structured risk recommendations permit deterministic consensus detection."""

from __future__ import annotations

import math

from langchain_core.messages import HumanMessage, SystemMessage

from tradingagents.agents.decision_contract import parse_required
from tradingagents.agents.schemas import StructuredDecision
from tradingagents.agents.structured import StructuredParseError


class RiskOpinion(StructuredDecision):
    argument: str


RISK_EFFICIENCY = (
    "\nDo not repeat tables or numbers already stated. Respond only to new arguments, "
    "changed evidence, and unresolved objections. Return the bound schema with your "
    "rating and unrounded target recommendation plus the argument. Analytical role is "
    "not the investor's objective. Use the run's single horizon and position policy. "
    "State your bull/base/bear scenarios as probabilities and price ranges only. Do not "
    "compute or write a probability-weighted expected return, excess return, or a "
    "per-scenario 'point return': the system computes historical group means for your ranges and appends "
    "them to your argument."
)


def risk_response(bound, prompt: str | list[SystemMessage | HumanMessage], state: dict, role: str):
    if isinstance(prompt, str):
        prompt += RISK_EFFICIENCY
    else:
        system, *data = prompt
        prompt = [system.model_copy(update={"content": system.content + RISK_EFFICIENCY}), *data]
    try:
        opinion = parse_required(bound, prompt, role, RiskOpinion, state)
        raw_arg = opinion.argument
        ref_price = state.get("current_price")
        if not ref_price:
            val = state.get("portfolio_valuation") or {}
            ref_price = val.get("instrument_price")
        benchmark = state.get("benchmark_estimate") or {}
        from tradingagents.agents.decision_contract import (
            calibrate_risk_debate_text,
            risk_scenario_expectation,
        )
        metrics = risk_scenario_expectation(
            raw_arg, reference_price=ref_price, benchmark_expected_return=benchmark
        )
        calibrated_arg = calibrate_risk_debate_text(
            raw_arg, reference_price=ref_price, benchmark_expected_return=benchmark
        )
        if metrics:
            excess_text = "".join(
                f"; excess vs {'DTB3' if key == 'excess_vs_cash' else key.removeprefix('excess_vs_')} "
                f"{metrics[key] * 100:+.2f} percentage points" for key in metrics["excess_order"])
            code_line = (
                f"\n\n**Code-computed from historical scenario means**: "
                f"weighted price ${metrics['weighted_price']:.2f}; "
                f"expected return {metrics['expected_return']:+.2%}{excess_text}."
            )
        else:
            code_line = (
                "\n\n**Code-computed from historical scenario means**: unavailable — valid continuous "
                "bull/base/bear ranges or historical group samples are missing; no expected return is reported, "
                "with no midpoint substitute."
            )
        text = (calibrated_arg + code_line + f"\nRecommendation: {opinion.rating.value}; "
                f"target={opinion.target_value:g} {opinion.target_type.value}; "
                f"horizon={opinion.horizon_days} trading sessions.")
        return text, opinion.model_dump(mode="json")
    except StructuredParseError:
        # A missing vote can never be interpreted as agreement.
        return "Risk recommendation unavailable: structured output could not be parsed.", None


def formulate_independent_risk_prior(bound, state: dict, role: str) -> tuple[str, dict | None]:
    """Formulate an unanchored risk target BEFORE seeing the trader's plan."""
    from tradingagents.agents.context import (
        analysis_messages,
        get_decision_instruction,
        get_language_instruction,
        get_portfolio_context_from_state,
        report_or_absent,
    )
    from tradingagents.agents.decision_contract import decision_instructions
    from tradingagents.agents.structured import NO_EXTERNAL_TOOLS

    market_research_report = report_or_absent(state.get("market_report"), "market")
    sentiment_report = report_or_absent(state.get("sentiment_report"), "sentiment")
    news_report = report_or_absent(state.get("news_report"), "news")
    fundamentals_report = report_or_absent(state.get("fundamentals_report"), "fundamentals")
    portfolio_context = get_portfolio_context_from_state(state)

    role_mandate = ""
    if "Aggressive" in role:
        role_mandate = (
            "Mandate for Aggressive Analyst: You champion taking calculated risk, expanding exposure, "
            "capturing upside potential, and outperforming benchmark returns. Argue for higher risk tolerance and seizing opportunity."
        )
    elif "Conservative" in role:
        role_mandate = (
            "Mandate for Conservative Analyst: You prioritize capital preservation, drawdown defense, "
            "downside protection, and reducing risk exposure. Argue for risk mitigation, hedging, and protecting assets."
        )
    else:
        role_mandate = (
            "Mandate for Neutral Analyst: Provide an objective, balanced, and risk-adjusted assessment, "
            "reconciling upside opportunities with downside risks."
        )

    instructions = f"""You are the {role}. Before reviewing any proposed plan or order from the Trader, independently evaluate the instrument's risk profile.
Formulate your INDEPENDENT baseline risk target allocation (rating, target_type, target_value) and risk mandate rationale.

{role_mandate}

Output your unanchored, independent risk recommendation using the bound schema.
{NO_EXTERNAL_TOOLS}""" + get_language_instruction(state) + get_decision_instruction() + decision_instructions(state)

    evidence = f"""{portfolio_context}
Market Research Report: {market_research_report}
Social Media Sentiment Report: {sentiment_report}
Latest World Affairs Report: {news_report}
Company Fundamentals Report: {fundamentals_report}"""

    prompt = analysis_messages(state, instructions, evidence)
    return risk_response(bound, prompt, state, f"{role} Prior")


def record_opinion(debate: dict, role: str, opinion: dict | None, state: dict) -> dict:
    votes = dict(debate.get("recommendations") or {})
    votes[role] = opinion
    count = debate["count"]
    consensus = False

    role_inversion_detected = debate.get("role_inversion_detected", False)
    role_inversion_details = debate.get("role_inversion_details", "")

    # Role inversion check between Aggressive and Conservative
    if votes.get("Aggressive") and votes.get("Conservative"):
        try:
            from tradingagents.agents.schemas import PortfolioRating, StructuredDecision
            val_agg = StructuredDecision.model_validate(votes["Aggressive"])
            val_cons = StructuredDecision.model_validate(votes["Conservative"])
            curr_qty = state.get("current_position_quantity")
            val = state.get("portfolio_valuation") or {}
            price = val.get("instrument_price")
            assets = val.get("total_assets")

            def _to_target(dec):
                if dec.target_type.value == "shares":
                    return dec.target_value
                if dec.target_type.value == "delta_pct" and curr_qty is not None:
                    return curr_qty * (1 + dec.target_value)
                if dec.target_type.value == "weight" and price and assets and price > 0:
                    return dec.target_value * assets / price
                return None

            t_agg = _to_target(val_agg)
            t_cons = _to_target(val_cons)

            rating_order = {
                PortfolioRating.BUY: 5,
                PortfolioRating.OVERWEIGHT: 4,
                PortfolioRating.HOLD: 3,
                PortfolioRating.UNDERWEIGHT: 2,
                PortfolioRating.SELL: 1,
            }
            r_agg = rating_order.get(val_agg.rating, 3)
            r_cons = rating_order.get(val_cons.rating, 3)

            if t_agg is not None and t_cons is not None:
                if t_agg < t_cons - 1e-4:
                    role_inversion_detected = True
                    role_inversion_details = f"Aggressive target ({t_agg:g} shares) < Conservative target ({t_cons:g} shares)"
            elif r_agg < r_cons:
                role_inversion_detected = True
                role_inversion_details = f"Aggressive rating ({val_agg.rating.value}) < Conservative rating ({val_cons.rating.value})"
        except Exception:
            pass

    # Check only after all three speakers have completed the SAME round.
    if count % 3 == 0 and all(votes.get(k) for k in ("Aggressive", "Conservative", "Neutral")):
        from tradingagents.agents.schemas import StructuredDecision

        normalized = []
        for key in ("Aggressive", "Conservative", "Neutral"):
            value = StructuredDecision.model_validate(
                {field: votes[key][field] for field in StructuredDecision.model_fields}
            )
            target = None
            if value.target_type.value == "shares":
                target = value.target_value
            elif (
                value.target_type.value == "delta_pct"
                and state.get("current_position_quantity") is not None
            ):
                target = state["current_position_quantity"] * (1 + value.target_value)
            elif value.target_type.value == "weight":
                valuation = state.get("portfolio_valuation") or {}
                if valuation.get("instrument_price") and valuation.get("total_assets"):
                    target = (
                        value.target_value
                        * valuation["total_assets"]
                        / valuation["instrument_price"]
                    )
            normalized.append(
                (value.rating, value.horizon_days, value.target_type, value.target_value, target)
            )
        first = normalized[0]
        consensus = all(
            vote[0:2] == first[0:2]
            and (
                math.isclose(vote[4], first[4], abs_tol=1e-8)
                if vote[4] is not None and first[4] is not None
                else vote[2] == first[2] and math.isclose(vote[3], first[3], abs_tol=1e-8)
            )
            for vote in normalized[1:]
        )
        lacks_divergence = False
        lacks_divergence_note = ""
        targets = [vote[4] if vote[4] is not None else vote[3] for vote in normalized]
        if all(math.isclose(t, targets[0], abs_tol=1e-5) for t in targets):
            lacks_divergence = True
            is_en = str(state.get("output_language") or "").lower().startswith("en")
            t_val = targets[0]
            if is_en:
                lacks_divergence_note = f"All three risk analysts suggested identical target sizing ({t_val:g}); debate lacked expected divergence."
            else:
                lacks_divergence_note = f"三方风控在目标仓位建议上高度趋同（均为 {t_val:g}），缺乏预期分歧与充分博弈。"

    return {
        **debate,
        "recommendations": votes,
        "consensus": consensus,
        "role_inversion_detected": role_inversion_detected,
        "role_inversion_details": role_inversion_details,
        "lacks_divergence": lacks_divergence if "lacks_divergence" in locals() else debate.get("lacks_divergence", False),
        "lacks_divergence_note": lacks_divergence_note if "lacks_divergence_note" in locals() else debate.get("lacks_divergence_note", ""),
    }
