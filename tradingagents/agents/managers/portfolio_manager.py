"""Portfolio Manager: synthesises the risk-analyst debate into the final decision.

Uses LangChain's ``with_structured_output`` so the LLM produces a typed
``PortfolioDecision`` directly, in a single call. Its rating is the run's
``final_rating``, and the decision is rendered to markdown as
``final_trade_decision`` for the memory log, CLI display and saved reports.
When a provider does not expose structured output, the agent falls back to
free-text generation and the rating is read from that text.
"""

from __future__ import annotations

import math

from tradingagents.agents.context import (
    analysis_messages,
    get_decision_instruction,
    get_language_instruction,
    get_portfolio_context_from_state,
    is_etf_instrument,
)
from tradingagents.agents.decision_contract import (
    decision_instructions,
    failed_final,
    instrument_aliases_from_state,
    metric_placeholder_instructions,
    order_from_decision,
    parse_required,
    portfolio_tickers_from_state,
)
from tradingagents.agents.rating import align_rating_to_position
from tradingagents.agents.schemas import (
    PortfolioDecisionContract,
    Scenario,
    horizon_label,
    render_scenarios,
    render_target_decision,
)
from tradingagents.agents.structured import NO_EXTERNAL_TOOLS, StructuredParseError, bind_structured
from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.news_cache import price_facts


def create_portfolio_manager(llm, quick_llm=None):
    structured_llm = bind_structured(llm, PortfolioDecisionContract, "Portfolio Manager")

    def portfolio_manager_node(state) -> dict:
        if state.get("decision_error"):
            return failed_final(state, state["decision_error"])
        portfolio_context = get_portfolio_context_from_state(state)

        history = state["risk_debate_state"]["history"]
        risk_recommendations = state["risk_debate_state"].get("recommendations", {})
        risk_debate_state = state["risk_debate_state"]
        research_plan = state["investment_plan"]
        trader_plan = state["trader_investment_plan"]
        execution_context = state.get("execution_context", "")
        event_calendar = state.get("event_calendar", "")
        stock_fundamentals = state.get("fundamentals_report", "") if state.get("asset_type") == "stock" else ""
        fundamentals_context = f"Stock fundamentals and sourced management guidance:\n{stock_fundamentals}" if stock_fundamentals else ""

        past_context = state.get("past_context", "")
        lessons_line = (
            f"- Lessons from prior decisions and outcomes:\n{past_context}\n"
            if past_context
            else ""
        )

        research_target_prior = state.get("research_target") or {}
        rm_scens_prior = research_target_prior.get("scenarios") or []
        rm_scenario_data = ""
        rm_scenario_instruction = ""
        if rm_scens_prior:
            try:
                class _TempScenPlan:
                    def __init__(self, scens, ref_p):
                        self.scenarios = [Scenario(**s) if isinstance(s, dict) else s for s in scens]
                        self.reference_price = ref_p or 0.0
                        self.waiting_cost = ""
                        self.change_conditions = []
                rm_sc_plan = _TempScenPlan(rm_scens_prior, research_target_prior.get("reference_price"))
                rm_sc_rendered = render_scenarios(rm_sc_plan, state.get("benchmark_estimate") or {})
                rm_scenario_data = f"""
### Research Manager's Scenario Table:
{rm_sc_rendered}
"""
                rm_scenario_instruction = """
**Scenario & Alignment Directives**:
- Inherit the Research Manager's scenarios by default.
- If you formulate different scenarios, you MUST justify the deviation in your Investment Thesis.
- If your final action opposes your adopted scenario expected excess return (e.g. excess return > 0 but SELL/SHORT, or excess return < 0 but BUY), you MUST state your explicit rationale in the Investment Thesis.
"""
            except Exception:
                pass

        current_qty_guard = state.get("current_position_quantity")
        allow_short_guard = bool((get_config().get("execution") or {}).get("allow_short"))
        zero_position_rating_guard = ""
        if not allow_short_guard and current_qty_guard is not None and float(current_qty_guard) <= 0:
            zero_position_rating_guard = (
                "\n**Zero position, shorting not allowed**: there is nothing to reduce and no short "
                "can be opened, so a bearish view is expressed as **Hold** (stay in cash). Do not use "
                "Underweight or Sell for a zero-position, long-only account."
            )

        facts = price_facts(state.get("shared_news") or "")
        price_context = ""
        price_guidance = ""
        if facts:
            if str(state.get("output_language", "zh-CN")).lower().startswith("en"):
                price_context = (
                    "\n\n### Price facts (computed by the system from market data and SEC filings, "
                    "taken from the news cache; not media reports)\n"
                    f"{facts}"
                )
                price_guidance = (
                    "\nRule: these are verified market and filing facts. Cite them as evidence; "
                    "do not call them unverified or rumours. They show what the price and filings did, "
                    "not why. State in one sentence in Investment Thesis whether they changed your scenario "
                    "probabilities and why; no adjustment is required."
                )
            else:
                price_context = (
                    "\n\n### 价格事实（系统由行情数据和 SEC 申报计算，取自新闻缓存；不是媒体报道）\n"
                    f"{facts}"
                )
                price_guidance = (
                    "\n"
                    '使用规则：以上是已核实的行情和申报事实，可以直接作为证据引用，不得称为"未核实"或"传闻"。'
                    "它们只说明价格和申报发生了什么，不说明原因。请在 Investment Thesis 中用一句话写明："
                    "这些事实是否改变了你的情景概率，以及理由；不要求必须调整。"
                )

        instructions = f"""As the Portfolio Manager, synthesize the risk analysts' debate and deliver the final trading decision.
{price_guidance}

**Rating Scale** (use exactly one):
- **Buy**: Strong conviction to enter or add to position
- **Overweight**: Favorable outlook, gradually increase exposure
- **Hold**: Maintain current position, no action needed
- **Underweight**: Reduce exposure, take partial profits
- **Sell**: Exit position or avoid entry
{zero_position_rating_guard}

{rm_scenario_instruction}
---

Ground every conclusion in specific evidence from the analysts. The risk debate always contains conflicting stances; deciding which is stronger is the job, so conflict alone is not a reason to Hold. Commit to the stronger case, sized by how decisively it wins. Choose Hold only when the evidence is still balanced after that weighing, or too thin to support a call; do not force a direction to appear decisive. Weigh the analysts on their merits, independent of speaking order.
When the inputs supply official management guidance, same-horizon ETF scenario returns or measured portfolio look-through, state the material figures and how each affects the scenarios, vehicle choice or position size.

## Output

Write these sections, in this order, starting with the rating on its own line:

- **Rating**: exactly one of Buy / Overweight / Hold / Underweight / Sell
- **Executive Summary**: the call and how to act on it
- **Investment Thesis**: the evidence that decided it, and what would change it
- **target_type**, **target_value**: shares, portfolio weight, or decimal change from current holdings
- **horizon_days**, **one_line_reason**: required decision horizon and reason
- **Short Thesis**: true only for an explicit short-position thesis; otherwise false

{NO_EXTERNAL_TOOLS}{get_language_instruction(state) + get_decision_instruction()}"""

        instructions += decision_instructions(state)
        instructions += metric_placeholder_instructions()
        evidence = f"""{portfolio_context}
{execution_context}
Upcoming event calendar:
{event_calendar}{price_context}

{fundamentals_context}

**Context:**
- Research Manager's investment plan: **{research_plan}**
- Trader's transaction proposal: **{trader_plan}**
{lessons_line}
**Risk Analysts Debate History:**
{history}

**Typed risk recommendations:**
{risk_recommendations}
{rm_scenario_data}"""
        prompt = analysis_messages(state, instructions, evidence)
        try:
            decision = parse_required(
                structured_llm,
                prompt,
                "Portfolio Manager",
                PortfolioDecisionContract,
                state,
                base_llm=llm,
                quick_llm=quick_llm,
            )
        except StructuredParseError as exc:
            return failed_final(state, str(exc))
        benchmark = state.get("benchmark_estimate") or {}
        unified_ref = state.get("reference_price")
        if unified_ref:
            decision.reference_price = float(unified_ref)
        try:
            order = order_from_decision(decision, state)
        except ValueError as exc:
            return failed_final(state, f"Target conversion invalid: {exc}")

        # A zero-position, long-only account cannot express Underweight/Sell.
        aligned_rating = align_rating_to_position(
            decision.rating.value,
            order.current_quantity,
            bool((state.get("execution_config") or get_config().get("execution", {})).get("allow_short")),
        )
        rating_alignment_note = ""
        if aligned_rating != decision.rating.value:
            original_rating = decision.rating.value
            decision.rating = type(decision.rating)(aligned_rating)
            rating_alignment_note = (
                f"\n\n> [!NOTE]\n> **Rating aligned to executable action**: current position is "
                f"{order.current_quantity:g} and shorting is not allowed, so the bearish "
                f"{original_rating} view is published as **Hold** (stay in cash); no sell/short is executable."
            )
        # Task 1 & 2: PM whole-share rung discretion step when rounding diverges significantly
        discretion_note = ""
        current_qty = order.current_quantity
        req_target = order.requested_target
        exec_cfg = state.get("execution_config") or get_config().get("execution", {})
        configured_tie_break = exec_cfg.get("tie_break", "toward_hold")

        if (
            order.rounding_affected
            and current_qty is not None
            and req_target is not None
            and current_qty > 0
            and abs(order.order_quantity) < 1e-9
            and abs(req_target - current_qty) >= 0.25
        ):
            from langchain_core.messages import HumanMessage

            from tradingagents.agents.schemas import TargetType

            t_low = float(math.floor(req_target))
            t_high = float(math.ceil(req_target))
            if t_low != t_high:
                prompt_discretion = (
                    f"DISCRETION STEP: Your decision is {decision.rating.value} with intended continuous target {req_target:.2f} shares "
                    f"(delta {req_target - current_qty:+.2f} shares from {current_qty:g} current shares).\n"
                    f"Configured tie_break rule is '{configured_tie_break}'.\n"
                    f"Whole-share execution is required. Rounding to 0 shares traded ({order.action}) diverges significantly from your intended delta.\n"
                    f"Choose between the two adjacent actionable whole-share rungs:\n"
                    f"- Option A (Sell {abs(current_qty - t_low):g} share to hold {t_low:g} shares): prioritize achieving the risk reduction target (toward_trade).\n"
                    f"- Option B (Hold {current_qty:g} shares, 0 shares traded): prioritize avoiding turnover and maintain the position (toward_hold).\n\n"
                    f"Respond with your chosen option ('Option A' or 'Option B') and a concise 1-2 sentence rationale. If your choice diverges from the configured tie_break rule '{configured_tie_break}', explicitly explain why."
                )
                try:
                    disc_resp = (quick_llm or llm).invoke([HumanMessage(content=prompt_discretion)])
                    content = disc_resp.content if hasattr(disc_resp, "content") else str(disc_resp)
                    if isinstance(content, list):
                        content = " ".join(str(x) for x in content)
                    content_lower = str(content).lower()
                    if "option a" in content_lower or "sell" in content_lower:
                        chosen_target = t_low
                        chosen_opt = "Option A"
                        pm_tie_choice = "toward_trade"
                    else:
                        chosen_target = t_high
                        chosen_opt = "Option B"
                        pm_tie_choice = "toward_hold"

                    # DO NOT overwrite original decision.target_value or target_type!
                    chosen_qty = chosen_target - current_qty
                    order.target_quantity = chosen_target
                    order.position_after = chosen_target
                    order.order_quantity = chosen_qty
                    order.action = "SELL" if chosen_qty < -1e-9 else ("BUY" if chosen_qty > 1e-9 else "HOLD")
                    order.rounding_affected = True

                    # Check for violation of configured tie_break rule
                    tie_break_violation = ""
                    normalized_cfg_tie = "toward_hold" if configured_tie_break in ("toward_hold", "down") else "toward_trade"
                    if pm_tie_choice != normalized_cfg_tie:
                        tie_break_violation = f" [违背配置的平局规则: 配置为 {configured_tie_break}]"

                    # Regenerate order.explanation so Execution Detail matches Action and Order Quantity
                    prefix = f"{decision.target_value:g} {decision.target_type.value} → " if decision.target_type is not None else ""
                    order.explanation = (
                        prefix
                        + f"theoretical target {req_target:g} shares → whole-share rung discretion ({chosen_opt}) "
                        f"→ discrete target {chosen_target:g} shares → {order.action} {abs(chosen_qty):g} shares"
                        + tie_break_violation
                    )

                    discretion_note = (
                        f"\n\n**Discrete Rung Discretion**: Between adjacent whole-share rungs ({t_low:g} shares vs {t_high:g} shares), "
                        f"selected {chosen_opt} ({order.action} {abs(order.order_quantity):g} shares, target {order.target_quantity:g} shares)"
                        f"{tie_break_violation}. Rationale: {str(content).strip()}"
                    )
                except Exception:
                    pass

        # Check if PM overrides Trader's action
        trader_order = state.get("trader_order") or {}
        trader_action = trader_order.get("action")
        if trader_action and trader_action != order.action:
            order.pm_override = True

        # Any divergence between continuous intended target and discrete position_after means rounding affected
        if req_target is not None and order.position_after is not None and abs(req_target - order.position_after) > 1e-5:
            order.rounding_affected = True

        from tradingagents.agents.schemas import TargetType
        if decision.target_type == TargetType.DELTA_PCT and decision.target_value is not None:
            val_pct = float(decision.target_value)
            order.intended_delta = f"{val_pct:+.0%}".replace("-", "−")
        elif decision.target_type == TargetType.SHARES and decision.target_value is not None and current_qty is not None:
            delta_val = float(decision.target_value) - float(current_qty)
            order.intended_delta = f"{delta_val:+g} shares".replace("-", "−")
        elif decision.target_type == TargetType.WEIGHT and decision.target_value is not None:
            order.intended_delta = f"{float(decision.target_value):.1%} weight"
        else:
            order.intended_delta = None
        # Requirement 6: PENDING must only be used if order_quantity > 0 and verifiable conditions exist; otherwise HOLD
        if order.action in ("PENDING", "CONDITIONAL"):
            has_verifiable_conditions = bool(
                getattr(order, "trigger_condition", None)
                or getattr(order, "conditions", None)
            )
            if not order.order_quantity or not has_verifiable_conditions:
                order.action = "HOLD"
                order.order_quantity = 0.0
                order.position_after = order.current_quantity

        order.effective_action = f"{order.action} {order.order_quantity:g} shares" if order.action != "HOLD" else "HOLD"

        # Task 3: Scenario Table Mandate & Dual Comparison
        research_target = state.get("research_target") or {}
        rm_scenarios_raw = research_target.get("scenarios") or []
        rm_ref_price = research_target.get("reference_price") or getattr(decision, "reference_price", None)
        is_en = str(state.get("output_language") or "").lower().startswith("en")

        # PM defaults to inheriting Research Manager's scenarios if PM did not specify valid ones
        if not getattr(decision, "scenarios", None) and rm_scenarios_raw:
            decision.scenarios = [Scenario(**s) if isinstance(s, dict) else s for s in rm_scenarios_raw]
            if rm_ref_price and not getattr(decision, "reference_price", None):
                decision.reference_price = rm_ref_price

        from tradingagents.agents.scenario_math import (
            compute_scenario_metrics,
            fill_metric_placeholders,
            format_metric,
        )

        pm_metrics = compute_scenario_metrics(
            getattr(decision, "scenarios", None),
            getattr(decision, "reference_price", None),
            benchmark,
        )
        pm_lang = state.get("output_language")
        pm_aliases = instrument_aliases_from_state(state)
        pm_held_tickers = portfolio_tickers_from_state(state)
        placeholder_notes: dict[str, list[str]] = {}

        def _fill_pm(value, key: str) -> str:
            filled, field_notes = fill_metric_placeholders(value, pm_metrics, state.get("output_language"))
            if field_notes:
                placeholder_notes.setdefault(key, []).extend(field_notes)
            return filled

        for field in ("executive_summary", "investment_thesis", "waiting_cost",
                      "staging_plan", "opposing_action_reason", "one_line_reason"):
            value = getattr(decision, field, None)
            if value:
                setattr(decision, field, _fill_pm(value, field))
        for scenario in getattr(decision, "scenarios", None) or []:
            if getattr(scenario, "assumptions", ""):
                scenario.assumptions = _fill_pm(scenario.assumptions, "other_fields")
        if getattr(decision, "change_conditions", None):
            decision.change_conditions = [
                _fill_pm(condition, "other_fields") for condition in decision.change_conditions
            ]

        # Check if PM adopted custom scenarios different from Research Manager's
        dual_scenarios_block = ""
        if decision.scenarios and rm_scenarios_raw and rm_ref_price:
            rm_scenarios = [Scenario(**s) if isinstance(s, dict) else s for s in rm_scenarios_raw]
            # Compare RM scenarios with PM scenarios
            differ = False
            if len(rm_scenarios) != len(decision.scenarios):
                differ = True
            else:
                for s_rm, s_pm in zip(rm_scenarios, decision.scenarios, strict=False):
                    if (
                        not math.isclose(s_rm.probability, s_pm.probability, abs_tol=1e-3)
                        or not math.isclose(s_rm.price_low, s_pm.price_low, abs_tol=1e-2)
                        or not math.isclose(s_rm.price_high, s_pm.price_high, abs_tol=1e-2)
                    ):
                        differ = True
                        break
            if differ:
                # Compute returns for both
                rm_metrics = compute_scenario_metrics(rm_scenarios, rm_ref_price, benchmark)
                rm_exp = rm_metrics.get("expected_return")
                rm_ex = rm_metrics.get(rm_metrics.get("primary_excess_key"))
                pm_exp = pm_metrics.get("expected_return")
                pm_ex = pm_metrics.get(pm_metrics.get("primary_excess_key"))
                excess_key = pm_metrics.get("primary_excess_key") or "excess_vs_benchmark"
                rm_ex_s = (
                    format_metric(excess_key, rm_ex, pm_lang)
                    if rm_ex is not None else ("N/A" if is_en else "不可用")
                )
                pm_ex_s = (
                    format_metric(excess_key, pm_ex, pm_lang)
                    if pm_ex is not None else ("N/A" if is_en else "不可用")
                )
                rm_exp_s = format_metric("expected_return", rm_exp, pm_lang)
                pm_exp_s = format_metric("expected_return", pm_exp, pm_lang)

                if is_en:
                    dual_scenarios_block = (
                        "\n\n### Scenario Comparison: Research Manager (RM) vs Portfolio Manager (PM)\n"
                        "| Planner | Bull Prob & Range | Base Prob & Range | Bear Prob & Range | Expected Return | Excess Return (vs Benchmark) |\n"
                        "|:---|---:|---:|---:|---:|---:|\n"
                        f"| Research Manager (RM) | {rm_scenarios[0].probability:.0%} (${rm_scenarios[0].price_low:g}-${rm_scenarios[0].price_high:g}) | {rm_scenarios[1].probability:.0%} (${rm_scenarios[1].price_low:g}-${rm_scenarios[1].price_high:g}) | {rm_scenarios[2].probability:.0%} (${rm_scenarios[2].price_low:g}-${rm_scenarios[2].price_high:g}) | {rm_exp_s} | {rm_ex_s} |\n"
                        f"| Portfolio Manager (PM) | {decision.scenarios[0].probability:.0%} (${decision.scenarios[0].price_low:g}-${decision.scenarios[0].price_high:g}) | {decision.scenarios[1].probability:.0%} (${decision.scenarios[1].price_low:g}-${decision.scenarios[1].price_high:g}) | {decision.scenarios[2].probability:.0%} (${decision.scenarios[2].price_low:g}-${decision.scenarios[2].price_high:g}) | {pm_exp_s} | {pm_ex_s} |\n"
                    )
                else:
                    dual_scenarios_block = (
                        "\n\n### 双重情景收益对比 (Scenario Comparison: RM vs PM)\n"
                        "| 方案制定者 | 牛市概率与区间 | 基准概率与区间 | 熊市概率与区间 | 期望收益率 | 超额收益率 (vs Benchmark) |\n"
                        "|:---|---:|---:|---:|---:|---:|\n"
                        f"| 研究经理 (RM) | {rm_scenarios[0].probability:.0%} (${rm_scenarios[0].price_low:g}-${rm_scenarios[0].price_high:g}) | {rm_scenarios[1].probability:.0%} (${rm_scenarios[1].price_low:g}-${rm_scenarios[1].price_high:g}) | {rm_scenarios[2].probability:.0%} (${rm_scenarios[2].price_low:g}-${rm_scenarios[2].price_high:g}) | {rm_exp_s} | {rm_ex_s} |\n"
                        f"| 投资经理 (PM 自定) | {decision.scenarios[0].probability:.0%} (${decision.scenarios[0].price_low:g}-${decision.scenarios[0].price_high:g}) | {decision.scenarios[1].probability:.0%} (${decision.scenarios[1].price_low:g}-${decision.scenarios[1].price_high:g}) | {decision.scenarios[2].probability:.0%} (${decision.scenarios[2].price_low:g}-${decision.scenarios[2].price_high:g}) | {pm_exp_s} | {pm_ex_s} |\n"
                    )

        # Check if PM's action direction opposes PM's adopted scenario excess return against primary benchmark
        opposing_action_note = ""
        ticker = state.get("company_of_interest", "")
        if pm_metrics:
            ref_p = decision.reference_price
            if ref_p > 0:
                exp_ret = pm_metrics["expected_return"]
                ex_ret = pm_metrics.get(pm_metrics.get("primary_excess_key"))

                # Requirement 7: Opposing Action check ONLY applies to active BUY or SELL trades (with abs(order_quantity) > 0).
                # It does NOT apply to maintaining existing holdings (HOLD, NO_TRADE, or quantity == 0).
                is_active_trade = abs(order.order_quantity or 0) > 0 and order.action not in ("HOLD", "NO_TRADE")
                is_sell = order.action in ("SELL", "SHORT") or (
                    order.action in ("PENDING", "CONDITIONAL") and (order.order_quantity or 0) < 0
                )
                is_opposing = (
                    ex_ret is not None and is_active_trade and (
                        (ex_ret > 0.005 and is_sell) or (ex_ret < -0.005 and not is_sell)
                    )
                )
                if is_opposing:
                    pm_reason = getattr(decision, "opposing_action_reason", None) or getattr(decision, "one_line_reason", "")
                    if pm_reason:
                        if is_en:
                            opposing_action_note = f"\n\n**Opposing Action Rationale**: PM action ({order.action}) opposes scenario excess return ({ex_ret:+.2%}) vs primary benchmark ({benchmark.get('ticker', 'Benchmark')}). PM Justification: {pm_reason}"
                        else:
                            opposing_action_note = f"\n\n**收益反向动作说明**: PM 最终动作 ({order.action}) 与自定/沿用情景的预期超额收益 ({ex_ret:+.2%}) 方向相反。说明理由：{pm_reason}"

                # In single-ticker mode, do not reference other ETF estimates
                if state.get("is_compare_mode"):
                    curr_pos = state.get("current_position_quantity")
                    rf = benchmark.get("risk_free_rate") or {}
                    rf_yield = rf.get("horizon_yield")
                    alt_est = benchmark.get("alt_etf_estimate") or {}
                    alt_exp = alt_est.get("expected_return")
                    alt_ticker = benchmark.get("alt_etf_ticker", "SPY")
                    if curr_pos in (0, 0.0, None) and alt_exp is not None and rf_yield is not None:
                        excess_alt = exp_ret - float(alt_exp)
                        excess_cash = exp_ret - float(rf_yield)
                        if (
                            excess_alt < -0.001
                            and excess_cash > 0.001
                            and alt_ticker not in opposing_action_note
                            and alt_ticker not in decision.investment_thesis
                        ):
                            if is_en:
                                opposing_action_note += (
                                    f"\n\n> [!NOTE]\n> **Vehicle Selection Notice**: Expected excess return vs {alt_ticker} is negative ({excess_alt:+.2%}), "
                                    f"while expected excess return vs Cash (DTB3) is positive ({excess_cash:+.2%}). "
                                    f"Given the portfolio's existing sector/industry concentration, {alt_ticker} may be a more suitable vehicle for broad exposure than {ticker}."
                                )
                            else:
                                opposing_action_note += (
                                    f"\n\n> [!NOTE]\n> **标的选择与资产配置提示**: 相对标杆 {alt_ticker} 最新情景估计的预期超额为负 ({excess_alt:+.2%})、"
                                    f"相对现金 (DTB3) 的预期超额为正 ({excess_cash:+.2%})。鉴于当前投资组合已持有较高的行业重叠暴露，{alt_ticker} 可能是比 {ticker} 更合适的配置工具。"
                                )

        # Informational alert: lack of divergence among risk analysts (strictly informational, does not alter PM decision logic)
        lacks_divergence_alert = ""
        if risk_debate_state.get("lacks_divergence"):
            div_note = risk_debate_state.get("lacks_divergence_note", "")
            if is_en:
                lacks_divergence_alert = f"\n\n> [!NOTE]\n> **Notice: Lack of Divergence**: {div_note}"
            else:
                lacks_divergence_alert = f"\n\n> [!NOTE]\n> **提示：缺少分歧**: {div_note}"

        final_rating = decision.rating.value
        final_time_horizon = horizon_label(
            decision.horizon_days, state.get("trade_date"), state.get("output_language")
        )
        extracted_note = "*[由文本抽取]*\n\n" if getattr(decision, "_extracted_from_text", False) else ""
        from tradingagents.agents.decision_contract import calibrate_numerical_consistency
        thesis_extra_notes = list(placeholder_notes.get("investment_thesis", []))
        for field in ("waiting_cost", "staging_plan", "opposing_action_reason", "other_fields"):
            thesis_extra_notes.extend(placeholder_notes.get(field, []))
        thesis_extra_notes = list(dict.fromkeys(thesis_extra_notes))
        calibrated_exec, _ = calibrate_numerical_consistency(
            decision.executive_summary,
            reference_price=getattr(decision, "reference_price", None),
            scenarios=getattr(decision, "scenarios", None),
            benchmark_expected_return=benchmark,
            output_language=state.get("output_language"),
            extra_notes=placeholder_notes.get("executive_summary"),
            instrument_aliases=pm_aliases,
            other_tickers=pm_held_tickers,
        )
        calibrated_thesis, _ = calibrate_numerical_consistency(
            decision.investment_thesis + discretion_note + opposing_action_note,
            reference_price=getattr(decision, "reference_price", None),
            scenarios=getattr(decision, "scenarios", None),
            benchmark_expected_return=benchmark,
            output_language=state.get("output_language"),
            extra_notes=thesis_extra_notes,
            instrument_aliases=pm_aliases,
            other_tickers=pm_held_tickers,
        )
        decision.one_line_reason, _ = calibrate_numerical_consistency(
            decision.one_line_reason,
            reference_price=getattr(decision, "reference_price", None),
            scenarios=getattr(decision, "scenarios", None),
            benchmark_expected_return=benchmark,
            output_language=state.get("output_language"),
            instrument_aliases=pm_aliases,
            other_tickers=pm_held_tickers,
        )
        qty_str = "0" if abs(order.order_quantity) < 1e-7 else f"{order.order_quantity:g}"
        scenarios_render = dual_scenarios_block if dual_scenarios_block else render_scenarios(
            decision, benchmark, state.get("output_language")
        )
        final_trade_decision = extracted_note + "\n\n".join([
            render_target_decision(
                decision,
                as_of_date=state.get("trade_date"),
                output_language=state.get("output_language"),
            ),
            f"**Executive Summary**: {calibrated_exec}",
            f"**Investment Thesis**: {calibrated_thesis}",
            f"**Action**: {order.action}\n**Order Quantity**: {qty_str}",
            f"**Execution Detail**: {order.explanation}",
            scenarios_render,
        ])
        if rating_alignment_note:
            final_trade_decision += rating_alignment_note
        if lacks_divergence_alert:
            final_trade_decision += lacks_divergence_alert

        # Requirement 10: Scoreable earnings forecast preview if company earnings fall within horizon
        try:
            from tradingagents.dataflows.earnings_forecast import (
                generate_scoreable_earnings_forecast,
            )
            trade_d = state.get("trade_date", "")
            h_days = getattr(decision, "horizon_days", None) or state.get("evaluation_horizon_days", 60)
            ef_sec = generate_scoreable_earnings_forecast(
                ticker, trade_d, horizon_days=h_days, output_language=state.get("output_language")
            )
            if ef_sec:
                final_trade_decision += "\n\n" + ef_sec
        except Exception:
            pass

        final_trade_decision = final_trade_decision.replace("\\n", "\n")


        trade_date = state.get("trade_date", "")
        look_through_context = state.get("look_through_context", "")
        is_etf = (state.get("asset_type") == "etf") or is_etf_instrument(
            ticker, config=state.get("config"), identity=state.get("identity")
        )
        if is_etf:
            try:
                from tradingagents.dataflows.portfolio_valuation import (
                    compute_look_through_exposure,
                )
                valuation = state.get("portfolio_valuation") or {}
                candidate_rungs = []
                rm_target = state.get("research_target") or {}
                if rm_target.get("target_type") == "shares" and rm_target.get("target_value") is not None:
                    candidate_rungs.append({"name": "RM Proposed Target" if is_en else "研究经理提议目标", "shares": float(rm_target["target_value"])})
                trader_o = state.get("trader_order") or {}
                if trader_o.get("order_quantity") is not None and float(trader_o.get("order_quantity") or 0) > 0:
                    candidate_rungs.append({"name": "Trader Proposed Order" if is_en else "交易员执行建议", "shares": float(trader_o["order_quantity"])})
                out_lang = state.get("output_language") or "zh-CN"
                look_through_context = compute_look_through_exposure(
                    valuation, ticker, trade_date, order=order, candidate_rungs=candidate_rungs, output_language=out_lang
                )
                if look_through_context:
                    val_ctx = state.get("portfolio_valuation_context", "")
                    if val_ctx:
                        state["portfolio_valuation_context"] = val_ctx + "\n\n" + look_through_context
                    else:
                        state["portfolio_valuation_context"] = look_through_context
            except Exception:
                pass


        new_risk_debate_state = {
            "history": risk_debate_state["history"],
            "aggressive_history": risk_debate_state["aggressive_history"],
            "conservative_history": risk_debate_state["conservative_history"],
            "neutral_history": risk_debate_state["neutral_history"],
            "latest_speaker": "Judge",
            "current_aggressive_response": risk_debate_state["current_aggressive_response"],
            "current_conservative_response": risk_debate_state["current_conservative_response"],
            "current_neutral_response": risk_debate_state["current_neutral_response"],
            "count": risk_debate_state["count"],
        }

        return {
            "risk_debate_state": new_risk_debate_state,
            "final_trade_decision": final_trade_decision,
            "final_rating": final_rating,
            "final_order": order.model_dump(),
            "final_decision": dict(
                decision.model_dump(mode="json"),
                benchmark_expected_return=pm_metrics.get("cash_yield") if pm_metrics.get("primary_is_cash")
                else pm_metrics.get("primary_benchmark_return"),
                benchmark_source=benchmark.get("source", "unavailable"),
            ),
            "final_time_horizon": final_time_horizon,
            "final_parse_error": "",
            "intended_delta": order.intended_delta,
            "effective_action": order.effective_action,
            "look_through_context": look_through_context,
            "portfolio_valuation_context": state.get("portfolio_valuation_context", ""),
        }

    return portfolio_manager_node

