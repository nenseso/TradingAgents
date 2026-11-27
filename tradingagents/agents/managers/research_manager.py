"""Research Manager: turns the bull/bear debate into a structured investment plan for the trader."""

from __future__ import annotations

from tradingagents.agents.context import (
    analysis_messages,
    get_decision_instruction,
    get_language_instruction,
)
from tradingagents.agents.cross_check import cross_check_reports, render_cross_check
from tradingagents.agents.decision_contract import (
    decision_instructions,
    metric_placeholder_instructions,
    parse_required,
)
from tradingagents.agents.schemas import ResearchDecisionContract, render_research_decision
from tradingagents.agents.structured import (
    NO_EXTERNAL_TOOLS,
    StructuredParseError,
    bind_structured,
)
from tradingagents.dataflows.news_cache import price_facts


def _mask_debater_sizing(text: str) -> str:
    """Mask specific debater position sizing proposals so RM is unanchored in initial evaluation."""
    import re
    patterns = [
        r"(?i)\b(?:target|position|sizing|allocation)\s*(?:of|is|:)?\s*[-+]?\d+(?:\.\d+)?\s*(?:shares?|%|weight)?\b",
        r"(?:建议|目标)?(?:仓位|持仓|目标价位|配置比例)\s*[:：]?\s*[-+]?\d+(?:\.\d+)?\s*(?:股|%|成)?",
    ]
    res = text
    for pat in patterns:
        res = re.sub(pat, "[debater sizing withheld for independent prior evaluation]", res)
    return res


def cross_check_news_and_fundamentals(
    news_report: str, fundamentals_report: str, output_language: str | None = None
) -> str:
    """Cross-check figures that share a metric, basis, period and currency."""
    if output_language is None:
        from tradingagents.dataflows.config import get_config

        output_language = get_config().get("output_language") or "zh-CN"
    return render_cross_check(
        cross_check_reports(news_report, fundamentals_report), output_language
    )


def etf_holdings_cross_check(ticker: str, trade_date: str, fundamentals_report: str) -> str:
    """Report the ETF holdings source, its file date, and any validation warnings.

    A report may only say "verified" when the dataflow's validation layer raised no
    warnings; otherwise it must show the warnings and mark the weights as provisional.
    """
    import re

    ds_match = re.search(r"(?:数据采集模式|Data Source Mode)[：:\s]*(.+)", fundamentals_report)
    ds_info = ds_match.group(1).strip() if ds_match else "未标注持仓来源"

    # Prefer the dataflow's own provenance record. LLM prose can paraphrase or drop
    # the warning line, so a regex on the report is only the fallback.
    provenance = None
    try:
        from tradingagents.dataflows.vendors.etf import get_etf_holdings_provenance
        provenance = get_etf_holdings_provenance(ticker, trade_date)
    except Exception:
        provenance = None

    if provenance:
        ds_info = provenance["source"]
        warnings = list(provenance["warnings"])
        source_line = f"- 持仓数据来源与日期: {ds_info} [持仓文件日期: {provenance['holdings_file_date']}]"
        if warnings:
            shown = "; ".join(warnings[:5])
            more = f"; 另有 {len(warnings) - 5} 项" if len(warnings) > 5 else ""
            return (
                f"{source_line} [存在校验警告 ({len(warnings)} 项): {shown}{more}] "
                f"(未核验 / 存在校验警告，持仓权重为暂定值)"
            )
        return f"{source_line} (已核验：数据层未报告校验警告)"

    warn_match = re.search(
        r"(?:持仓数据校验警示|Holdings Data Validation|Validation Warnings?)[：:\s]*(.+)",
        fundamentals_report,
    )
    has_warnings = bool(warn_match) or bool(re.search(
        r"[\[【](?:持仓排序校验异常|跨 ETF 数据污染校验异常|持仓校验异常|"
        r"异常标记: 持仓权重与市值比例偏离度超 50%|Cross-ETF Data Contamination|"
        r"Internal Ranking Anomaly|Holdings Check Warning|Holdings Discrepancy)",
        fundamentals_report,
    ))
    if has_warnings:
        warn_text = warn_match.group(1).strip() if warn_match else "检测到持仓排序、权重偏离或跨 ETF 污染校验异常"
        return (
            f"- 持仓数据来源与日期: {ds_info} [存在校验警告: {warn_text}] "
            f"(未核验 / 存在校验警告，持仓权重为暂定值)"
        )
    return f"- 持仓数据来源与日期: {ds_info} (数据层未报告校验警告)"


def create_research_manager(llm, quick_llm=None):
    structured_llm = bind_structured(llm, ResearchDecisionContract, "Research Manager")

    def research_manager_node(state) -> dict:
        history = state["investment_debate_state"].get("history", "")
        news_report = state.get("news_report", "")
        fundamentals_report = state.get("fundamentals_report", "")

        investment_debate_state = state["investment_debate_state"]

        ticker = state.get("company_of_interest", "")
        from tradingagents.agents.context import is_etf_instrument
        is_etf = is_etf_instrument(ticker, state.get("config"))

        cross_check_guidance = ""
        if is_etf:
            cross_check_summary = etf_holdings_cross_check(
                ticker, state.get("trade_date", ""), fundamentals_report
            )

            cross_check_header = f"### Holdings Data Source & Date (持仓数据来源与日期):\n{cross_check_summary}"
            cross_check_label = "**持仓数据来源与日期 (Holdings Data Source & Date)**"
        else:
            cross_check_summary = cross_check_news_and_fundamentals(
                news_report, fundamentals_report, state.get("output_language")
            )
            cross_check_header = (
                "### News vs Fundamentals Report Cross-Check (新闻 vs 基本面报告交叉核验):\n"
                f"{cross_check_summary}"
            )
            cross_check_guidance = """
交叉核验只比较同一指标、同一口径、同一期间、同一币种的数字。基本面报告基于 SEC 披露，但它仍是分析师的报告文字，不是 SEC 原始报表。
在给出投资论点和规划时，只有交叉核验结果列出的条目可以使用其中展示的三种标签（中文输出为 [与基本面报告一致]、[与基本面报告矛盾]、[无可比数据]）；其他数字不得标注为已核验。列出的矛盾条目必须在论证中提及，并说明采用哪一个数字及理由。"""
            cross_check_label = "**新闻 vs 基本面报告交叉核验 (News vs Fundamentals Report Cross-Check)**"

        # Stage 1: Formulate independent prior target before reviewing debaters' specific sizing
        masked_history = _mask_debater_sizing(history)
        prior_instructions = f"""You are the Research Manager. Before reviewing the debaters' specific position sizing advice, evaluate the facts and qualitative arguments.
Provide your initial INDEPENDENT prior target allocation (rating, target_type, target_value) and reason using the bound schema.
{NO_EXTERNAL_TOOLS}""" + get_language_instruction(state) + get_decision_instruction() + decision_instructions(state)
        prior_prompt = analysis_messages(
            state, prior_instructions,
            "Qualitative Debate (Debaters' specific position sizing withheld to avoid anchoring):\n"
            + masked_history,
        )

        prior_rating = "Hold"
        prior_target = "0 delta_pct"
        prior_reason = "Unanchored prior baseline before debater sizing"
        try:
            from tradingagents.agents.schemas import StructuredDecision
            prior_dec = parse_required(
                structured_llm,
                prior_prompt,
                "Research Manager Prior",
                StructuredDecision,
                state,
                base_llm=llm,
                quick_llm=quick_llm,
            )
            prior_rating = prior_dec.rating.value
            prior_target = f"{prior_dec.target_value:g} {prior_dec.target_type.value}"
            prior_reason = prior_dec.one_line_reason
        except Exception:
            pass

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
                    "not why. State in one sentence in Rationale whether they changed your scenario "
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
                    "它们只说明价格和申报发生了什么，不说明原因。请在 Rationale 中用一句话写明："
                    "这些事实是否改变了你的情景概率，以及理由；不要求必须调整。"
                )

        instructions = f"""As the Research Manager and debate facilitator, your role is to critically evaluate this round of debate and deliver a clear, actionable investment plan for the trader.
{cross_check_guidance}{price_guidance}

**Rating Scale** (use exactly one):
- **Buy**: Strong conviction in the bull thesis; recommend taking or growing the position
- **Overweight**: Constructive view; recommend gradually increasing exposure
- **Hold**: Balanced view; recommend maintaining the current position
- **Underweight**: Cautious view; recommend trimming exposure
- **Sell**: Strong conviction in the bear thesis; recommend exiting or avoiding the position

The debate always contains conflicting arguments; deciding which side is stronger is the job, so conflict alone is not a reason to Hold. Commit to the side with the stronger case, sized by how decisively it wins. Choose Hold only when the evidence is still balanced after that weighing, or too thin to support a call; do not manufacture a direction to appear decisive. Weigh the bull and bear cases on their merits, independent of which side spoke first or last.

【情景概率与先验目标权衡要求 (De-anchoring & Scenario Synthesis)】:
- 必须基于辩论双方的论据深度，独立评估并给出你权衡后的 bull / base / bear 情景概率（三者之和严格为 100%）。
- 绝对禁止直接照搬多头研究员或空头研究员的概率（例如多头的 65%/25%/10% 或空头的 15%/35%/50%）。
- 必须在 Rationale 中明确写出：
  1. 数据区给出的独立先验目标与辩论双方具体仓位建议的比较，说明是否因对方建议调整或坚持先验；
  2. 你权衡的情景概率分布；
  3. 相比多头研究员概率，你在哪些情景上做了修正及核心逻辑；
  4. 相比空头研究员概率，你在哪些情景上做了修正及核心逻辑。

---

## Output

Write these sections, in this order, starting with the recommendation on its own line:

- **rating**: exactly one of Buy / Overweight / Hold / Underweight / Sell
- **Rationale**: which arguments decided it, including de-anchoring comparison with your independent prior and explicit scenario probability synthesis
- **Strategic Actions**: concrete steps for the trader, sized against a standard allocation
- **target_type**, **target_value**: shares, portfolio weight, or decimal change from current holdings
- **horizon_days**, **one_line_reason**: required decision horizon and reason

{NO_EXTERNAL_TOOLS}""" + get_language_instruction(state) + get_decision_instruction()

        instructions += decision_instructions(state)
        instructions += metric_placeholder_instructions()
        evidence = f"""### Your Independent Prior (Formulated BEFORE reading debaters' specific sizing advice):
- **Prior Rating**: {prior_rating}
- **Prior Target**: {prior_target}
- **Prior Rationale**: {prior_reason}

{cross_check_header}{price_context}

**Full Debate History (including debaters' specific sizing recommendations):**
{history}"""
        prompt = analysis_messages(state, instructions, evidence)
        try:
            decision = parse_required(
                structured_llm,
                prompt,
                "Research Manager",
                ResearchDecisionContract,
                state,
                base_llm=llm,
                quick_llm=quick_llm,
            )
            benchmark = state.get("benchmark_estimate") or {}
            unified_ref = state.get("reference_price")
            ref_p = unified_ref or getattr(decision, "reference_price", None) or (state.get("portfolio_valuation") or {}).get("instrument_price")
            if unified_ref:
                decision.reference_price = float(unified_ref)
            scens = getattr(decision, "scenarios", None)
            if not scens and ref_p:
                import re

                from tradingagents.agents.schemas import Scenario
                num_re = r"([0-9,]+(?:\.[0-9]+)?)"
                bull_m = re.search(r"bull\s*[:\s]?\s*(\d+(?:\.\d+)?)\s*%\s*,\s*\$?" + num_re + r"[–-]\$?" + num_re, decision.rationale, re.I)
                base_m = re.search(r"base\s*[:\s]?\s*(\d+(?:\.\d+)?)\s*%\s*,\s*\$?" + num_re + r"[–-]\$?" + num_re, decision.rationale, re.I)
                bear_m = re.search(r"bear\s*[:\s]?\s*(\d+(?:\.\d+)?)\s*%\s*,\s*\$?" + num_re + r"[–-]\$?" + num_re, decision.rationale, re.I)
                if bull_m and base_m and bear_m:
                    scens = [
                        Scenario(name="bull", probability=float(bull_m.group(1))/100.0, price_low=float(bull_m.group(2).replace(",", "")), price_high=float(bull_m.group(3).replace(",", ""))),
                        Scenario(name="base", probability=float(base_m.group(1))/100.0, price_low=float(base_m.group(2).replace(",", "")), price_high=float(base_m.group(3).replace(",", ""))),
                        Scenario(name="bear", probability=float(bear_m.group(1))/100.0, price_low=float(bear_m.group(2).replace(",", "")), price_high=float(bear_m.group(3).replace(",", ""))),
                    ]
            from tradingagents.agents.decision_contract import (
                calibrate_numerical_consistency,
                instrument_aliases_from_state,
                portfolio_tickers_from_state,
            )
            from tradingagents.agents.scenario_math import (
                compute_scenario_metrics,
                fill_metric_placeholders,
            )

            metrics = compute_scenario_metrics(scens, ref_p, benchmark) if (ref_p and scens) else {}
            lang = state.get("output_language")
            aliases = instrument_aliases_from_state(state)
            held_tickers = portfolio_tickers_from_state(state)
            fill_notes: list[str] = []

            def _fill(value):
                filled, notes = fill_metric_placeholders(value, metrics, lang)
                fill_notes.extend(notes)
                return filled

            for field in ("rationale", "strategic_actions", "waiting_cost", "one_line_reason"):
                value = getattr(decision, field, "") or ""
                if value:
                    setattr(decision, field, _fill(value))
            for scenario in getattr(decision, "scenarios", None) or []:
                if getattr(scenario, "assumptions", ""):
                    scenario.assumptions = _fill(scenario.assumptions)
            if getattr(decision, "change_conditions", None):
                decision.change_conditions = [_fill(c) for c in decision.change_conditions]

            for field in ("rationale", "strategic_actions", "waiting_cost", "one_line_reason"):
                value = getattr(decision, field, "") or ""
                if not value:
                    continue
                calibrated, _ = calibrate_numerical_consistency(
                    value,
                    reference_price=ref_p,
                    scenarios=scens,
                    benchmark_expected_return=benchmark,
                    output_language=lang,
                    extra_notes=list(dict.fromkeys(fill_notes)) if field == "rationale" else None,
                    instrument_aliases=aliases,
                    other_tickers=held_tickers,
                )
                setattr(decision, field, calibrated)

            investment_plan = render_research_decision(
                decision,
                benchmark,
                as_of_date=state.get("trade_date"),
                output_language=state.get("output_language"),
            )
            if getattr(decision, "_extracted_from_text", False):
                investment_plan = "*[由文本抽取]*\n\n" + investment_plan
            investment_plan = (
                f"**Independent Prior**: {prior_rating} ({prior_target})\n\n"
                + investment_plan
                + f"\n\n{cross_check_label}:\n{cross_check_summary}"
            )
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
                    investment_plan += "\n\n" + ef_sec
            except Exception:
                pass
            research_target = decision.model_dump(mode="json")
            decision_error = ""
        except StructuredParseError as exc:
            decision = None
            decision_error = str(exc)
            investment_plan = f"PARSE_ERROR\n\n**Parse Error**: {decision_error}"
            research_target = {}

        new_investment_debate_state = {
            "history": investment_debate_state.get("history", ""),
            "bear_history": investment_debate_state.get("bear_history", ""),
            "bull_history": investment_debate_state.get("bull_history", ""),
            "current_response": investment_plan,
            "count": investment_debate_state.get("count", 0),
        }

        return {
            "investment_debate_state": new_investment_debate_state,
            "investment_plan": investment_plan,
            "research_target": research_target,
            "research_independent_prior": {
                "rating": prior_rating,
                "target": prior_target,
                "reason": prior_reason,
            },
            "decision_error": decision_error,
        }

    return research_manager_node
