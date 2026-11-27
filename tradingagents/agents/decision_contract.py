"""Shared validation, rendering and fail-closed handling for final decisions."""

from __future__ import annotations

import re

from tradingagents.agents.context import get_language_instruction
from tradingagents.dataflows.config import get_config
from tradingagents.execution import OrderResult, resolve_order


def decision_instructions(state: dict) -> str:
    cfg = get_config()
    horizon = state.get("evaluation_horizon_days", cfg.get("evaluation_horizon_days", 60))
    execution = state.get("execution_config") or cfg.get("execution", {})
    cap = cfg.get("max_position_weight")
    actionable_rungs = state.get("actionable_rungs", "")
    numerical_ref = state.get("numerical_reference", "")
    parts = [
        "\nReturn the bound JSON schema only. Required decision fields: rating (Buy, Overweight, Hold, "
        "Underweight, Sell), target_type (shares, weight, delta_pct), target_value (decimal number), "
        "horizon_days, one_line_reason. Weight is a portfolio fraction (0.1 means 10%); delta_pct is "
        "a signed fractional change from current shares (-0.25 means reduce 25%). "
        f"horizon_days MUST equal {horizon} trading sessions. "
        "Required scenario fields: scenarios (list of bull, base, bear), reference_price, and "
        "change_conditions (list of 3-5 observable conditions that would change this conclusion). "
        f"Execution constraints: {execution}. LLM supplies targets, never rounded orders. ",
    ]
    if cap is None:
        parts.append("No position-weight cap is configured; do not invent one. ")
    else:
        parts.append(f"Configured max_position_weight={cap}. ")
    parts.append("Use sourced historical samples only. Apply the same scenario probabilities to the target and its same-date, same-horizon benchmark samples; never substitute an unconditional historical mean. ")
    if numerical_ref:
        parts.append(f"\n{numerical_ref}\n")
    if actionable_rungs:
        parts.append(f"\n{actionable_rungs}\n")
    curr_pos = state.get("current_position_quantity")
    if curr_pos is None:
        # No portfolio supplied: unknown is not zero, so no zero-position framework.
        parts.append(
            "\n【持仓未提供】：本次运行没有提供账户持仓。不得假设当前持仓为 0，也不得假设已持有。\n"
            "Rating 表达对标的在评估期限内的观点，五档均可使用，包括 Underweight 和 Sell。\n"
            "target 用 weight（建议的目标配置占总资产的比例，不建议持有时为 0）或 delta_pct（相对现有持仓的变动比例）表达，不要输出 shares。\n"
            "系统不会据此生成订单；不要写针对具体账户的买卖股数或清仓指令。\n"
        )
    elif curr_pos in (0, 0.0):
        # Zero weight is a full bet on cash: doubt alone shrinks size, it must not force cash.
        parts.append(
            "\n【当前持仓为 0 规则与决策框架】：当前标的持仓为 0。\n"
            "若 Rating 为 Buy 或 Overweight（建仓）：target_type 必须选择 weight（占总资产百分比，例如 0.05 代表 5%）或 shares，严禁输出 delta_pct（当前持仓为 0 时 delta_pct 无数学意义）。"
            "必须给出分批建仓方案（例如分 2 或 3 批，首批建仓比例，每批间隔天数或逢回调触发条件），"
            "并在 tranches 字段填入批次数（如 2 或 3）。代码层将把首批建仓金额折算为具体股数作为 proposal.shares 执行。\n"
            "【PM 零底仓双重回答框架】：PM 必须在 Executive Summary 与 Investment Thesis 中分别清晰回答以下两个问题：\n"
            "(a) 投入股票还是保留现金 (Equities vs Cash)：对比标的情景加权预期收益率与 DTB3 现金收益率。若相对现金超额收益为正，默认给出较小的分批建仓目标（非零 weight），仓位大小按把握程度缩放；"
            "只有超额收益 ≤ 0，或能指出具体、可检验的下行信号时，才维持现金。"
            "对情景概率可信度的怀疑只用于缩小仓位，不能单独作为零仓位的理由（零仓位本身就是全仓押注现金）；\n"
            "(b) 如果投入股票，用这只 ETF 还是 SPY (Target ETF vs SPY)：对比标的 ETF 与大盘基准 SPY 的预期超额收益，并结合现有组合在科技/半导体等核心行业的重叠度论证。\n"
            "【强制提示规则】：如果相对 SPY 的预期超额为负、相对现金的预期超额为正，必须在结论中明确给出提示：'SPY 可能是更合适的工具 (SPY may be a more suitable vehicle)'。\n"
        )

    parts.append(
        "【数字一致性规则】：各情景采用该组历史样本实际平均收益，保留展示区间外的尾部样本，再按情景概率加权；"
        "基准使用同一批起止日期、同一期限、同一分组及概率权重。缺样本时不可计算，不得用区间中点替代。"
        "情景加权价格、期望收益率均由系统代码计算，禁止 LLM 自行心算或编造数字；"
        "如在分析文字中提及预期收益率或目标价，必须严格与情景测算一致。若输出文字与代码计算产生任何偏差，一律以代码计算为准。\n"
    )
    parts.append(get_language_instruction(state))
    return "".join(parts)


def metric_placeholder_instructions() -> str:
    """Tell the decision agents to reference code values by placeholder only.

    Shared by the Research Manager, Trader and Portfolio Manager prompts; the
    numbers themselves are filled by :func:`scenario_math.fill_metric_placeholders`.
    """
    return (
        "【情景衍生数字占位符规则 (Code-owned scenario numbers)】："
        "系统按各情景历史实际平均收益加权，基准沿用相同样本起止日期和概率权重，禁止使用价格区间中点。"
        "情景加权价、预期收益、以及各基准下的超额收益全部由系统代码计算并格式化，"
        "禁止你自行计算、心算或改写这些数字。需要引用时，直接写出下列占位符，系统会填入代码计算值；"
        "缺少基准数据时显示 n/a。"
        "可用占位符：{{WEIGHTED_PRICE}}（情景加权价）、{{EXPECTED_RETURN}}（预期收益）、"
        "{{EXCESS_VS_CASH}}（相对现金基准的超额收益）、{{EXCESS_VS_BENCHMARK}}（相对主基准的超额收益）。"
        "引用主基准本身的收益时使用 {{BENCHMARK_RETURN}}（按相同情景权重计算的配对收益，现金主基准则为现金收益）。"
        "不要在正文中直接写出这些指标的数值。"
        "The scenario-weighted price, expected return and benchmark excess returns are computed and "
        "formatted by code only; never calculate or restate them yourself. Reference them with those "
        "placeholders and the system fills in the code values (n/a when a benchmark is unavailable).\n"
    )


# A clause ends at a sentence/line break or a comma. A period counts only when it
# is not the decimal point of a price (219.80) or a percentage (1.75%).
_CLAUSE_BREAK = re.compile(r"[。；;，,\n]|(?<!\d)\.|\.(?!\d)")
_SENTENCE_BREAK = re.compile(r"[。；;\n]|(?<!\d)\.|\.(?!\d)")
_CODE_WORD = re.compile(r"\b[A-Z]{1,5}(?:\.[A-Z])?\b")
_POSSESSIVE = re.compile(r"\b([A-Z][a-zA-Z]+)'s\b")
_CORP_SUFFIX = re.compile(
    r"[,\s]+(?:incorporated|inc|corp|corporation|co|company|ltd|limited|plc|llc|holdings|group)\.?$",
    re.I,
)
# Uppercase words that are never another instrument: metrics, agencies, units,
# article-like single letters. A false positive here only skips a calibration.
_CODE_ABBREVIATIONS = frozenset({
    "A", "I", "P", "E", "M", "Y",
    "AI", "ATR", "AUM", "BIS", "BUY", "CAGR", "CEO", "CFO", "COO", "CPI", "CTO",
    "DCF", "DOJ", "DSO", "DTB3", "EMA", "EPS", "ETF", "EU", "EV", "FCF", "FOMC",
    "FTC", "FY", "GAAP", "GDP", "HOLD", "IMF", "IPO", "LTM", "MACD", "MTD", "NTM",
    "PCE", "PE", "PMI", "QOQ", "QTD", "ROE", "ROI", "RSI", "SEC", "SELL", "SMA",
    "TTM", "UK", "UN", "US", "USD", "VWMA", "WACC", "YOY", "YTD",
})


def _clause_before(text: str, index: int, boundary_pattern=_CLAUSE_BREAK) -> str:
    """Text from the previous clause boundary up to ``index`` (the number)."""
    start = 0
    for boundary in boundary_pattern.finditer(text, 0, index):
        start = boundary.end()
    return text[start:index]


def _mentions(clause: str, subject: str) -> bool:
    if not subject:
        return False
    pattern = r"(?<![A-Za-z0-9])" + re.escape(subject) + r"(?![A-Za-z0-9])"
    return re.search(pattern, clause, re.I) is not None


def instrument_aliases_from_state(state: dict) -> list[str]:
    """The analyzed ticker plus its resolved company name (and a short form)."""
    aliases: list[str] = []
    ticker = str(state.get("company_of_interest") or "").strip()
    if ticker:
        aliases.append(ticker)
    identity = state.get("identity") or {}
    name = identity.get("company_name") or identity.get("name")
    if not name:
        match = re.search(r"(?:Company|Name):\s*([^;\n]+)", state.get("instrument_context") or "")
        name = match.group(1).strip() if match else None
    if name:
        name = " ".join(str(name).split())
        if name and name not in aliases:
            aliases.append(name)
        short = _CORP_SUFFIX.sub("", name).strip()
        if short and short not in aliases:
            aliases.append(short)
    return aliases


def portfolio_tickers_from_state(state: dict) -> list[str]:
    positions = (state.get("portfolio_valuation") or {}).get("positions") or []
    return [
        str(row.get("ticker")).strip()
        for row in positions
        if isinstance(row, dict) and row.get("ticker")
    ]


def _calibration_subjects(benchmark, aliases, other_tickers) -> tuple[set[str], list[str]]:
    aliases = [str(a).strip() for a in (aliases or []) if str(a).strip()]
    subjects = {str(t).strip() for t in (other_tickers or []) if str(t).strip()}
    if isinstance(benchmark, dict):
        for key in ("ticker", "alt_etf_ticker"):
            if benchmark.get(key):
                subjects.add(str(benchmark[key]))
        alt = benchmark.get("alt_etf_estimate") or {}
        if alt.get("ticker"):
            subjects.add(str(alt["ticker"]))
    if aliases:
        try:
            from tradingagents.dataflows.peer_entities import PEER_TICKERS, peers_for

            for name in peers_for(str(aliases[0]), get_config() or {}):
                subjects.add(name)
                mapped = PEER_TICKERS.get(name)
                if mapped:
                    subjects.add(mapped)
        except Exception:
            pass
    alias_upper = {a.upper() for a in aliases}
    subjects = {s for s in subjects if s.upper() not in alias_upper}
    return subjects, aliases


def _has_other_subject(
    clause: str, subjects: set[str], aliases: list[str], exempt: str | None = None
) -> bool:
    """True when the clause names another instrument, so the number is not ours."""
    exempt_upper = exempt.upper() if exempt else None
    for subject in subjects:
        if exempt_upper and subject.upper() == exempt_upper:
            continue
        if _mentions(clause, subject):
            return True
    alias_upper = {a.upper() for a in aliases}
    for word in _CODE_WORD.findall(clause):
        upper = word.upper()
        if upper == exempt_upper or upper in alias_upper or upper in _CODE_ABBREVIATIONS:
            continue
        return True
    for match in _POSSESSIVE.finditer(clause):
        word = match.group(1)
        if word.upper() == exempt_upper or word.upper() in alias_upper:
            continue
        prefix = clause[: match.end() - 2]
        if any(prefix.lower().endswith(alias.lower()) for alias in aliases):
            continue
        return True
    return False


def calibrate_numerical_consistency(
    text: str,
    *,
    reference_price: float | None = None,
    scenarios: list | None = None,
    benchmark_expected_return: float | dict | None = None,
    output_language: str | None = None,
    extra_notes: list[str] | None = None,
    instrument_aliases: list[str] | None = None,
    other_tickers: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Scan prose for divergent numeric claims and rewrite them with code values.

    Values are compared at the same display precision as the scenario table, so
    any claim that differs from the code value at the shown precision is
    replaced in place, and the calibration note quotes the original snippet and
    the replacement.  ``extra_notes`` carries placeholder-fill reasons.

    A claim is only calibrated when its clause is about the analyzed instrument:
    a clause naming a benchmark, a holding, a peer or another code-shaped word
    is left untouched.  Excess returns use the benchmark named in the clause
    (``excess_vs_<TICKER>`` / ``excess_vs_cash``) and fall back to the primary.
    """
    if not text:
        return text, list(extra_notes or [])

    from tradingagents.agents.scenario_math import compute_scenario_metrics, format_metric

    if output_language is None:
        try:
            from tradingagents.dataflows.config import get_config
            output_language = get_config().get("output_language")
        except Exception:
            output_language = "zh"
    is_en = str(output_language or "").lower().startswith("en")
    lang = output_language

    class _CalibrationNotes(list):
        """Notes that quote the matched source text, so a claim can be checked."""

        current_match = None

        def append(self, message):
            match = self.current_match
            if match is not None:
                start = max(0, match.start() - 25)
                end = min(len(match.string), match.end() + 25)
                snippet = re.sub(r"\s+", " ", match.string[start:end]).strip()
                label = "Source text" if is_en else "原文片段"
                message = f'{message} {label}: "{snippet}"'
            super().append(message)

    calibrations: list[str] = _CalibrationNotes()
    for note in extra_notes or []:
        calibrations.append(note)

    def _get_val(x, attr):
        return getattr(x, attr) if hasattr(x, attr) else x.get(attr)

    text = text.replace("\\n", "\n")
    metrics = compute_scenario_metrics(scenarios, reference_price, benchmark_expected_return)

    alt_name = None
    if isinstance(benchmark_expected_return, dict):
        alt_obj = benchmark_expected_return.get("alt_etf_estimate") or {}
        alt_name = alt_obj.get("ticker") or benchmark_expected_return.get("alt_etf_ticker")
        primary_name = benchmark_expected_return.get("ticker") or "Benchmark"
    else:
        primary_name = "Benchmark"
    alt_key = f"excess_vs_{alt_name}" if alt_name else None

    if metrics:
        weighted_price = metrics["weighted_price"]
        expected_ret = metrics["expected_return"]
        ref_price = metrics["reference_price"]
        primary_key = metrics.get("primary_excess_key")
        cash_yield = metrics.get("cash_yield")
        cash_excess = metrics.get("excess_vs_cash")
        weighted_display = format_metric("weighted_price", weighted_price, lang)
        weighted_number = weighted_display.lstrip("$")
        subjects, aliases = _calibration_subjects(
            benchmark_expected_return, instrument_aliases, other_tickers
        )

        def same_display(key, stated, code):
            return format_metric(key, stated, lang) == format_metric(key, code, lang)

        def named_excess_target(clause):
            """(key, value, label, exempt) for the benchmark the clause names."""
            alt_label = None
            primary_label = None
            if isinstance(benchmark_expected_return, dict):
                alt_obj = benchmark_expected_return.get("alt_etf_estimate") or {}
                alt_label = alt_obj.get("ticker") or benchmark_expected_return.get("alt_etf_ticker")
                primary_label = benchmark_expected_return.get("ticker")
            if alt_label and _mentions(clause, str(alt_label)):
                key = f"excess_vs_{alt_label}"
                return key, metrics.get(key), str(alt_label), str(alt_label)
            if primary_label and _mentions(clause, str(primary_label)):
                key = "excess_vs_cash" if metrics.get("primary_is_cash") else f"excess_vs_{primary_label}"
                return key, metrics.get(key), str(primary_label), str(primary_label)
            if re.search(r"\bcash\b|dtb3|现金", clause, re.I):
                return "excess_vs_cash", metrics.get("excess_vs_cash"), "Cash (DTB3)", None
            return None, None, None, None

        def excess_target_for(clause):
            """(key, value, label, other_subject) for the clause's benchmark."""
            key, value, label, exempt = named_excess_target(clause)
            if _has_other_subject(clause, subjects, aliases, exempt=exempt):
                return None, None, None, True
            if key is not None:
                return key, value, label, False
            primary = metrics.get("primary_excess_key")
            if primary:
                return primary, metrics.get(primary), primary_name, False
            return None, None, None, False

        def excess_context(text, number_start):
            clause = _clause_before(text, number_start)
            sentence = _clause_before(text, number_start, _SENTENCE_BREAK)
            if (
                re.search(r"历史|回测|配对样本|historical|backtest|matched (?:returns|signals|episodes)", sentence, re.I)
                and not re.search(r"预期|期望|情景|expected|projected|scenario", clause, re.I)
            ):
                return None
            if (named_excess_target(clause)[0] is None
                    and re.search(r"(?:相对|较|相比|与|比|vs\.?|versus|relative\s+to|compared\s+(?:to|with))\s*(?:the\s+)?(?:DTB3\b|(?:同期)?现金|cash\b)", sentence, re.I)):
                return "DTB3"
            return clause

        def excess_display_name(key):
            if key == "excess_vs_cash":
                return "Cash (DTB3)" if is_en else "现金基准 (DTB3)"
            if key == "excess_vs_benchmark":
                return "Benchmark"
            return key[len("excess_vs_"):]

        # Check Base scenario interval contains reference_price
        base_scen = next((s for s in scenarios if "base" in str(_get_val(s, "name") or "").lower() or "基准" in str(_get_val(s, "name") or "")), None)
        if base_scen:
            b_low = float(_get_val(base_scen, "price_low"))
            b_high = float(_get_val(base_scen, "price_high"))
            if not (b_low <= ref_price <= b_high) and not any(
                phrase in text.lower()
                for phrase in ("偏离当前价格", "超出基准区间", "outside base", "gap", "jump", "diverge")
            ):
                calibrations.append(
                    f"基准情景区间 [${b_low:.2f}, ${b_high:.2f}] 未包含当前价格 ${ref_price:.2f} (建议说明偏离理由)。"
                    if not is_en else
                    f"Base scenario interval [${b_low:.2f}, ${b_high:.2f}] does not contain reference price ${ref_price:.2f} (divergence rationale required)."
                )

        expected_pattern = re.compile(
            r"(?P<label>期望收益|预期收益|预期回报|预计收益|隐含收益|"
            r"expected\s+(?:price\s+)?return|estimated\s+(?:price\s+)?return|"
            r"implied\s+(?:price\s+)?return|projected\s+(?:price\s+)?return)"
            r"(?P<middle>[^;；。，,\n)\d%]{0,35}?)"
            r"(?<![A-Za-z0-9.])(?P<number>[+-]?\d+(?:\.\d+)?)\s*%",
            re.I,
        )

        def _replace_expected(m):
            calibrations.current_match = m
            try:
                stated = float(m.group("number")) / 100.0
            except ValueError:
                return m.group(0)
            ctx_before = m.string[max(0, m.start() - 60):m.start()].lower()
            # If the context is referring to benchmark / QQQ / SPY / DTB3 / Cash / hurdle, skip!
            if any(term in ctx_before for term in ("qqq", "spy", "dtb3", "benchmark", "基准", "标杆", "fixed", "固定", "hurdle", "门槛", "cash", "现金")):
                return m.group(0)
            if _has_other_subject(_clause_before(m.string, m.start("number")), subjects, aliases):
                return m.group(0)
            if same_display("expected_return", stated, expected_ret):
                return m.group(0)
            code_text = format_metric("expected_return", expected_ret, lang)
            sign_conflict = (stated > 0 and expected_ret < 0) or (stated < 0 and expected_ret > 0)
            if is_en:
                if sign_conflict:
                    calibrations.append(
                        f"【Sign Inconsistency / 正负号矛盾】 Stated expected return in text ({stated:+.2%}) has opposite sign from code calculation ({expected_ret:+.2%}); replaced with {code_text}."
                    )
                else:
                    calibrations.append(
                        f"Stated expected return in text ({stated:.2%}) diverges from code scenario-weighted calculation ({expected_ret:.2%}); replaced with {code_text}."
                    )
            else:
                if sign_conflict:
                    calibrations.append(
                        f"【正负号矛盾 / Sign Inconsistency】 文字中陈述的期望收益 ({stated:+.2%}) 与代码情景加权计算值 ({expected_ret:+.2%}) 正负号相反，属于逻辑矛盾，已替换为 {code_text}。"
                    )
                else:
                    calibrations.append(
                        f"文字中陈述的期望收益 {stated:.2%} 与代码情景加权计算值 {expected_ret:.2%} 不一致，已替换为 {code_text}。"
                    )
            return m.group("label") + m.group("middle") + code_text

        text = expected_pattern.sub(_replace_expected, text)

    if metrics and metrics["excess_order"]:
        excess_pattern = re.compile(
            r"(?P<label>超额收益|超额预期收益|预期超额收益|预计超额收益|隐含超额收益|"
            r"expected\s+excess\s+return|expected\s+excess|estimated\s+excess\s+return|"
            r"implied\s+excess\s+return|projected\s+excess\s+return|excess\s+return)"
            r"(?P<middle>[^;；。，,\n)\d%]{0,35}?)"
            r"(?<![\w.])(?P<number>[+-]?\d+(?:\.\d+)?)"
            r"(?P<unit>\s*(?:%|percentage\s*points?|个百分点|pp))",
            re.I,
        )

        def _replace_excess(m):
            calibrations.current_match = m
            try:
                stated = float(m.group("number")) / 100.0
            except ValueError:
                return m.group(0)
            # "…and the sourced 0.97% cash hurdle" states the hurdle itself.
            if re.match(r"\s*(?:cash|dtb3|benchmark|hurdle|treasury)", m.string[m.end():m.end() + 18], re.I):
                return m.group(0)
            clause = excess_context(m.string, m.start("number"))
            if clause is None:
                return m.group(0)
            key, code_value, target_label, other_subject = excess_target_for(clause)
            if other_subject or key is None:
                return m.group(0)
            if code_value is None:
                calibrations.append(
                    f"无法校准：缺少相对 {target_label} 的计算值。"
                    if not is_en else
                    f"Cannot calibrate: no computed excess value versus {target_label} is available."
                )
                return m.group(0)
            if same_display(key, stated, code_value):
                return m.group(0)
            code_text = format_metric(key, code_value, lang)
            label = excess_display_name(key)
            sign_conflict = (stated > 0 and code_value < 0) or (stated < 0 and code_value > 0)
            if is_en:
                if sign_conflict:
                    calibrations.append(
                        f"【Sign Inconsistency / 正负号矛盾】 Stated excess return vs {label} ({stated:+.2%}) has opposite sign from code calculation ({code_value:+.2%}); replaced with {code_text}."
                    )
                else:
                    calibrations.append(
                        f"Stated excess return vs {label} ({stated:.2%}) diverges from code calculation ({code_value:.2%}); replaced with {code_text}."
                    )
            else:
                if sign_conflict:
                    calibrations.append(
                        f"【正负号矛盾 / Sign Inconsistency】 文字中相对{label}的超额收益 ({stated:+.2%}) 与代码计算值 ({code_value:+.2%}) 正负号相反，属于逻辑矛盾，已替换为 {code_text}。"
                    )
                else:
                    calibrations.append(
                        f"文字中相对{label}的超额收益 {stated:.2%} 与代码计算值 {code_value:.2%} 不一致，已替换为 {code_text}。"
                    )
            return m.group("label") + m.group("middle") + code_text

        text = excess_pattern.sub(_replace_excess, text)

    if metrics:
        # Chinese expected return written as "即相对725.20美元约-0.21%" (no label word).
        cn_return = re.compile(
            r"(?P<prefix>(?:即\s*)?相对[^\d]{0,4}\d+(?:\.\d+)?\s*美元\s*(?:约|大约)?\s*)"
            r"(?P<number>[+-]?\d+(?:\.\d+)?)\s*%"
        )

        def _replace_cn_return(m):
            calibrations.current_match = m
            stated = float(m.group("number")) / 100.0
            if _has_other_subject(_clause_before(m.string, m.start("number")), subjects, aliases):
                return m.group(0)
            if same_display("expected_return", stated, expected_ret):
                return m.group(0)
            code_text = format_metric("expected_return", expected_ret, lang)
            sign_conflict = (stated > 0 and expected_ret < 0) or (stated < 0 and expected_ret > 0)
            prefix = "【正负号矛盾 / Sign Inconsistency】" if not is_en else "【Sign Inconsistency / 正负号矛盾】"
            if sign_conflict:
                calibrations.append(
                    f"{prefix} 文字中陈述的期望收益 ({stated:+.2%}) 与代码情景加权计算值 ({expected_ret:+.2%}) 正负号相反，"
                    f"属于逻辑矛盾，已替换为 {code_text}。"
                    if not is_en else
                    f"{prefix} Stated expected return ({stated:+.2%}) has opposite sign from code calculation "
                    f"({expected_ret:+.2%}); replaced with {code_text}."
                )
            else:
                calibrations.append(
                    f"文字中陈述的期望收益 {stated:.2%} 与代码情景加权计算值 {expected_ret:.2%} 不一致，"
                    f"已替换为 {code_text}。"
                    if not is_en else
                    f"Stated expected return ({stated:.2%}) diverges from code calculation ({expected_ret:.2%}); "
                    f"replaced with {code_text}."
                )
            return m.group("prefix") + code_text

        text = cn_return.sub(_replace_cn_return, text)

        # Chinese excess: "较现金基准低约1.18个百分点" / "超额收益约-0.75个百分点".
        cn_excess = re.compile(
            r"(?P<prefix1>(?:较|相对|比)\s*现金(?:基准)?[^\d。；;，,\n]{0,8}?(?:低|高)?\s*(?:约|大约)?\s*)"
            r"(?P<number1>[+-]?\d+(?:\.\d+)?)\s*(?P<unit1>个百分点|%)"
            r"|(?P<prefix2>(?:超额(?:收益|回报)?)[^\d。；;，,\n]{0,10}?(?:约|大约|为|是)?\s*)"
            r"(?P<number2>[+-]?\d+(?:\.\d+)?)\s*(?P<unit2>个百分点|%)"
        )

        def _replace_cn_excess(m):
            calibrations.current_match = m
            if m.group("number1") is not None:
                prefix_text, raw = m.group("prefix1"), m.group("number1")
                number_start = m.start("number1")
            else:
                prefix_text, raw = m.group("prefix2"), m.group("number2")
                number_start = m.start("number2")
            clause = excess_context(m.string, number_start)
            if clause is None:
                return m.group(0)
            key, code_value, target_label, other_subject = excess_target_for(clause)
            if other_subject or key is None:
                return m.group(0)
            if code_value is None:
                calibrations.append(
                    f"无法校准：缺少相对 {target_label} 的计算值。"
                    if not is_en else
                    f"Cannot calibrate: no computed excess value versus {target_label} is available."
                )
                return m.group(0)
            stated = float(raw) / 100.0
            if ("低" in prefix_text) and stated > 0:
                stated = -stated
            if same_display(key, stated, code_value):
                return m.group(0)
            code_text = format_metric(key, code_value, lang)
            label = excess_display_name(key)
            sign_conflict = (stated > 0 and code_value < 0) or (stated < 0 and code_value > 0)
            if sign_conflict:
                calibrations.append(
                    f"【正负号矛盾 / Sign Inconsistency】 文字中相对{label}的超额收益 ({stated:+.2%}) 与代码计算值 "
                    f"({code_value:+.2%}) 正负号相反，属于逻辑矛盾，已替换为 {code_text}。"
                    if not is_en else
                    f"【Sign Inconsistency / 正负号矛盾】 Stated excess vs {label} ({stated:+.2%}) has opposite "
                    f"sign from code calculation ({code_value:+.2%}); replaced with {code_text}."
                )
            else:
                calibrations.append(
                    f"文字中相对{label}的超额收益 ({stated:+.2%}) 与代码计算值 ({code_value:+.2%}) 不一致，"
                    f"已替换为 {code_text}。"
                    if not is_en else
                    f"Stated excess vs {label} ({stated:+.2%}) diverges from code calculation ({code_value:+.2%}); "
                    f"replaced with {code_text}."
                )
            if ("低" in prefix_text) or ("高" in prefix_text):
                direction = "低" if code_value < 0 else "高"
                prefix_text = re.sub(r"[低高]", direction, prefix_text, count=1)
                return prefix_text + format_metric(key, abs(code_value), lang)
            return prefix_text + code_text

        text = cn_excess.sub(_replace_cn_excess, text)

        # Chinese weighted price: "情景加权中值为约723.7美元" (number before 美元).
        cn_price_pattern = re.compile(
            r"(?P<prefix>(?:情景加权中值|情景加权价|加权中值|加权价格|加权目标价|加权价)[^\d$]{0,12}?"
            r"(?:约|大约)?\s*\$?)(?P<number>\d+(?:\.\d+)?)(?P<suffix>\s*美元)?",
            re.I,
        )

        def _replace_cn_price(m):
            calibrations.current_match = m
            stated = float(m.group("number"))
            if _has_other_subject(_clause_before(m.string, m.start("number")), subjects, aliases):
                return m.group(0)
            if stated >= 0.2 * ref_price and not same_display("weighted_price", stated, weighted_price):
                calibrations.append(
                    f"文字中陈述的加权价格 {stated:.2f} 与代码情景加权计算值 {weighted_number} 不一致，"
                    f"已替换为 {weighted_number}。"
                    if not is_en else
                    f"Stated weighted price (${stated:.2f}) diverges from code calculation ({weighted_display}); "
                    f"replaced with {weighted_display}."
                )
                return m.group("prefix") + weighted_number + (m.group("suffix") or "")
            return m.group(0)

        text = cn_price_pattern.sub(_replace_cn_price, text)

        price_pattern = re.compile(
            r"(?P<prefix>(?:加权(?:中值|目标)?价格|加权目标价|情景加权价|"
            r"weighted\s+(?:price|value|midpoint)|probability-weighted\s+(?:value|price|midpoint))"
            r"[^\d$]{0,25}\$?)(?P<number>\d+(?:\.\d+)?)",
            re.I,
        )

        def _replace_price(m):
            calibrations.current_match = m
            val_p = float(m.group("number"))
            if _has_other_subject(_clause_before(m.string, m.start("number")), subjects, aliases):
                return m.group(0)
            # Price must be plausible relative to reference price
            if val_p >= 0.2 * ref_price and not same_display("weighted_price", val_p, weighted_price):
                if is_en:
                    calibrations.append(
                        f"Stated weighted price in text (${val_p:.2f}) diverges from code calculation ({weighted_display}); replaced with {weighted_display}."
                    )
                else:
                    calibrations.append(
                        f"文字中陈述的加权价格 ${val_p:.2f} 与代码情景加权计算值 {weighted_display} 不一致，已替换为 {weighted_display}。"
                    )
                return m.group("prefix") + weighted_number
            return m.group(0)

        text = price_pattern.sub(_replace_price, text)

    if calibrations:
        note_lines = [
            "\n\n> [!NOTE]",
            "> **Numerical Consistency Calibration**:" if is_en else "> **数值一致性校准 (Code Numerical Calibration)**:",
            *[f"> - {c}" for c in calibrations],
        ]
        if metrics:
            if is_en:
                note_lines.append(
                    f"> - Reference price: {format_metric('reference_price', ref_price, lang)}; "
                    f"Weighted target price: {weighted_display}; "
                    f"Expected return: {format_metric('expected_return', expected_ret, lang)}"
                )
                if primary_key:
                    note_lines.append(
                        f"> - Excess return vs primary benchmark ({primary_name}): {format_metric(primary_key, metrics[primary_key], lang)}"
                    )
                if cash_excess is not None and primary_key != "excess_vs_cash":
                    note_lines.append(
                        f"> - Excess return vs Cash ({format_metric('expected_return', cash_yield, lang)}): {format_metric('excess_vs_cash', cash_excess, lang)}"
                    )
                if alt_key and alt_key in metrics:
                    alt_return = expected_ret - metrics[alt_key]
                    note_lines.append(
                        f"> - Excess return vs {alt_name} latest scenario ({format_metric('expected_return', alt_return, lang)}): {format_metric(alt_key, metrics[alt_key], lang)}"
                    )
            else:
                note_lines.append(
                    f"> - 基准价格: {format_metric('reference_price', ref_price, lang)}；"
                    f"加权目标价: {weighted_display}；"
                    f"期望收益: {format_metric('expected_return', expected_ret, lang)}"
                )
                if primary_key:
                    note_lines.append(
                        f"> - 相对主基准 ({primary_name}) 超额收益: {format_metric(primary_key, metrics[primary_key], lang)}"
                    )
                if cash_excess is not None and primary_key != "excess_vs_cash":
                    note_lines.append(
                        f"> - 相对现金基准 ({format_metric('expected_return', cash_yield, lang)}) 超额收益: {format_metric('excess_vs_cash', cash_excess, lang)}"
                    )
                if alt_key and alt_key in metrics:
                    alt_return = expected_ret - metrics[alt_key]
                    note_lines.append(
                        f"> - 相对标杆 {alt_name} 最新情景估计 ({format_metric('expected_return', alt_return, lang)}) 超额收益: {format_metric(alt_key, metrics[alt_key], lang)}"
                    )
        return text + "\n".join(note_lines), calibrations

    return text, []


def calibrate_research_debate_text(
    text: str,
    *,
    reference_price: float | None = None,
    benchmark_expected_return: dict | None = None,
) -> str:
    """Preserve the argument and append the shared historical-sample calculation."""
    if not text:
        return text
    text = text.replace("\\n", "\n")
    metrics = risk_scenario_expectation(
        text, reference_price=reference_price, benchmark_expected_return=benchmark_expected_return
    )
    if not metrics:
        return text
    from tradingagents.agents.scenario_math import format_metric

    values = [f"加权价 ${metrics['weighted_price']:.2f}", f"期望收益 {metrics['expected_return']:+.2%}"]
    for key in metrics["excess_order"]:
        name = "现金 DTB3" if key == "excess_vs_cash" else key.removeprefix("excess_vs_")
        values.append(f"相对{name}超额 {format_metric(key, metrics[key], 'zh')}")
    return text + "\n\n> [!NOTE]\n> **代码计算值 (Historical scenario means)**: " + "；".join(values) + "。原文保留未改写。"


_RISK_SCENARIO_RE = (
    r"{name}\s*[,:：]?\s*(\d+(?:\.\d+)?)\s*%\s*(?:probability)?\s*(?:,|at|:)?\s*"
    r"(?:terminal\s+)?(?:range\s*)?(?:QQQ\s+)?\$?([0-9,]+(?:\.\d+)?)\s*[-–至~]\s*\$?([0-9,]+(?:\.\d+)?)"
)


def _risk_scenarios(text: str) -> dict[str, tuple[float, float, float]]:
    """name -> (probability, low, high) from inline or table scenario statements."""
    import re

    found: dict[str, tuple[float, float, float]] = {}
    for name in ("bull", "base", "bear"):
        match = re.search(_RISK_SCENARIO_RE.format(name=name), text, re.I)
        if match:
            found[name] = (
                float(match.group(1)) / 100.0,
                float(match.group(2).replace(",", "")),
                float(match.group(3).replace(",", "")),
            )
            continue
        for line in text.splitlines():
            if not line.lstrip().startswith("|"):
                continue
            cells = [cell.strip().strip("*").strip() for cell in line.strip().strip("|").split("|")]
            if not cells or cells[0].lower() != name:
                continue
            prob = low = high = None
            for cell in cells[1:]:
                if prob is None and re.fullmatch(r"\d+(?:\.\d+)?\s*%", cell):
                    prob = float(cell.rstrip("%")) / 100.0
                elif low is None:
                    rng = re.fullmatch(r"\$?([0-9,]+(?:\.\d+)?)\s*[-–]\s*\$?([0-9,]+(?:\.\d+)?)", cell)
                    if rng:
                        low, high = float(rng.group(1).replace(",", "")), float(rng.group(2).replace(",", ""))
            if prob is not None and low is not None:
                found[name] = (prob, low, high)
    return found


def risk_scenario_expectation(
    text: str,
    *,
    reference_price: float | None,
    benchmark_expected_return: dict | None = None,
) -> dict | None:
    """Code-computed expectation from the debater's own bull/base/bear ranges.

    Returns ``None`` when a complete set of three ranges is not present; callers then
    say so instead of letting a model-supplied point estimate stand in.
    """
    if not text or not reference_price or reference_price <= 0:
        return None
    scenarios = _risk_scenarios(text)
    if len(scenarios) != 3:
        return None
    from tradingagents.agents.scenario_math import compute_scenario_metrics

    metrics = compute_scenario_metrics(
        [{"name": name, "probability": p, "price_low": low, "price_high": high}
         for name, (p, low, high) in scenarios.items()], reference_price, benchmark_expected_return
    )
    if not metrics:
        return None
    return dict(metrics, scenarios=scenarios, excess_return=metrics.get(metrics.get("primary_excess_key")))



def calibrate_risk_debate_text(
    text: str,
    *,
    reference_price: float | None = None,
    benchmark_expected_return: float | None = None,
) -> str:
    """Keep a risk debater's wording; code-computed values are appended separately.

    Earlier revisions rewrote the debater's numbers in place. The report must preserve
    the analyst's original text, so this function only normalizes escapes and returns
    it; ``risk_response`` appends the code-computed expectation from the same ranges.
    """
    if not text:
        return text
    text = text.replace("\\n", "\n")
    if not reference_price or reference_price <= 0:
        return text

    # Wording is preserved; the authoritative numbers are injected by risk_response.
    return text


def validate_decision(schema, state: dict):
    def validate(result):
        # Validate even a provider returning a dict/unvalidated Pydantic object.
        parsed = schema.model_validate(
            result.model_dump() if hasattr(result, "model_dump") else result
        )
        horizon = state.get(
            "evaluation_horizon_days", get_config().get("evaluation_horizon_days", 60)
        )
        if parsed.horizon_days != horizon:
            raise ValueError(f"horizon_days must equal {horizon}")
        current_qty = state.get("current_position_quantity")
        # Only a known flat position; without a portfolio the target is never converted to an order.
        if current_qty == 0 and parsed.target_type.value == "delta_pct":
            from tradingagents.agents.schemas import TargetType
            if 0 < parsed.target_value <= 1.0:
                parsed.target_type = TargetType.WEIGHT
            else:
                raise ValueError("When current position is 0, target_type must be weight or shares, not delta_pct.")

        if parsed.target_type.value == "weight" and not 0 <= parsed.target_value <= 1:
            raise ValueError("weight target_value must be between 0 and 1")
        cap = get_config().get("max_position_weight")
        if cap is not None and parsed.target_type.value == "weight" and parsed.target_value > cap:
            raise ValueError("weight target exceeds configured max_position_weight")

    return validate


def parse_required(bound, prompt, role: str, schema, state: dict, base_llm=None, quick_llm=None):
    from tradingagents.agents.structured import invoke_required_structured

    result = invoke_required_structured(
        bound,
        prompt,
        role,
        validate_decision(schema, state),
        schema=schema,
        base_llm=base_llm,
        quick_llm=quick_llm,
    )
    validated = schema.model_validate(result.model_dump() if hasattr(result, "model_dump") else result)
    if state.get("current_position_quantity") == 0 and validated.target_type.value == "delta_pct":
        # The validator accepted this only as a weight (0 < value <= 1); its conversion was on a copy.
        from tradingagents.agents.schemas import TargetType
        validated.target_type = TargetType.WEIGHT
    validated._extracted_from_text = getattr(result, "_extracted_from_text", False)
    return validated


def order_from_decision(decision, state: dict):
    if not get_config().get("execution_enabled", True):
        current = state.get("current_position_quantity")
        return OrderResult(
            rating=decision.rating.value,
            current_quantity=current,
            requested_target=None,
            target_quantity=None,
            order_quantity=0,
            position_after=current,
            action="NO_TRADE",
            rounding_affected=False,
            explanation="Execution disabled by configuration; no order calculated.",
        )
    valuation = state.get("portfolio_valuation") or {}
    current_qty = state.get("current_position_quantity")
    if current_qty is None:
        # No portfolio: publish the rating with no order rather than convert a target nothing can price.
        return resolve_order(decision.rating.value, None)

    # Handle staging plan when current position is 0 and entering a new position
    tranches = getattr(decision, "tranches", 1) or 1
    staging_plan = getattr(decision, "staging_plan", "") or ""
    import re
    text_to_search = f"{getattr(decision, 'executive_summary', '')} {getattr(decision, 'investment_thesis', '')} {staging_plan}"

    # 1. Check if execution is conditional / pending
    exec_type = str(getattr(decision, "execution_type", "IMMEDIATE")).upper()
    is_conditional = (
        exec_type in ("PENDING", "CONDITIONAL")
        or bool(getattr(decision, "conditional_order", False))
        or bool(re.search(r"(?:unfilled before|do not (?:place|add|execute) before|等待.+?(?:后再|方可)|wait (?:until|for)|prior to \d{4}-\d{2}-\d{2})", text_to_search, re.I))
    )
    earliest_date = getattr(decision, "earliest_execution_date", None)
    if not earliest_date:
        # Only a labelled date counts: the first bare date is often the horizon end (QQQ 2026-10-06 trim parked to 12-30).
        d_match = re.search(r"(?:最早执行日期?|earliest (?:execution )?date)\D{0,6}(\d{4}-\d{2}-\d{2})", text_to_search, re.I)
        earliest_date = d_match.group(1) if d_match else state.get("trade_date")

    trigger_cond = getattr(decision, "trigger_condition", None)
    if not trigger_cond:
        cond_match = re.search(r"((?:Keep|Do not|等待|wait)[^.;\n]+(?:\d{4}-\d{2}-\d{2}|earnings|FOMC|PCE|财报)[^.;\n]*)", text_to_search, re.I)
        if cond_match:
            trigger_cond = cond_match.group(1).strip()

    # 2. Extract tranches
    if tranches == 1:
        m = re.search(r"分\s*([2345两三四五])\s*批|(\d+)\s*tranches?", text_to_search, re.IGNORECASE)
        if m:
            num_str = m.group(1) or m.group(2)
            word_map = {"两": 2, "2": 2, "三": 3, "3": 3, "四": 4, "4": 4, "五": 5, "5": 5}
            tranches = word_map.get(num_str, 1)

    t_type = decision.target_type.value
    t_val = decision.target_value
    cur_p = valuation.get("instrument_price")
    tot_a = valuation.get("total_assets")
    is_initial_entry = (current_qty in (0, 0.0, None) and decision.rating.value in ("Buy", "Overweight"))

    # 3. Integer shares replanning
    if t_type == "weight" and cur_p and tot_a and cur_p > 0 and tot_a > 0:
        target_total_shares = (t_val * tot_a) / cur_p
        int_target_shares = round(target_total_shares)
        if int_target_shares > 0 and tranches > int_target_shares:
            # e.g. 2 shares cannot be divided into 3 positive integer tranches; replan to 2
            tranches = int_target_shares

    is_en = str(state.get("output_language") or "").lower().startswith("en")
    t_disp = f"{t_val:.1%}" if t_type == "weight" else f"{t_val:g} 股"

    if is_initial_entry and tranches > 1:
        first_tranche_val = t_val / tranches
        order = resolve_order(
            decision.rating.value,
            current_qty,
            target_type=t_type,
            target_value=first_tranche_val,
            current_price=cur_p,
            total_assets=tot_a,
            short_thesis=getattr(decision, "short_thesis", False),
            max_position_weight=get_config().get("max_position_weight"),
            config=state.get("execution_config") or get_config().get("execution", {}),
        )
        # Check if first tranche integer execution exceeds 1.25x of planned first tranche weight
        if cur_p and tot_a and first_tranche_val > 0:
            actual_w = (order.order_quantity * cur_p) / tot_a
            if actual_w > 1.25 * first_tranche_val:
                order.rounding_affected = True
                ratio = actual_w / first_tranche_val
                if is_en:
                    order.explanation += f" [Rounding affected: 1st tranche rounded to {order.order_quantity:g} shares ({actual_w:.1%}, {ratio:.2f}x of planned {first_tranche_val:.1%}); tranches replanned to {tranches} integer batches]"
                else:
                    order.explanation += f" [整数股取整影响: 首批取整为 {order.order_quantity:g} 股 ({actual_w:.1%}，为原计划首批权重 {first_tranche_val:.1%} 的 {ratio:.2f} 倍)；已按整数股重新规划为 {tranches} 批]"

        if is_conditional:
            if order.order_quantity > 0 and trigger_cond:
                order.action = "PENDING"
                order.planned_quantity = order.order_quantity
                order.earliest_execution_date = earliest_date
                order.trigger_condition = trigger_cond
                if is_en:
                    order.explanation = f"Conditional order (PENDING): Execution scheduled for {order.order_quantity:g} shares pending event confirmation. Earliest execution date: {earliest_date or 'TBD'}; Trigger: {trigger_cond}. Planned total target: {t_disp} in {tranches} tranches."
                else:
                    order.explanation = f"条件单 (PENDING): 挂单待执行首批 {order.order_quantity:g} 股（目标总配置 {t_disp}，分 {tranches} 批）。最早执行日期: {earliest_date or '待定'}；触发条件: {trigger_cond}。"
            else:
                order.action = "HOLD"
                order.order_quantity = 0.0
                order.position_after = current_qty
                if is_en:
                    order.explanation = "Action classified as HOLD: Conditional orders require an executable quantity (>0) and verifiable trigger conditions."
                else:
                    order.explanation = "动作标为 HOLD: 条件单必须具有确定下单数量 (>0) 且条件可用数据检验，当前不满足故维持现有持仓。"
        else:
            if is_en:
                order.explanation += f" [Staged entry: target total {t_disp}, divided into {tranches} tranches, 1st tranche executes {order.order_quantity:g} shares]"
            else:
                order.explanation += f" [分批建仓: 目标总配置 {t_disp}, 分{tranches}批建仓, 首批折算执行 {order.order_quantity:g} 股]"
        return order

    order = resolve_order(
        decision.rating.value,
        current_qty,
        target_type=t_type,
        target_value=t_val,
        current_price=cur_p,
        total_assets=tot_a,
        short_thesis=getattr(decision, "short_thesis", False),
        max_position_weight=get_config().get("max_position_weight"),
        config=state.get("execution_config") or get_config().get("execution", {}),
    )
    if is_conditional:
        if order.order_quantity != 0 and trigger_cond:  # a negative quantity is a pending sell
            order.action = "PENDING"
            order.planned_quantity = order.order_quantity
            order.earliest_execution_date = earliest_date
            order.trigger_condition = trigger_cond
            if is_en:
                order.explanation = f"Conditional order (PENDING): Execution scheduled for {order.order_quantity:g} shares pending event confirmation. Earliest execution date: {earliest_date or 'TBD'}; Trigger: {trigger_cond}."
            else:
                order.explanation = f"条件单 (PENDING): 挂单待执行 {order.order_quantity:g} 股。最早执行日期: {earliest_date or '待定'}；触发条件: {trigger_cond}。"
        else:
            order.action = "HOLD"
            order.order_quantity = 0.0
            order.position_after = current_qty
            if is_en:
                order.explanation = "Action classified as HOLD: Conditional orders require an executable quantity (>0) and verifiable trigger conditions."
            else:
                order.explanation = "动作标为 HOLD: 条件单必须具有确定下单数量 (>0) 且条件可用数据检验，当前不满足故维持现有持仓。"
    return order



def failed_final(state: dict, error: str) -> dict:
    # No action is inferred from missing/invalid target data.
    from tradingagents.agents.schemas import horizon_label

    order = {
        "rating": "PARSE_ERROR",
        "action": "PARSE_ERROR",
        "order_quantity": 0,
        "rounding_affected": False,
        "position_after": state.get("current_position_quantity"),
        "executable": False,
        "explanation": f"PARSE_ERROR: {error}",
    }

    return {
        "final_decision": {},
        "final_rating": "PARSE_ERROR",
        "final_order": order,
        "final_parse_error": error,
        "decision_error": error,
        "final_trade_decision": f"**Rating**: PARSE_ERROR\n\n**Parse Error**: {error}",
        "final_time_horizon": horizon_label(
            state.get("evaluation_horizon_days", get_config().get("evaluation_horizon_days", 60)),
            state.get("trade_date"),
            state.get("output_language"),
        ),
    }
