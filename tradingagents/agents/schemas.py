"""Pydantic schemas used by agents that produce structured output.

The framework's primary artifact is still prose: each agent's natural-language
reasoning is what users read in the saved markdown reports and what the
downstream agents read as context.  Structured output is layered onto the
three decision-making agents (Research Manager, Trader, Portfolio Manager)
so that:

- Their outputs follow consistent section headers across runs and providers
- Each provider's native structured-output mode is used (json_schema for
  OpenAI/xAI, response_schema for Gemini, tool-use for Anthropic)
- Schema field descriptions become the model's output instructions, freeing
  the prompt body to focus on context and the rating-scale guidance
- A render helper turns the parsed Pydantic instance back into the same
  markdown shape the rest of the system already consumes, so display,
  memory log, and saved reports keep working unchanged
"""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from tradingagents.agents.scenario_math import compute_scenario_metrics, format_metric

# LLMs sometimes write a placeholder string ("None", "N/A", ...) into an optional
# numeric field instead of omitting it. Coerce those to None so the structured
# call validates instead of erroring (#1058). Pydantic still parses real numeric
# strings ("189.5") to float.
_NULLISH_FLOAT = {"", "none", "n/a", "na", "null", "nil", "-", "tbd", "unknown"}


def _coerce_optional_float(value):
    """Normalise an LLM-written optional numeric field before validation.

    Three shapes show up in practice: a placeholder string ("None", "N/A") in
    place of an omitted value (#1058); a percentage where a price was asked for
    ("15%", #1288); and a human-formatted price ("$1,234.50"). A percentage
    cannot be salvaged into an absolute level -- reading "15%" as 15 would put a
    stop at $15 on a $600 stock -- so it is dropped like a placeholder, leaving
    one bad field to null out instead of failing the whole proposal. A formatted
    price is reduced to its number.

    Anything that is not a single number is dropped the same way. A range
    ("150-160") or a hedge ("around 150") would otherwise reach pydantic, fail
    validation, and discard the whole decision, losing every field the model got
    right along with the price.
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    if text.lower() in _NULLISH_FLOAT or text.endswith("%"):
        return None
    cleaned = text.replace(",", "").lstrip("$€£¥").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Shared rating types
# ---------------------------------------------------------------------------


class PortfolioRating(StrEnum):
    """5-tier rating used by the Research Manager and Portfolio Manager."""

    BUY = "Buy"
    OVERWEIGHT = "Overweight"
    HOLD = "Hold"
    UNDERWEIGHT = "Underweight"
    SELL = "Sell"


class TargetType(StrEnum):
    SHARES = "shares"
    WEIGHT = "weight"
    DELTA_PCT = "delta_pct"


class StructuredDecision(BaseModel):
    """The only executable decision contract emitted by final decision agents."""

    model_config = ConfigDict(extra="ignore")

    rating: PortfolioRating
    target_type: TargetType
    target_value: float = Field(allow_inf_nan=False)
    horizon_days: int = Field(gt=0)
    one_line_reason: str = Field(min_length=1)

    @field_validator("rating", mode="before")
    @classmethod
    def _coerce_rating(cls, v):
        if isinstance(v, PortfolioRating):
            return v
        if isinstance(v, str):
            clean = v.strip().lower()
            for r in PortfolioRating:
                if r.value.lower() == clean:
                    return r
        return v

    @field_validator("target_type", mode="before")
    @classmethod
    def _coerce_target_type(cls, v):
        if isinstance(v, TargetType):
            return v
        if isinstance(v, str):
            clean = v.strip().lower()
            if clean in ("percentage", "pct", "delta"):
                return TargetType.DELTA_PCT
            for t in TargetType:
                if t.value.lower() == clean:
                    return t
        return v

    @field_validator("target_value", mode="before")
    @classmethod
    def _coerce_target_value(cls, v):
        if isinstance(v, (int, float)):
            return float(v)
        if isinstance(v, str):
            clean = v.strip().replace(",", "").lstrip("$€£¥")
            if clean.endswith("%"):
                try:
                    return float(clean[:-1]) / 100.0
                except ValueError:
                    pass
            try:
                return float(clean)
            except ValueError:
                pass
        return v

    @field_validator("horizon_days", mode="before")
    @classmethod
    def _coerce_horizon(cls, v):
        if isinstance(v, int):
            return v
        if isinstance(v, str):
            import re
            digits = re.findall(r"\d+", v)
            if digits:
                return int(digits[0])
        return v


class TraderAction(StrEnum):
    """3-tier transaction direction used by the Trader.

    The Trader's job is to translate the Research Manager's investment plan
    into a concrete transaction proposal: should the desk execute a Buy, a
    Sell, or sit on Hold this round.  Position sizing and the nuanced
    Overweight / Underweight calls happen later at the Portfolio Manager.
    """

    BUY = "Buy"
    HOLD = "Hold"
    SELL = "Sell"


# ---------------------------------------------------------------------------
# Research Manager
# ---------------------------------------------------------------------------


class Scenario(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: Literal["bull", "base", "bear"]
    probability: float = Field(ge=0, le=1, allow_inf_nan=False)
    price_low: float = Field(gt=0, allow_inf_nan=False)
    price_high: float = Field(gt=0, allow_inf_nan=False)
    assumptions: str = ""

    @model_validator(mode="after")
    def valid_range(self):
        if self.price_high < self.price_low:
            self.price_high, self.price_low = self.price_low, self.price_high
        return self


class ScenarioAnalysis(BaseModel):
    model_config = ConfigDict(extra="ignore")

    scenarios: list[Scenario] = Field(default_factory=list, description="Exactly bull/base/bear with probabilities summing to one; omit only if no grounded price exists.")
    reference_price: float = Field(default=0.0, allow_inf_nan=False, description="Current price quoted from supplied dated evidence; 0.0 if not provided.")
    benchmark_expected_return: float = Field(default=0.0, allow_inf_nan=False, description="Expected benchmark return, decimal, over the SAME horizon as the three scenarios; 0.0 if not provided.")
    change_conditions: list[str] = Field(default_factory=list, description="At least three observable, verifiable conditions that would change the conclusion.")
    waiting_cost: str = Field(default="", description="If waiting, estimate confirmation-price distance/opportunity cost; state assumptions.")

    @model_validator(mode="after")
    def valid_scenarios(self):
        if self.scenarios and (len(self.scenarios) != 3 or
                {x.name for x in self.scenarios} != {"bull", "base", "bear"} or
                not math.isclose(sum(x.probability for x in self.scenarios), 1, abs_tol=0.01)):
            raise ValueError("need bull/base/bear scenarios whose probabilities sum to one")
        if self.scenarios and len(self.change_conditions) < 3:
            raise ValueError("scenarios require three observable change conditions")
        return self


class DecisionScenarios(BaseModel):
    """Scenario estimates exclude the benchmark, which is supplied by code."""
    model_config = ConfigDict(extra="ignore")

    scenarios: list[Scenario] = Field(default_factory=list)
    reference_price: float = Field(default=0.0, allow_inf_nan=False)
    change_conditions: list[str] = Field(default_factory=list)
    waiting_cost: str = ""

    @model_validator(mode="before")
    @classmethod
    def _check_no_benchmark(cls, data):
        if isinstance(data, dict) and "benchmark_expected_return" in data:
            raise ValueError("decision scenarios cannot set benchmark_expected_return; it is supplied by code")
        return data


    @field_validator("reference_price", mode="before")
    @classmethod
    def _coerce_ref_price(cls, v):
        if v is None:
            return 0.0
        val = _coerce_optional_float(v)
        return float(val) if val is not None else 0.0

    @field_validator("waiting_cost", mode="before")
    @classmethod
    def _coerce_waiting(cls, v):
        return str(v) if v is not None else ""

    @model_validator(mode="after")
    def valid_scenarios(self):
        if self.scenarios:
            total_prob = sum(x.probability for x in self.scenarios)
            if not math.isclose(total_prob, 1, abs_tol=0.05) and 0.5 <= total_prob <= 1.5:
                for x in self.scenarios:
                    x.probability = round(x.probability / total_prob, 4)
        return self


class ResearchDecisionContract(StructuredDecision, DecisionScenarios):
    rationale: str = Field(default="Clear rationale provided in debate.", min_length=1)
    strategic_actions: str = Field(default="Execute target allocation as stated.", min_length=1)


class TraderDecisionContract(StructuredDecision):
    reasoning: str = Field(default="Order sized against research target.", min_length=1)
    entry_price: float = Field(default=0.0, allow_inf_nan=False)
    stop_loss: float = Field(default=0.0, allow_inf_nan=False)
    position_sizing: str = Field(default="")
    staging_plan: str | None = Field(default=None, description="Staging plan for entry, e.g. number of tranches and triggers.")
    tranches: int | None = Field(default=1, description="Number of tranches for entry.")

    @field_validator("entry_price", "stop_loss", mode="before")
    @classmethod
    def _coerce_price(cls, v):
        if v is None:
            return 0.0
        val = _coerce_optional_float(v)
        return float(val) if val is not None else 0.0

    @field_validator("position_sizing", mode="before")
    @classmethod
    def _coerce_sizing(cls, v):
        return str(v) if v is not None else ""


class PortfolioDecisionContract(StructuredDecision, DecisionScenarios):
    executive_summary: str = Field(default="Final portfolio allocation synthesized.", min_length=1)
    investment_thesis: str = Field(default="Based on risk debate and valuation.", min_length=1)
    short_thesis: bool = False
    staging_plan: str | None = Field(default=None, description="Staging plan for initial position building.")
    tranches: int | None = Field(default=1, description="Number of tranches for initial entry when current position is 0.")
    conditional_order: bool = False
    execution_type: Literal["IMMEDIATE", "PENDING", "CONDITIONAL"] = "IMMEDIATE"
    earliest_execution_date: str | None = Field(default=None, description="Earliest execution date if conditional/pending, format 'YYYY-MM-DD'.")
    trigger_condition: str | None = Field(default=None, description="Trigger condition if conditional/pending.")
    opposing_action_reason: str | None = Field(default=None, description="Specific justification written in output_language if action opposes benchmark excess return.")



def horizon_label(horizon_days: int, as_of_date: str | None, lang) -> str:
    is_en = str(lang or "").lower().startswith("en")
    if as_of_date:
        try:
            from tradingagents.dataflows.event_calendar import compute_trading_calendar_end

            end = compute_trading_calendar_end(str(as_of_date), int(horizon_days))
        except Exception:
            end = None
        if end:
            return (
                f"{horizon_days} trading sessions (through {end})"
                if is_en
                else f"{horizon_days} 个交易日（至 {end}）"
            )
    return f"{horizon_days} trading sessions" if is_en else f"{horizon_days} 个交易日"


def render_target_decision(decision: StructuredDecision, as_of_date=None, output_language=None) -> str:
    lang = output_language
    if not lang:
        try:
            from tradingagents.dataflows.config import get_config

            lang = get_config().get("output_language", "zh-CN")
        except Exception:
            lang = "zh-CN"
    return "\n".join([
        f"**Rating**: {decision.rating.value}",
        f"**Target**: {decision.target_value:g} {decision.target_type.value}",
        f"**Horizon**: {horizon_label(decision.horizon_days, as_of_date, lang)}",
        f"**Reason**: {decision.one_line_reason}",
    ])


def render_research_decision(
    decision: ResearchDecisionContract,
    benchmark_expected_return=None,
    as_of_date=None,
    output_language=None,
) -> str:
    return "\n\n".join([
        render_target_decision(decision, as_of_date=as_of_date, output_language=output_language),
        decision.rationale,
        decision.strategic_actions,
        render_scenarios(decision, benchmark_expected_return, output_language),
    ])


def _extract_change_conditions_from_plan(plan) -> list[str]:
    import re
    text = ""
    for attr in ("rationale", "investment_thesis", "strategic_actions", "executive_summary"):
        val = getattr(plan, attr, "")
        if val:
            text += "\n" + val

    conditions = []
    match = re.search(r"(?:conditions\s+that\s+(?:would\s+)?change[^\n:]*[:\n])(.*?)(?:\n\n|\Z)", text, re.IGNORECASE | re.DOTALL)
    search_text = match.group(1) if match else text
    if search_text:
        parts = re.split(r"(?:\(\d+\)|\b\d+\.)\s+", search_text)
        for p in parts:
            clean = p.strip().rstrip(";.,")
            if len(clean) > 15:
                conditions.append(clean)

    if not conditions:
        conditions = [
            "Next quarterly revenue and EPS materially miss or exceed management guidance midpoint",
            "Price sustains recovery above short-term 10-day EMA and medium-term 50-day SMA with volume confirmation",
            "Commercial customer displacement or significant pricing deterioration in core products is verified",
        ]
    return conditions[:5]


def _excess_label(key: str, lang) -> str:
    is_en = str(lang or "").lower().startswith("en")
    if key == "excess_vs_cash":
        return (
            "**Expected excess return vs cash benchmark (DTB3)**"
            if is_en else "**相对现金基准 (DTB3) 预期超额收益**"
        )
    name = key[len("excess_vs_"):]
    if name == "benchmark":
        return (
            "**Expected excess return vs benchmark (same horizon)**"
            if is_en else "**相对基准预期超额收益 (相同期限)**"
        )
    return (
        f"**Expected excess return vs {name} (same horizon)**"
        if is_en else f"**相对 {name} 预期超额收益 (相同期限)**"
    )


def _prior_lines(plan, benchmark, is_en: bool) -> list[str]:
    """One line comparing each scenario probability with the historical same-state share."""
    from tradingagents.agents.scenario_math import prior_band_shares

    prior = benchmark.get("state_prior") if isinstance(benchmark, dict) else None
    shares = prior_band_shares(plan.scenarios, plan.reference_price, (prior or {}).get("returns"))
    if not shares:
        return []
    probs = {str(x.name).lower(): x.probability for x in plan.scenarios}
    names = ({"bull": "bull", "base": "base", "bear": "bear"} if is_en
             else {"bull": "牛市", "base": "基准", "bear": "熊市"})
    order = ("bull", "base", "bear")
    off = [k for k in order if abs(probs[k] - shares[k]) > 0.10]
    gap = shares["unassigned"]
    if is_en:
        text = (f"**Historical same-state share per range** (n={prior['episodes']}, since {prior['since']}): "
                + " / ".join(f"{names[k]} {shares[k]:.0%}" for k in order))
        if gap > 0.005:
            text += f"; {gap:.0%} fall in gaps between the ranges"
        if off:
            text += "; more than 10 pp from history: " + ", ".join(
                f"{names[k]} ({probs[k]:.0%} vs {shares[k]:.0%})" for k in off)
    else:
        text = (f"**历史同类形态落在各区间的比例** (n={prior['episodes']}，{prior['since']} 起)："
                + " / ".join(f"{names[k]} {shares[k]:.0%}" for k in order))
        if gap > 0.005:
            text += f"；{gap:.0%} 落在区间之间的断档"
        if off:
            text += "；与历史相差超过 10 个百分点：" + "、".join(
                f"{names[k]}（{probs[k]:.0%} vs {shares[k]:.0%}）" for k in off)
    return [text]


def render_scenarios(plan, benchmark_expected_return=None, output_language=None) -> str:
    lang = output_language
    if not lang and isinstance(benchmark_expected_return, dict):
        lang = benchmark_expected_return.get("output_language")
    if not lang:
        try:
            from tradingagents.dataflows.config import get_config
            lang = get_config().get("output_language", "zh-CN")
        except Exception:
            lang = "zh-CN"
    is_en = str(lang).lower().startswith("en")

    if is_en:
        lines = ["", "**Scenario Analysis**", "| Scenario | Probability | Price range | Assumptions |", "|---|---:|---:|---|"]
        if not plan.scenarios:
            lines.append("Unavailable: no structured, grounded scenarios supplied.")
        for x in plan.scenarios:
            lines.append(f"| {x.name} | {x.probability:.1%} | {x.price_low:g}–{x.price_high:g} | {x.assumptions} |")
        if plan.scenarios and plan.reference_price:
            benchmark = benchmark_expected_return if benchmark_expected_return is not None else getattr(plan, "benchmark_expected_return", None)
            metrics = compute_scenario_metrics(plan.scenarios, plan.reference_price, benchmark)
            if metrics:
                lines.append(f"**Reference baseline price**: {format_metric('reference_price', plan.reference_price, lang)}")
                lines.append(f"**Scenario weighted price (historical group means)**: {format_metric('weighted_price', metrics['weighted_price'], lang)}")
                lines.append(f"**Expected return (historical group means)**: {format_metric('expected_return', metrics['expected_return'], lang)}")
                for key in metrics["excess_order"]:
                    lines.append(f"{_excess_label(key, lang)}: {format_metric(key, metrics[key], lang)}")
            lines.extend(_sample_mean_lines(metrics, benchmark, lang))
            lines.extend(_prior_lines(plan, benchmark, True))
        conditions = getattr(plan, "change_conditions", None) or []
        if not conditions:
            conditions = _extract_change_conditions_from_plan(plan)
        lines.extend(["", "**Conditions that change the conclusion**", *[f"- {x}" for x in conditions]])
        if plan.waiting_cost:
            lines.append(f"**Waiting opportunity cost**: {plan.waiting_cost}")
    else:
        lines = ["", "**情景分析 (Scenario Analysis)**", "| 情景 | 概率 | 价格区间 | 核心假设 |", "|---|---:|---:|---|"]
        if not plan.scenarios:
            lines.append("不可用：未提供结构化情景数据。")
        for x in plan.scenarios:
            s_name = "牛市 (Bull)" if str(x.name).lower() == "bull" else ("基准 (Base)" if str(x.name).lower() == "base" else ("熊市 (Bear)" if str(x.name).lower() == "bear" else x.name))
            lines.append(f"| {s_name} | {x.probability:.1%} | {x.price_low:g}–{x.price_high:g} | {x.assumptions} |")
        if plan.scenarios and plan.reference_price:
            benchmark = benchmark_expected_return if benchmark_expected_return is not None else getattr(plan, "benchmark_expected_return", None)
            metrics = compute_scenario_metrics(plan.scenarios, plan.reference_price, benchmark)
            if metrics:
                lines.append(f"**基准参考价**: {format_metric('reference_price', plan.reference_price, lang)}")
                lines.append(f"**情景加权价格 (历史样本均值)**: {format_metric('weighted_price', metrics['weighted_price'], lang)}")
                lines.append(f"**预期收益率 (各情景历史实际平均收益加权)**: {format_metric('expected_return', metrics['expected_return'], lang)}")
                for key in metrics["excess_order"]:
                    lines.append(f"{_excess_label(key, lang)}: {format_metric(key, metrics[key], lang)}")
            lines.extend(_sample_mean_lines(metrics, benchmark, lang))
            lines.extend(_prior_lines(plan, benchmark, False))
        conditions = getattr(plan, "change_conditions", None) or []
        if not conditions:
            conditions = _extract_change_conditions_from_plan(plan)
        lines.extend(["", "**使结论发生改变的触发条件**", *[f"- {x}" for x in conditions]])
        if plan.waiting_cost:
            lines.append(f"**等待机会成本**: {plan.waiting_cost}")
    return "\n".join(lines)


def _sample_mean_lines(metrics, benchmark, lang) -> list[str]:
    en = str(lang).lower().startswith("en")
    if not metrics:
        return ["Expected return unavailable: valid ranges or historical samples for each group are missing; no midpoint fallback."
                if en else "预期收益不可计算：缺少有效连续区间或各组历史样本，不使用区间中点替代。"]
    ticker = benchmark.get("ticker", "Benchmark") if isinstance(benchmark, dict) else "Benchmark"
    lines = ["Historical group means include outcomes beyond the displayed tail bounds."
             if en else "各组实际平均收益包含展示区间外的尾部样本。",
             f"| {'Scenario' if en else '情景'} | n | {'Target mean' if en else '标的实际平均收益'} | {ticker} |",
             "|---|---:|---:|---:|"]
    for name in ("bull", "base", "bear"):
        row = metrics["scenario_stats"][name]
        lines.append(f"| {name} | {row['count']} | {format_metric('expected_return', row['mean_return'], lang)} | "
                     f"{format_metric('expected_return', row.get('benchmark_mean_return'), lang)} |")
    if "primary_benchmark_return" in metrics:
        value = format_metric("expected_return", metrics["primary_benchmark_return"], lang)
        lines.append(f"**{ticker} paired return (same dates, horizon and scenario weights)**: {value}"
                     if en else f"**{ticker} 配对收益 (同起止日期、期限、分组及概率权重)**: {value}")
    elif not metrics.get("primary_is_cash"):
        lines.append(f"Excess vs {ticker} unavailable: complete same-date, same-horizon pairs are missing."
                     if en else f"相对 {ticker} 超额收益不可计算：缺少完整的同日期、同期限配对样本。")
    return lines



class ResearchPlan(ScenarioAnalysis):
    """Structured investment plan produced by the Research Manager.

    Hand-off to the Trader: the recommendation pins the directional view,
    the rationale captures which side of the bull/bear debate carried the
    argument, and the strategic actions translate that into concrete
    instructions the trader can execute against.
    """

    recommendation: PortfolioRating = Field(
        description=(
            "The investment recommendation. Exactly one of Buy / Overweight / "
            "Hold / Underweight / Sell. Conflicting arguments alone are not a "
            "reason to Hold: commit to the stronger side, sized by how "
            "decisively it wins. Choose Hold only when the evidence is still "
            "balanced after weighing, or too thin to support a call."
        ),
    )
    rationale: str = Field(
        description=(
            "Conversational summary of the key points from both sides of the "
            "debate, ending with which arguments led to the recommendation. "
            "Speak naturally, as if to a teammate."
        ),
    )
    strategic_actions: str = Field(
        description=(
            "Concrete steps for the trader to implement the recommendation, "
            "including sizing guidance relative to a standard allocation. The "
            "research team does not see the caller's holdings; the trader and "
            "portfolio manager apply the actual position."
        ),
    )
    target_shares: float | None = Field(
        default=None,
        description="Target number of shares/units. Use this OR target_delta_pct, not both.",
        allow_inf_nan=False,
    )
    target_delta_pct: float | None = Field(
        default=None,
        description=(
            "Target change relative to the current quantity as a decimal, e.g. -0.25 "
            "means reduce current holdings by 25%. Use this OR target_shares."
        ),
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def _one_target_form(self):
        if self.target_shares is not None and self.target_delta_pct is not None:
            raise ValueError("target_shares and target_delta_pct are mutually exclusive")
        return self


def render_research_plan(plan: ResearchPlan) -> str:
    """Render a ResearchPlan to markdown for storage and the trader's prompt context."""
    return "\n".join([
        f"**Recommendation**: {plan.recommendation.value}",
        "",
        f"**Rationale**: {plan.rationale}",
        "",
        f"**Strategic Actions**: {plan.strategic_actions}",
        "",
        f"**Target Shares**: {plan.target_shares if plan.target_shares is not None else 'not provided'}",
        f"**Target Delta**: {plan.target_delta_pct if plan.target_delta_pct is not None else 'not provided'}",
        render_scenarios(plan),
    ])


# ---------------------------------------------------------------------------
# Trader
# ---------------------------------------------------------------------------


class TraderProposal(BaseModel):
    """Structured transaction proposal produced by the Trader.

    The trader reads the Research Manager's investment plan and the analyst
    reports, then turns them into a concrete transaction: what action to
    take, the reasoning that justifies it, and the practical levels for
    entry, stop-loss, and sizing.
    """

    action: TraderAction = Field(
        description="The transaction direction. Exactly one of Buy / Hold / Sell.",
    )
    reasoning: str = Field(
        description=(
            "The case for this action, anchored in the analysts' reports and "
            "the research plan. Two to four sentences."
        ),
    )
    entry_price: float | None = Field(
        default=None,
        description=(
            "Optional entry price target as an absolute number in the instrument's "
            "quote currency (e.g. 189.5), never a percentage or a range. Omit it "
            "if you cannot state a specific level."
        ),
    )
    stop_loss: float | None = Field(
        default=None,
        description=(
            "Optional stop-loss as an absolute price in the instrument's quote "
            "currency (e.g. 172.0), never a percentage. Convert a percentage "
            "distance to the price level it implies, or omit it."
        ),
    )
    position_sizing: str | None = Field(
        default=None,
        description="Optional sizing guidance, e.g. '5% of portfolio'.",
    )

    @field_validator("entry_price", "stop_loss", mode="before")
    @classmethod
    def _nullish_float_to_none(cls, v):
        return _coerce_optional_float(v)


def render_trader_proposal(proposal: TraderProposal) -> str:
    """Render a TraderProposal to markdown.

    The trailing ``FINAL TRANSACTION PROPOSAL: **BUY/HOLD/SELL**`` line is
    preserved for backward compatibility with the analyst stop-signal text
    and any external code that greps for it.
    """
    parts = [
        f"**Action**: {proposal.action.value}",
        "",
        f"**Reasoning**: {proposal.reasoning}",
    ]
    # Named even when absent, so a reader can tell a level the trader chose not
    # to give from one the schema never asked for.
    for label, value in (("Entry Price", proposal.entry_price),
                         ("Stop Loss", proposal.stop_loss),
                         ("Position Sizing", proposal.position_sizing)):
        parts.extend(["", f"**{label}**: {value if value is not None and value != '' else 'not provided'}"])
    parts.extend([
        "",
        f"FINAL TRANSACTION PROPOSAL: **{proposal.action.value.upper()}**",
    ])
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Portfolio Manager
# ---------------------------------------------------------------------------


class PortfolioDecision(ScenarioAnalysis):
    """Structured output produced by the Portfolio Manager.

    The model fills every field as part of its primary LLM call; no separate
    extraction pass is required. Field descriptions double as the model's
    output instructions, so the prompt body only needs to convey context and
    the rating-scale guidance.
    """

    rating: PortfolioRating = Field(
        description=(
            "The final position rating. Exactly one of Buy / Overweight / Hold / "
            "Underweight / Sell, picked based on the analysts' debate. "
            "Conflicting arguments alone are not a reason to Hold: commit to the "
            "stronger side, sized by how decisively it wins. Choose Hold only "
            "when the evidence is still balanced after weighing, or too thin to "
            "support a call."
        ),
    )
    executive_summary: str = Field(
        description=(
            "A concise action plan covering entry strategy, position sizing, "
            "key risk levels, and time horizon. Two to four sentences."
        ),
    )
    investment_thesis: str = Field(
        description=(
            "Detailed reasoning anchored in specific evidence from the analysts' "
            "debate. If prior lessons are referenced in the prompt context, "
            "incorporate them; otherwise rely solely on the current analysis."
        ),
    )
    price_target: float | None = Field(
        default=None,
        description="Optional target price in the instrument's quote currency.",
    )
    time_horizon: str | None = Field(
        default=None,
        description="Optional recommended holding period, e.g. '3-6 months'.",
    )
    target_shares: float | None = Field(
        default=None,
        description="Target number of shares/units; use this OR target_delta_pct.",
        allow_inf_nan=False,
    )
    target_delta_pct: float | None = Field(
        default=None,
        description="Target change relative to current quantity as a decimal; use this OR target_shares.",
        allow_inf_nan=False,
    )
    short_thesis: bool = Field(
        default=False,
        description="True only when the thesis explicitly recommends opening or increasing a short position.",
    )

    @field_validator("price_target", mode="before")
    @classmethod
    def _nullish_float_to_none(cls, v):
        return _coerce_optional_float(v)

    @model_validator(mode="after")
    def _one_target_form(self):
        if self.target_shares is not None and self.target_delta_pct is not None:
            raise ValueError("target_shares and target_delta_pct are mutually exclusive")
        return self


def render_pm_decision(decision: PortfolioDecision, order=None) -> str:
    """Render a PortfolioDecision back to the markdown shape the rest of the system expects.

    Memory log, CLI display, and saved report files all read this markdown,
    so the rendered output preserves the exact section headers (``**Rating**``,
    ``**Executive Summary**``, ``**Investment Thesis**``) that downstream
    parsers and the report writers already handle.
    """
    parts = [
        f"**Rating**: {decision.rating.value}",
        "",
        f"**Executive Summary**: {decision.executive_summary}",
        "",
        f"**Investment Thesis**: {decision.investment_thesis}",
    ]
    # Named even when absent: a missing line reads as a field nobody asked for,
    # so a reader cannot tell "no target" from "target not reported".
    target = decision.price_target if decision.price_target is not None else "not provided"
    parts.extend(["", f"**Price Target**: {target}"])
    parts.extend(["", f"**Time Horizon**: {decision.time_horizon or 'not provided'}"])
    parts.extend(["", f"**Target Shares**: {decision.target_shares if decision.target_shares is not None else 'not provided'}"])
    parts.extend(["", f"**Target Delta**: {decision.target_delta_pct if decision.target_delta_pct is not None else 'not provided'}"])
    if order is not None:
        parts.extend([
            "", f"**Action**: {order.action}",
            f"**Order Quantity**: {order.order_quantity:g}",
            f"**Position After**: {order.position_after:g}" if order.position_after is not None else "**Position After**: not provided",
            f"**Rounding Affected**: {'yes' if order.rounding_affected else 'no'}",
            f"**Execution Detail**: {order.explanation}",
        ])
    parts.append(render_scenarios(decision))
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Sentiment Analyst
# ---------------------------------------------------------------------------


class SentimentBand(StrEnum):
    """Discrete sentiment direction produced by the Sentiment Analyst.

    Six tiers keep the signal granular enough to be actionable while remaining
    small enough for every provider to map reliably from its JSON output.
    """

    BULLISH = "Bullish"
    MILDLY_BULLISH = "Mildly Bullish"
    NEUTRAL = "Neutral"
    MIXED = "Mixed"
    MILDLY_BEARISH = "Mildly Bearish"
    BEARISH = "Bearish"


class SentimentReport(BaseModel):
    """Structured sentiment report produced by the Sentiment Analyst.

    Replaces the previous free-form prose output so downstream consumers
    (dashboards, audit logs, PDF renderers, other agents) can read
    ``overall_band`` and ``overall_score`` without maintaining fragile regex
    fallbacks that drift with every model release. ``narrative`` preserves the
    rich source-by-source analysis; ``render_sentiment_report`` prepends a
    deterministic header so the saved report stays human-readable.
    """

    overall_band: SentimentBand = Field(
        description=(
            "Overall sentiment direction. Exactly one of: "
            "Bullish / Mildly Bullish / Neutral / Mixed / Mildly Bearish / Bearish. "
            "Use Mixed when sources point in clearly different directions. "
            "Use Neutral only when all sources are genuinely silent or non-committal."
        ),
    )
    overall_score: float = Field(
        ge=0.0,
        le=10.0,
        description=(
            "Numeric sentiment intensity on a 0–10 scale. "
            "0 = maximally bearish, 5 = neutral, 10 = maximally bullish. "
            "Guideline for consistency with overall_band: "
            "Bullish ~6.5–10, Mildly Bullish ~5.5–6.4, Neutral/Mixed ~4.5–5.5, "
            "Mildly Bearish ~3.5–4.4, Bearish ~0–3.4. "
            "Only the 0–10 bounds are enforced."
        ),
    )
    confidence: Literal["low", "medium", "high"] = Field(
        description=(
            "Confidence in the assessment based on data quality and sample size. "
            "Use 'low' when one or more sources returned a placeholder or fewer "
            "than 5 data points; 'medium' when data is present but sparse; "
            "'high' when all three sources returned substantive data."
        ),
    )
    narrative: str = Field(
        description=(
            "Full sentiment report covering, in order: "
            "(1) source-by-source breakdown with specific evidence (cite message "
            "counts, ratios, notable posts); "
            "(2) cross-source divergences and alignments; "
            "(3) dominant narrative themes; "
            "(4) catalysts and risks surfaced by the data; "
            "(5) a markdown table summarising key sentiment signals, their "
            "direction, source, and supporting evidence. "
            "Keep it informative and substantive: develop each section thoroughly "
            "with concrete evidence so every point adds new signal for the trader."
        ),
    )


def render_sentiment_report(report: SentimentReport) -> str:
    """Render a SentimentReport to the markdown shape the rest of the system expects.

    The structured header (band + score + confidence) is prepended to the
    narrative so the saved report is both human-readable and machine-parseable
    without regex.
    """
    return "\n".join([
        f"**Overall Sentiment:** **{report.overall_band.value}** "
        f"(Score: {report.overall_score:.1f}/10)",
        f"**Confidence:** {report.confidence.capitalize()}",
        "",
        report.narrative,
    ])
