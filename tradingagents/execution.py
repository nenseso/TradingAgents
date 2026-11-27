"""Deterministic conversion from portfolio targets to broker-neutral orders."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel


class ExecutionConfig(BaseModel):
    allow_fractional: bool = False
    allow_short: bool = False
    rounding: Literal["nearest", "floor", "ceil"] = "nearest"
    tie_break: Literal["toward_hold", "toward_trade", "down", "up"] = "toward_hold"


class OrderResult(BaseModel):
    rating: str
    current_quantity: float | None
    requested_target: float | None
    target_quantity: float | None
    order_quantity: float
    position_after: float | None
    action: Literal["BUY", "SELL", "HOLD", "NO_TRADE", "SHORT", "PENDING", "CONDITIONAL"]
    rounding_affected: bool = False
    explanation: str
    intended_delta: str | float | None = None
    effective_action: str | None = None
    pm_override: bool = False
    planned_quantity: float | None = None
    earliest_execution_date: str | None = None
    trigger_condition: str | None = None


def _round_order(quantity: float, mode: str, tie_break: str) -> float:
    if mode != "nearest":
        rounded = math.floor(abs(quantity)) if mode == "floor" else math.ceil(abs(quantity))
        return math.copysign(rounded, quantity)
    absolute = abs(quantity)
    lower = math.floor(absolute)
    fraction = absolute - lower
    tied = math.isclose(fraction, 0.5, rel_tol=0, abs_tol=1e-10)
    is_trade_bias = tie_break in ("toward_trade", "up")
    rounded = lower + (1 if (not tied and fraction > 0.5) or (tied and is_trade_bias) else 0)
    return math.copysign(rounded, quantity)


def resolve_order(
    rating: str,
    current_quantity: float | None,
    *,
    target_shares: float | None = None,
    target_delta_pct: float | None = None,
    target_type: str | None = None,
    target_value: float | None = None,
    current_price: float | None = None,
    total_assets: float | None = None,
    max_position_weight: float | None = None,
    short_thesis: bool = False,
    config: ExecutionConfig | dict | None = None,
) -> OrderResult:
    """Resolve one target into an order without using model prose."""
    settings = config if isinstance(config, ExecutionConfig) else ExecutionConfig.model_validate(config or {})
    if max_position_weight is not None and (
            isinstance(max_position_weight, bool) or not math.isfinite(max_position_weight)
            or not 0 <= max_position_weight <= 1):
        raise ValueError("max_position_weight must be null or a fraction between zero and one")
    if target_type is not None:
        if target_shares is not None or target_delta_pct is not None or target_value is None:
            raise ValueError("target_type requires target_value and cannot mix legacy target arguments")
        if isinstance(target_value, bool) or not math.isfinite(target_value):
            raise ValueError("target_value must be a finite number")
        if target_type == "shares":
            target_shares = target_value
        elif target_type == "delta_pct":
            target_delta_pct = target_value
        elif target_type == "weight":
            if current_price is None or total_assets is None or not math.isfinite(current_price) or not math.isfinite(total_assets) or current_price <= 0 or total_assets <= 0:
                raise ValueError("weight target requires positive current_price and total_assets")
            target_shares = (total_assets * target_value) / current_price
        else:
            raise ValueError(f"unknown target_type: {target_type}")
    if target_shares is not None and target_delta_pct is not None:
        raise ValueError("provide target_shares or target_delta_pct, not both")
    if current_quantity is None:
        return OrderResult(
            rating=rating, current_quantity=None, requested_target=None,
            target_quantity=None, order_quantity=0, position_after=None,
            action="NO_TRADE", explanation="No portfolio context was supplied; no order inferred.",
        )
    for value in (current_quantity, target_shares, target_delta_pct):
        if value is not None and (isinstance(value, bool) or not math.isfinite(value)):
            raise ValueError("position and target must be finite numbers")
    current = float(current_quantity)
    target = target_shares if target_shares is not None else (
        current * (1 + target_delta_pct) if target_delta_pct is not None else None
    )
    if target is None:
        if current == 0 and rating in {"Underweight", "Sell"}:
            return OrderResult(
                rating=rating, current_quantity=current, requested_target=None,
                target_quantity=0, order_quantity=0, position_after=0,
                action="NO_TRADE", explanation="Zero holdings; bearish rating means do not open a position.",
            )
        return OrderResult(
            rating=rating, current_quantity=current, requested_target=None,
            target_quantity=None, order_quantity=0, position_after=current,
            action="HOLD", explanation="The decision did not specify a target position.",
        )
    target = float(target)
    if not math.isfinite(target):
        raise ValueError("converted target must be finite")
    requested_target = target
    if current == 0 and rating in {"Underweight", "Sell"} and not (
            settings.allow_short and short_thesis and target < 0):
        target = 0.0
    if not settings.allow_short or not short_thesis:
        target = max(0.0, target)
    if max_position_weight is not None:
        if current_price is None or total_assets is None or not math.isfinite(current_price) or not math.isfinite(total_assets) or current_price <= 0 or total_assets <= 0:
            raise ValueError("configured weight cap requires portfolio valuation")
        maximum_shares = max_position_weight * total_assets / current_price
        target = min(target, maximum_shares)
    delta = target - current
    executed_delta = delta if settings.allow_fractional else _round_order(delta, settings.rounding, settings.tie_break)
    if not settings.allow_short or not short_thesis:
        maximum_sale = max(0.0, current) if settings.allow_fractional else math.floor(max(0.0, current))
        executed_delta = max(executed_delta, -maximum_sale)
    if max_position_weight is not None and executed_delta > 0:
        remaining = max(0, maximum_shares - current)
        executed_delta = min(executed_delta, remaining if settings.allow_fractional else math.floor(remaining))
    after = current + executed_delta
    rounding_affected = not math.isclose(executed_delta, delta, rel_tol=0, abs_tol=1e-9)
    if executed_delta > 0:
        action = "BUY"
    elif executed_delta < 0:
        action = "SHORT" if after < 0 and settings.allow_short and short_thesis else "SELL"
    else:
        action = "NO_TRADE" if current == 0 else "HOLD"
    explanation = (
        (f"target delta {target_delta_pct:.1%}; " if target_delta_pct is not None else "")
        + f"target {target:g} shares - current {current:g} = delta {delta:g}; "
        f"executed {executed_delta:g}"
    )
    if rounding_affected:
        explanation += f" using {settings.rounding} rounding (tie_break={settings.tie_break})"
    if (current == 0 and target <= 0 and rating in {"Underweight", "Sell"}
            and (not settings.allow_short or not short_thesis)):
        action = "NO_TRADE"
        explanation += "; zero holdings and short selling is disabled"
    if rating == "REVIEW":
        executed_delta, after, action = 0, current, "NO_TRADE"
        explanation += "; missing typed rating requires review"
    if abs(executed_delta) < 1e-9:
        executed_delta = 0.0
    prefix = f"{target_value:g} {target_type} → " if target_type is not None else ""
    rule = "fractional execution" if settings.allow_fractional else f"{settings.rounding}, tie_break={settings.tie_break}"
    explanation = prefix + f"theoretical target {requested_target:g} shares → constrained target {target:g} shares → delta {delta:g} → {rule} → {action} {abs(executed_delta):g} shares"
    if rounding_affected and abs(executed_delta) < 1e-9 and abs(delta) > 1e-9:
        from tradingagents.dataflows.config import get_config
        cfg_lang = str(get_config().get("output_language") or "").lower()
        if cfg_lang.startswith("en"):
            explanation += " (target delta rounded to 0 shares, maintaining current holdings)"
        else:
            explanation += " (目标比例取整后为 0 股，即维持现状)"
    return OrderResult(
        rating=rating, current_quantity=current, requested_target=requested_target,
        target_quantity=target, order_quantity=0.0 if abs(executed_delta) < 1e-9 else executed_delta,
        position_after=after, action=action, rounding_affected=rounding_affected,
        explanation=explanation,
    )


def compute_actionable_rungs(
    current_quantity: float | None,
    current_price: float | None = None,
    total_assets: float | None = None,
    cash: float | None = None,
    max_position_weight: float | None = None,
    config: ExecutionConfig | dict | None = None,
) -> str:
    """Precompute discrete actionable integer share rungs for portfolio manager decisions."""
    if current_quantity is None:
        return "Discrete execution rungs unavailable: current position quantity not supplied."
    settings = config if isinstance(config, ExecutionConfig) else ExecutionConfig.model_validate(config or {})
    curr = float(current_quantity)
    if settings.allow_fractional:
        return f"Fractional shares permitted: continuous position sizing available (current holdings: {curr:g} shares)."

    lines = [
        "### 可执行离散交易档位 (Discrete Actionable Execution Rungs)",
        f"- 当前持仓: {curr:g} 股 (最小交易单位: 1 股整股交易，不支持小数股)",
    ]
    if current_price and current_price > 0:
        lines.append(f"- 当前参考股价: ${current_price:.2f}, 当前持仓市值: ${curr * current_price:,.2f}")

    rungs = []
    # 1. Sell / De-risk rungs
    if curr > 0:
        int_curr = int(math.floor(curr))
        rungs.append(f"  * 清仓 (Sell All): target_shares=0 (delta=-{int_curr}股, delta_pct=-100.0%)")
        for s in range(int_curr - 1, 0, -1):
            sold = int_curr - s
            pct = -(sold / curr) * 100.0
            rungs.append(f"  * 减仓 {sold} 股: target_shares={s} (delta=-{sold}股, delta_pct={pct:.1f}%)")

    # 2. Hold rung
    rungs.append(f"  * 维持现状 (Hold): target_shares={curr:g} (delta=0股, delta_pct=0.0%)")

    # 3. Buy / Add rungs
    max_add = 5
    if cash is not None and current_price and current_price > 0:
        cash_shares = int(math.floor(max(0.0, cash) / current_price))
        max_add = min(max_add, cash_shares)
    if max_position_weight is not None and total_assets and current_price and current_price > 0:
        weight_max_shares = int(math.floor(max_position_weight * total_assets / current_price))
        remaining = max(0, weight_max_shares - int(math.floor(curr)))
        max_add = min(max_add, remaining)

    for b in range(1, max(1, min(max_add, 5)) + 1):
        target_s = curr + b
        pct = (b / curr * 100.0) if curr > 0 else 0.0
        pct_str = f", delta_pct=+{pct:.1f}%" if curr > 0 else ""
        cost_str = f" [需资金约 ${b * current_price:,.2f}]" if current_price else ""
        rungs.append(f"  * 加仓 {b} 股: target_shares={target_s:g} (delta=+{b}股{pct_str}){cost_str}")

    lines.extend(rungs)
    lines.append(
        "【执行纪律与取整规则】：\n"
        "1. 在整股交易限制下，若目标变动计算后不足 1 股（例如在 2 股持仓下减仓 10% 即 -0.2 股），"
        "四舍五入取整后实际下单股数将为 0 股，即维持现状。\n"
        "2. 若意图产生真实交易，必须在上述可执行档位中明确选择目标股数（如 target_type='shares', target_value=1 或 target_value=0）；\n"
        "3. 若决策判定维持现状或目标比例取整后为 0，必须在执行说明中明确注明'目标比例取整后为 0，即维持现状'。"
    )
    return "\n".join(lines)
