"""Code-owned scenario arithmetic and display formatting.

The probability-weighted price, the expected return and every benchmark excess
return are computed here and nowhere else.  The rendered scenario table and the
decision prose both read from these functions: prompts ask the models for
placeholders, and :func:`fill_metric_placeholders` substitutes the formatted
values, so the two cannot disagree.
"""

from __future__ import annotations

import re
from math import isclose
from statistics import mean

CASH_BENCHMARK_TICKER = "DTB3"

PLACEHOLDER_NAMES = (
    "WEIGHTED_PRICE",
    "EXPECTED_RETURN",
    "EXCESS_VS_CASH",
    "EXCESS_VS_BENCHMARK",
    "BENCHMARK_RETURN",
)

_PLACEHOLDER_RE = re.compile(r"\{\{\s*([A-Za-z0-9_]+)\s*\}\}")


def is_english(lang) -> bool:
    return str(lang or "").lower().startswith("en")


def _field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _as_float(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _open_tail_stand_in(low, high, ref) -> bool:
    """A bound of ~0 or ~infinity stands in for an open tail; its midpoint means nothing."""
    return low <= 0.01 * ref or high >= 100 * ref


def prior_band_shares(scenarios, reference_price, returns) -> dict:
    """Share of historical outcomes inside each scenario's price range.

    Bear takes everything below its high, bull everything from its low, base its own
    range; ``unassigned`` is what falls in gaps between ranges (negative when they overlap).
    """
    ref = _as_float(reference_price)
    if not scenarios or not returns or ref is None or ref <= 0:
        return {}
    bands = {}
    for s in scenarios:
        low, high = _as_float(_field(s, "price_low")), _as_float(_field(s, "price_high"))
        if low is None or high is None or _open_tail_stand_in(low, high, ref):
            return {}
        bands[str(_field(s, "name")).lower()] = (low / ref - 1, high / ref - 1)
    if set(bands) != {"bull", "base", "bear"}:
        return {}
    n = len(returns)
    shares = {
        "bear": sum(r < bands["bear"][1] for r in returns) / n,
        "base": sum(bands["base"][0] <= r < bands["base"][1] for r in returns) / n,
        "bull": sum(r >= bands["bull"][0] for r in returns) / n,
    }
    shares["unassigned"] = 1 - sum(shares.values())
    return shares


def compute_scenario_metrics(scenarios, reference_price, benchmark=None) -> dict:
    """Weight historical group means, retaining outcomes beyond displayed tail bounds.

    ``benchmark`` supplies the historical state prior and paired benchmark data.
    Excess values are keyed ``excess_vs_cash`` and
    ``excess_vs_<TICKER>``; a benchmark whose return is unknown leaves its key
    out instead of standing in a zero.  An empty dict means the inputs cannot
    support a calculation at all.
    """
    ref = _as_float(reference_price)
    prior = (benchmark.get("state_prior") or {}) if isinstance(benchmark, dict) else {}
    returns = [_as_float(r) for r in prior.get("returns") or []]
    if not scenarios or ref is None or ref <= 0 or not returns or None in returns:
        return {}
    if any(value < -1 for value in returns):
        return {}
    bands = {}
    for scenario in scenarios:
        name = str(_field(scenario, "name")).lower()
        probability = _as_float(_field(scenario, "probability"))
        low = _as_float(_field(scenario, "price_low"))
        high = _as_float(_field(scenario, "price_high"))
        if (name in bands or probability is None or not 0 <= probability <= 1
                or low is None or high is None or low >= high
                or _open_tail_stand_in(low, high, ref)):
            return {}
        bands[name] = (probability, low, high)
    if (set(bands) != {"bull", "base", "bear"}
            or not isclose(sum(b[0] for b in bands.values()), 1.0, abs_tol=1e-8)
            or not isclose(bands["bear"][2], bands["base"][1], abs_tol=1e-8)
            or not isclose(bands["base"][2], bands["bull"][1], abs_tol=1e-8)):
        return {}

    # Compare returns with return thresholds, avoiding price multiplication at a boundary.
    lower, upper = bands["base"][1] / ref - 1, bands["bull"][1] / ref - 1
    groups = {name: [] for name in bands}
    for i, value in enumerate(returns):
        groups["bear" if value < lower else "bull" if value >= upper else "base"].append(i)
    if any(not indices for indices in groups.values()):
        return {}
    stats = {
        name: {"count": len(indices), "mean_return": mean(returns[i] for i in indices)}
        for name, indices in groups.items()
    }
    expected = sum(bands[name][0] * row["mean_return"] for name, row in stats.items())
    metrics = {
        "weighted_price": ref * (1 + expected),
        "expected_return": expected,
        "reference_price": ref,
        "method": "historical_scenario_means",
        "scenario_stats": stats,
        "excess_order": [],
    }

    def add(key: str, value, primary: bool = False) -> None:
        if value is None or key in metrics:
            return
        metrics[key] = value
        metrics["excess_order"].append(key)
        if primary:
            metrics["primary_excess_key"] = key

    if isinstance(benchmark, dict):
        primary_return = None
        primary_label = benchmark.get("ticker")
        risk_free = benchmark.get("risk_free_rate") or {}
        cash_yield = _as_float(risk_free.get("horizon_yield"))
        primary_is_cash = (
            benchmark.get("primary_benchmark_type") == "cash"
            or str(primary_label or "").upper() == CASH_BENCHMARK_TICKER
            or (not primary_label and cash_yield is not None)
        )
        if primary_is_cash and cash_yield is None:
            cash_yield = _as_float(benchmark.get("expected_return"))
        paired = benchmark.get("paired_benchmark") or {}
        paired_returns = [_as_float(r) for r in paired.get("benchmark_returns") or []]
        if (paired.get("ticker") == primary_label
                and prior.get("horizon_days")
                and len(prior.get("episode_dates") or []) == len(returns)
                and len(prior.get("end_dates") or []) == len(returns)
                and paired.get("horizon_days") == benchmark.get("horizon_days") == prior.get("horizon_days")
                and paired.get("episode_dates") == prior.get("episode_dates")
                and paired.get("end_dates") == prior.get("end_dates")
                and paired.get("target_returns") == prior.get("returns")
                and len(paired_returns) == len(returns) and None not in paired_returns
                and all(value >= -1 for value in paired_returns)):
            for name, indices in groups.items():
                stats[name]["benchmark_mean_return"] = mean(paired_returns[i] for i in indices)
            primary_return = sum(bands[name][0] * row["benchmark_mean_return"] for name, row in stats.items())
            metrics["paired_episodes"] = len(returns)
            metrics["primary_benchmark_return"] = primary_return
        metrics["primary_is_cash"] = primary_is_cash
        if primary_is_cash:
            if cash_yield is not None:
                metrics["cash_yield"] = cash_yield
                add("excess_vs_cash", expected - cash_yield, primary=True)
        else:
            if primary_label and primary_return is not None:
                add(f"excess_vs_{primary_label}", expected - primary_return, primary=True)
            if cash_yield is not None:
                metrics["cash_yield"] = cash_yield
                add("excess_vs_cash", expected - cash_yield, primary=not primary_label)
        alt = benchmark.get("alt_etf_estimate") or {}
        alt_return = _as_float(alt.get("expected_return"))
        alt_label = alt.get("ticker") or benchmark.get("alt_etf_ticker")
        if alt_return is not None and alt_label:
            add(f"excess_vs_{alt_label}", expected - alt_return)
    return metrics


def format_metric(key, value, lang=None) -> str:
    """Format one metric exactly as the scenario table and the prose show it."""
    number = _as_float(value)
    if number is None:
        return "n/a"
    key = str(key or "")
    if key.startswith("excess"):
        return f"{number * 100:.2f} " + ("pp" if is_english(lang) else "个百分点")
    if "price" in key:
        # Half-up at the displayed precision; the epsilon absorbs binary float
        # representation (908.915 is stored just below the exact midpoint).
        return f"${number + 1e-9:.2f}"
    return f"{number * 100:.2f}%"


def _placeholder_key(name: str, metrics: dict) -> str | None:
    if name == "WEIGHTED_PRICE":
        return "weighted_price"
    if name == "EXPECTED_RETURN":
        return "expected_return"
    if name == "EXCESS_VS_CASH":
        return "excess_vs_cash"
    if name == "EXCESS_VS_BENCHMARK":
        return metrics.get("primary_excess_key")
    if name == "BENCHMARK_RETURN":
        return "cash_yield" if metrics.get("primary_is_cash") else "primary_benchmark_return"
    return None


def _missing_note(name: str, lang) -> str:
    reasons = {
        "WEIGHTED_PRICE": (
            "scenario ranges, reference price or historical group samples are unavailable",
            "缺少有效情景区间、参考价或各组历史样本",
        ),
        "EXPECTED_RETURN": (
            "scenario ranges, reference price or historical group samples are unavailable",
            "缺少有效情景区间、参考价或各组历史样本",
        ),
        "EXCESS_VS_CASH": (
            "the cash benchmark return is unavailable",
            "缺少现金基准收益率",
        ),
        "EXCESS_VS_BENCHMARK": (
            "the primary benchmark or same-date, same-horizon paired samples are unavailable",
            "缺少主基准或同日期、同期限的配对样本",
        ),
        "BENCHMARK_RETURN": (
            "the primary benchmark or complete paired historical samples are unavailable",
            "缺少主基准或完整配对历史样本",
        ),
    }
    marker = "placeholder " + name if is_english(lang) else "占位符 " + name
    if name not in reasons:
        return (
            f"{marker} could not be filled: unknown placeholder; shown as n/a."
            if is_english(lang)
            else f"{marker} 无法填充：未知占位符；已显示为 n/a。"
        )
    en, zh = reasons[name]
    return (
        f"{marker} could not be filled: {en}; shown as n/a."
        if is_english(lang)
        else f"{marker} 无法填充：{zh}；已显示为 n/a。"
    )


def fill_metric_placeholders(text, metrics, lang=None) -> tuple[str, list[str]]:
    """Substitute metric placeholders with code-formatted values.

    Returns the filled text plus one note per placeholder that could not be
    filled (including unknown placeholders), so the caller can record the
    reason in the calibration block.  No ``{{`` survives the substitution.
    """
    if not text:
        return text, []
    metrics = metrics or {}
    notes: list[str] = []

    def replace(match):
        name = match.group(1)
        key = _placeholder_key(name, metrics)
        value = metrics.get(key) if key else None
        if value is None:
            notes.append(_missing_note(name, lang))
            return "n/a"
        return format_metric(key, value, lang)

    return _PLACEHOLDER_RE.sub(replace, text), notes
