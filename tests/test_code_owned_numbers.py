"""T3: scenario-derived numbers are computed and formatted by code only.

The regression uses the 2026-10-26 NVDA research-manager paragraph that
reported $219.80 / +4.19% / +3.23 pp while the code table showed $219.75 /
4.17% / 3.21 pp.  After T3 the prose carries the table's own strings, and the
calibration note records what was replaced.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tests.decision_fixtures import decision_for, sampled_benchmark
from tradingagents.agents.decision_contract import (
    calibrate_numerical_consistency,
    metric_placeholder_instructions,
)
from tradingagents.agents.managers.portfolio_manager import create_portfolio_manager
from tradingagents.agents.managers.research_manager import create_research_manager
from tradingagents.agents.scenario_math import (
    PLACEHOLDER_NAMES,
    compute_scenario_metrics,
    fill_metric_placeholders,
    format_metric,
)
from tradingagents.agents.schemas import (
    PortfolioDecisionContract,
    ResearchDecisionContract,
    Scenario,
    TraderDecisionContract,
    render_scenarios,
    render_target_decision,
)
from tradingagents.agents.trader.trader import create_trader
from tradingagents.dataflows.event_calendar import compute_trading_calendar_end

FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "nvda_20261026_investment_plan.md"
)
REFERENCE_PRICE = 210.96
CASH_HORIZON_YIELD = 0.0096


def _scenarios():
    return [
        Scenario(name="bull", probability=0.25, price_low=240.0, price_high=270.0),
        Scenario(name="base", probability=0.45, price_low=200.0, price_high=240.0),
        Scenario(name="bear", probability=0.30, price_low=180.0, price_high=200.0),
    ]


def _benchmark(**overrides):
    benchmark = {
        "ticker": "DTB3",
        "primary_benchmark_type": "cash",
        "expected_return": CASH_HORIZON_YIELD,
        "risk_free_rate": {"horizon_yield": CASH_HORIZON_YIELD},
    }
    benchmark.update(overrides)
    if benchmark.get("ticker") != "DTB3":
        benchmark.pop("primary_benchmark_type", None)
    return sampled_benchmark(REFERENCE_PRICE, [255, 220, 190], benchmark)


SPY_BENCHMARK = _benchmark(
    alt_etf_ticker="SPY",
    alt_etf_estimate={"ticker": "SPY", "expected_return": 0.0175},
)
NVDA_ALIASES = ["NVDA", "NVIDIA"]


def _calibrate(text, lang="en", **kwargs):
    return calibrate_numerical_consistency(
        text,
        reference_price=REFERENCE_PRICE,
        scenarios=_scenarios(),
        benchmark_expected_return=SPY_BENCHMARK,
        output_language=lang,
        instrument_aliases=NVDA_ALIASES,
        **kwargs,
    )


class _Plan:
    def __init__(self, scenarios, reference_price, waiting_cost=""):
        self.scenarios = scenarios
        self.reference_price = reference_price
        self.waiting_cost = waiting_cost
        self.change_conditions = ["an observable condition"]


def _body(text):
    return text.split("> [!NOTE]")[0]


def _table_value(rendered, prefix):
    for line in rendered.splitlines():
        if line.startswith(prefix):
            return line[len(prefix):].strip()
    raise AssertionError(f"missing table row: {prefix}")


# ---------------------------------------------------------------------------
# Acceptance 1: the NVDA regression paragraph matches the rendered table
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_nvda_prose_carries_the_tables_own_numbers():
    paragraph = FIXTURE.read_text(encoding="utf-8").splitlines()[9]
    assert "219.80" in paragraph and "4.19%" in paragraph and "3.23" in paragraph

    scenarios = _scenarios()
    benchmark = _benchmark()
    table = render_scenarios(_Plan(scenarios, REFERENCE_PRICE), benchmark, "en")

    calibrated, notes = calibrate_numerical_consistency(
        paragraph,
        reference_price=REFERENCE_PRICE,
        scenarios=scenarios,
        benchmark_expected_return=benchmark,
        output_language="en",
    )
    body = _body(calibrated)

    prefixes = (
        "**Scenario weighted price (historical group means)**: ",
        "**Expected return (historical group means)**: ",
        "**Expected excess return vs cash benchmark (DTB3)**: ",
    )
    for prefix in prefixes:
        assert _table_value(table, prefix) in body, prefix

    for stale in ("219.80", "4.19%", "3.23"):
        assert stale not in body
    # The original figures are quoted in the calibration note, not left in the prose.
    joined = "\n".join(notes)
    for original in ("219.80", "4.19%", "3.23"):
        assert original in joined


# ---------------------------------------------------------------------------
# Acceptance 2: placeholders come from format_metric; missing data says why
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_placeholders_fill_from_format_metric():
    metrics = compute_scenario_metrics(_scenarios(), REFERENCE_PRICE, _benchmark())
    text = "Weighted price {{WEIGHTED_PRICE}}, expected {{EXPECTED_RETURN}}."
    filled, notes = fill_metric_placeholders(text, metrics, "en")
    assert notes == []
    assert filled == (
        "Weighted price "
        + format_metric("weighted_price", metrics["weighted_price"], "en")
        + ", expected "
        + format_metric("expected_return", metrics["expected_return"], "en")
        + "."
    )
    assert "{{" not in filled


@pytest.mark.unit
def test_a_cash_yield_on_its_own_becomes_the_primary_excess():
    metrics = compute_scenario_metrics(
        _scenarios(),
        REFERENCE_PRICE,
        _benchmark(ticker=None),
    )
    assert metrics["excess_vs_cash"] == pytest.approx(0.0320666, abs=1e-6)
    assert metrics["primary_excess_key"] == "excess_vs_cash"


@pytest.mark.unit
def test_missing_cash_benchmark_fills_na_and_records_the_reason():
    benchmark = _benchmark(ticker="QQQ", expected_return=0.01, risk_free_rate={})
    metrics = compute_scenario_metrics(_scenarios(), REFERENCE_PRICE, benchmark)
    assert "excess_vs_cash" not in metrics
    filled, notes = fill_metric_placeholders(
        "Excess {{EXCESS_VS_CASH}}; primary {{EXCESS_VS_BENCHMARK}}.", metrics, "en"
    )
    assert filled.startswith("Excess n/a; primary ")
    assert "{{" not in filled
    assert notes and "cash benchmark" in notes[0]

    explained, _ = calibrate_numerical_consistency(
        filled,
        reference_price=REFERENCE_PRICE,
        scenarios=_scenarios(),
        benchmark_expected_return=benchmark,
        output_language="en",
        extra_notes=notes,
    )
    assert "**Numerical Consistency Calibration**" in explained
    assert "cash benchmark" in explained
    assert "{{" not in explained


@pytest.mark.unit
def test_unknown_placeholders_never_survive():
    metrics = compute_scenario_metrics(_scenarios(), REFERENCE_PRICE, _benchmark())
    filled, notes = fill_metric_placeholders("value {{NOT_A_METRIC}}", metrics, "en")
    assert filled == "value n/a"
    assert notes and "NOT_A_METRIC" in notes[0]
    assert "{{" not in filled


# ---------------------------------------------------------------------------
# Acceptance 3: synonym coverage for the fallback calibration
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    [
        "The estimated return of +4.19% is above the cash yield.",
        "The implied return 4.19% is above the cash yield.",
        "预计收益 4.19%，高于现金。",
    ],
)
def test_return_wording_variants_are_replaced_with_the_code_value(text):
    calibrated, notes = calibrate_numerical_consistency(
        text,
        reference_price=REFERENCE_PRICE,
        scenarios=_scenarios(),
        benchmark_expected_return=_benchmark(),
        output_language="en",
    )
    body = _body(calibrated)
    assert "4.17%" in body
    assert "4.19%" not in body
    assert any("4.19" in note for note in notes)


# ---------------------------------------------------------------------------
# Rework R1/R2: only the analyzed instrument's own numbers, per named benchmark
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "text, extra",
    [
        ("The expected return of SPY is 1.75%.", {}),
        ("MU's estimated return of -3.00% is worse.", {}),
        ("Micron's estimated return of -3.00% is worse.", {}),
        ("The expected return of GOOGLX is 3.00%.", {"other_tickers": ["GOOGLX"]}),
    ],
)
def test_claims_about_other_subjects_are_neither_rewritten_nor_noted(text, extra):
    out, notes = _calibrate(text, **extra)
    assert out == text
    assert notes == []


@pytest.mark.unit
def test_the_analyzed_instruments_own_claim_is_still_replaced():
    out, notes = _calibrate("NVIDIA's expected return of 4.19% is above the cash yield.")
    body = _body(out)
    assert "NVIDIA's expected return of 4.17%" in body
    assert "4.19%" not in body
    assert notes


@pytest.mark.unit
def test_a_chinese_sentence_only_fixes_the_analyzed_instrument():
    out, notes = _calibrate("MU 的预期收益为 -3.00%，NVDA 预期收益 4.19%。", lang="zh-CN")
    body = _body(out)
    assert "-3.00%" in body
    assert "NVDA 预期收益 4.17%" in body
    assert "4.19%" not in body
    assert notes


@pytest.mark.unit
def test_excess_uses_the_benchmark_named_in_the_clause():
    out, _ = _calibrate("Excess return versus SPY is 2.44 percentage points.")
    body = _body(out)
    assert "2.42 pp" in body
    assert "3.21" not in body


@pytest.mark.unit
def test_chinese_excess_uses_the_benchmark_named_in_the_clause():
    out, _ = _calibrate("相对 SPY 的超额收益约 2.44 个百分点。", lang="zh-CN")
    body = _body(out)
    assert "2.42 个百分点" in body
    assert "3.21" not in body


def test_cash_excess_across_comma_does_not_change_position_weights():
    prose = (
        "预期收益高于现金和 QQQ，建议分两批建立 3.4% 仓位。"
        "相对 DTB3 同期现金收益 0.96%，预期超额为 3.21 个百分点；"
        "相对核心基准 QQQ 的收益为 2.47%。无法计算相对 SPY 的超额。组合已有 9.87% 的 SPY。"
    )
    calibrated, _ = calibrate_numerical_consistency(
        prose, reference_price=REFERENCE_PRICE, scenarios=_scenarios(),
        benchmark_expected_return=_benchmark(ticker="QQQ", expected_return=.0247),
        output_language="zh-CN",
    )
    assert _body(calibrated).strip() == prose


def test_historical_paired_excess_is_distinct_from_projected_excess():
    prose = (
        "同日配对的 23 次历史信号中，GOOGL 有 61% 跑赢 QQQ，平均超额为 2.96 个百分点。"
        "本次情景相对 QQQ 的预期超额收益为 1.80 个百分点。"
        "The historical excess return versus QQQ was 2.96 percentage points."
    )
    calibrated, _ = calibrate_numerical_consistency(
        prose, reference_price=REFERENCE_PRICE, scenarios=_scenarios(),
        benchmark_expected_return=_benchmark(ticker="QQQ", expected_return=.0247, risk_free_rate={}),
        output_language="zh-CN",
    )
    body = _body(calibrated)
    assert "平均超额为 2.96 个百分点" in body
    assert "预期超额收益为 1.70 个百分点" in body
    assert "historical excess return versus QQQ was 2.96 percentage points" in body


@pytest.mark.unit
def test_the_spy_estimate_after_an_excess_claim_is_left_alone():
    out, _ = _calibrate(
        "相对 SPY 的超额收益约 2.44 个百分点；相对 SPY 情景估计 +1.75%。", lang="zh-CN"
    )
    body = _body(out)
    assert "相对 SPY 的超额收益约 2.42 个百分点" in body
    assert "相对 SPY 情景估计 +1.75%" in body


@pytest.mark.unit
def test_a_named_benchmark_without_a_computed_value_is_not_rewritten():
    text = "Excess return versus SPY is 2.44 percentage points."
    out, notes = calibrate_numerical_consistency(
        text,
        reference_price=REFERENCE_PRICE,
        scenarios=_scenarios(),
        benchmark_expected_return=_benchmark(alt_etf_ticker="SPY"),
        output_language="en",
        instrument_aliases=NVDA_ALIASES,
    )
    assert _body(out).strip() == text
    assert any("Cannot calibrate" in note and "SPY" in note for note in notes)


@pytest.mark.unit
@pytest.mark.parametrize("text", ["预计收益4.19%。", "预期收益为4.19%。", "隐含收益约4.19%。"])
def test_chinese_return_wording_without_a_space_is_recognised(text):
    out, _ = _calibrate(text, lang="zh-CN")
    body = _body(out)
    assert "4.17%" in body
    assert "4.19%" not in body


@pytest.mark.unit
def test_the_full_fixture_only_touches_the_analyzed_instruments_numbers():
    text = FIXTURE.read_text(encoding="utf-8")
    text += "\n相对现金超额收益约3.23个百分点；相对 SPY 情景估计 +1.75%。\n"
    out, _ = _calibrate(text)
    body = _body(out)

    assert "+1.75% SPY scenario estimate" in body
    appended = body.strip().splitlines()[-1]
    assert "相对 SPY 情景估计 +1.75%" in appended
    assert "3.23" not in appended and "3.21" in appended

    # 2.44 pp is SPY's difference; it may stay as written or become 2.42 pp,
    # but it must never be replaced by the cash excess.
    assert "by approximately 2.44 percentage points" in body or "by approximately 2.42 pp" in body
    assert "by approximately 3.21" not in body
    assert "219.80" not in body and "4.19%" not in body


# ---------------------------------------------------------------------------
# Acceptance 4: the horizon is trading sessions plus the computed end date
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_horizon_names_trading_sessions_and_the_calendar_end():
    decision = decision_for(ResearchDecisionContract, horizon_days=60)
    end = compute_trading_calendar_end("2026-10-26", 60)
    assert end == "2027-01-21"

    english = render_target_decision(decision, as_of_date="2026-10-26", output_language="en")
    assert "60 trading sessions" in english
    assert f"through {end}" in english
    assert "60 days" not in english

    chinese = render_target_decision(decision, as_of_date="2026-10-26", output_language="zh-CN")
    assert "60 个交易日" in chinese
    assert f"至 {end}" in chinese
    assert "60 days" not in chinese


# ---------------------------------------------------------------------------
# Acceptance 5: a cash primary benchmark yields one cash excess row, in pp
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_cash_excess_is_shown_once_in_percentage_points():
    benchmark = _benchmark(
        alt_etf_ticker="SPY",
        alt_etf_estimate={"ticker": "SPY", "expected_return": 0.0175},
    )
    english = render_scenarios(_Plan(_scenarios(), REFERENCE_PRICE), benchmark, "en")
    assert english.count("cash benchmark") == 1
    assert "Expected excess return vs DTB3" not in english
    assert " pp" in english

    chinese = render_scenarios(_Plan(_scenarios(), REFERENCE_PRICE), benchmark, "zh-CN")
    assert chinese.count("现金基准") == 1
    assert "个百分点" in chinese


# ---------------------------------------------------------------------------
# Acceptance 6: all three prompts carry the placeholder contract
# ---------------------------------------------------------------------------


def _capturing_llm(schema, **overrides):
    prompts = []
    result = decision_for(schema, target_type="weight", target_value=0.05, **overrides)
    structured = MagicMock()
    structured.invoke.side_effect = lambda prompt: prompts.append(prompt) or result
    llm = MagicMock()
    llm.with_structured_output.return_value = structured
    return llm, prompts


def _base_state(**overrides):
    state = {
        "company_of_interest": "ACME",
        "output_language": "en",
        "current_position_quantity": 0.0,
        "portfolio_valuation": {"instrument_price": 100.0, "total_assets": 10_000.0},
        "benchmark_estimate": _benchmark(),
    }
    state.update(overrides)
    return state


def _risk_debate_state():
    return {
        "history": "Risk debate history.",
        "recommendations": {},
        "aggressive_history": "",
        "conservative_history": "",
        "neutral_history": "",
        "current_aggressive_response": "",
        "current_conservative_response": "",
        "current_neutral_response": "",
        "count": 1,
    }


@pytest.mark.unit
def test_all_three_prompts_list_the_placeholders():
    llm, prompts = _capturing_llm(ResearchDecisionContract, rationale="r")
    create_research_manager(llm)(_base_state(
        investment_debate_state={
            "history": "Bull versus bear.",
            "bull_history": "",
            "bear_history": "",
            "current_response": "",
            "count": 1,
        },
    ))
    rm_prompt = " ".join(str(p) for p in prompts)

    llm, prompts = _capturing_llm(TraderDecisionContract, reasoning="r")
    create_trader(llm)(_base_state(
        investment_plan="Research plan.",
        market_report="",
        research_target={},
    ))
    trader_prompt = " ".join(str(p) for p in prompts)

    llm, prompts = _capturing_llm(PortfolioDecisionContract)
    create_portfolio_manager(llm)(_base_state(
        risk_debate_state=_risk_debate_state(),
        investment_plan="Research plan.",
        trader_investment_plan="Trader plan.",
    ))
    pm_prompt = " ".join(str(p) for p in prompts)

    for role, prompt in (("research manager", rm_prompt), ("trader", trader_prompt), ("portfolio manager", pm_prompt)):
        assert prompt, role
        for name in PLACEHOLDER_NAMES:
            assert "{{" + name + "}}" in prompt, f"{role} is missing {name}"
        assert "never calculate" in prompt, role


# ---------------------------------------------------------------------------
# Integration: a research manager's prose leaves no {{ behind
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_research_manager_prose_fills_placeholders_and_explains_misses():
    scenarios = [s.model_dump() for s in _scenarios()]
    scenarios[0]["assumptions"] = "Bull case lands near {{WEIGHTED_PRICE}}."
    llm, _ = _capturing_llm(
        ResearchDecisionContract,
        rationale=(
            "Weighted price {{WEIGHTED_PRICE}}; expected {{EXPECTED_RETURN}}; "
            "excess over cash {{EXCESS_VS_CASH}}."
        ),
        strategic_actions="Act on {{EXCESS_VS_BENCHMARK}}.",
        one_line_reason="Hold near {{WEIGHTED_PRICE}}.",
        change_conditions=["Price closes above {{WEIGHTED_PRICE}}."],
        scenarios=scenarios,
        reference_price=REFERENCE_PRICE,
    )
    state = _base_state(
        investment_debate_state={
            "history": "Bull versus bear.",
            "bull_history": "",
            "bear_history": "",
            "current_response": "",
            "count": 1,
        },
        benchmark_estimate=_benchmark(ticker="QQQ", expected_return=0.01, risk_free_rate={}),
    )
    plan = create_research_manager(llm)(state)["investment_plan"]

    assert "{{" not in plan
    assert "Weighted price $219.75" in plan
    assert "expected 4.17%" in plan
    assert "excess over cash n/a" in plan
    assert "cash benchmark return is unavailable" in plan
    assert "Price closes above $219.75" in plan
    assert "Bull case lands near $219.75" in plan
    assert "$219.75" in plan.split("**Scenario Analysis**")[1]


@pytest.mark.unit
def test_trader_fills_placeholders_from_the_research_target():
    llm, _ = _capturing_llm(TraderDecisionContract, reasoning="Expected {{EXPECTED_RETURN}}.")
    state = _base_state(
        investment_plan="Research plan.",
        market_report="",
        research_target={
            "scenarios": [s.model_dump() for s in _scenarios()],
            "reference_price": REFERENCE_PRICE,
        },
    )
    plan = create_trader(llm)(state)["trader_investment_plan"]
    assert "{{" not in plan
    assert "Expected 4.17%." in plan


@pytest.mark.unit
def test_portfolio_manager_output_never_leaks_placeholders():
    llm, _ = _capturing_llm(
        PortfolioDecisionContract,
        executive_summary="Enter near {{WEIGHTED_PRICE}}.",
        investment_thesis="Excess over cash {{EXCESS_VS_CASH}}.",
        scenarios=[s.model_dump() for s in _scenarios()],
        reference_price=REFERENCE_PRICE,
    )
    state = _base_state(
        risk_debate_state=_risk_debate_state(),
        investment_plan="Research plan.",
        trader_investment_plan="Trader plan.",
        benchmark_estimate=_benchmark(),
    )
    result = create_portfolio_manager(llm)(state)["final_trade_decision"]
    assert "{{" not in result
    assert "Enter near $219.75" in result
    assert "Excess over cash 3.21 pp" in result
    assert "$219.75" in result.split("**Scenario Analysis**")[1]


@pytest.mark.unit
def test_the_shared_instruction_names_every_placeholder():
    text = metric_placeholder_instructions()
    for name in PLACEHOLDER_NAMES:
        assert "{{" + name + "}}" in text
    assert "禁止你自行计算" in text
    assert "never calculate" in text
