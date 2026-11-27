"""Guards against hard-coded market data and invented provenance in production code."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from langchain_core.messages import HumanMessage

ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_LITERALS = (
    "NVIDIA Investor Relations",
    "Apple Investor Relations",
    "MacRumors",
    "Ternus",
    "_BUILTIN_FRED_FALLBACK",
    "1117 亿",
    "47.20%",
    "9%–11%",
)


def _load_scanner():
    path = ROOT / "ai_tasks" / "tools" / "scan_hardcoded.py"
    spec = importlib.util.spec_from_file_location("scan_hardcoded", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_tradingagents_has_no_unallowlisted_hardcoded_market_data():
    """Everything the strict scanner still flags is structural and justified in the allowlist."""
    scanner = _load_scanner()
    exit_code = scanner.main([
        "--root", str(ROOT),
        "--package", "tradingagents",
        "--strict",
        "--allowlist", str(ROOT / "ai_tasks" / "tools" / "allowlist_strict.txt"),
        "--summary",
    ])
    assert exit_code == 0


def test_forbidden_source_and_figure_literals_are_gone():
    offenders = []
    for path in (ROOT / "tradingagents").rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8")
        for literal in FORBIDDEN_LITERALS:
            if literal in text:
                offenders.append(f"{path.relative_to(ROOT)}: {literal}")
    assert offenders == []


def test_fundamentals_prompt_has_no_example_financial_figures(monkeypatch):
    """The prompt may name guidance categories, but not concrete example numbers."""
    from tradingagents.agents.analysts import fundamentals_analyst

    captured = {}

    def fake_take_turn(prompt, llm, tools, messages):
        captured["text"] = "\n".join(
            str(message.content) for message in prompt.format_messages(messages=[])
        )
        return HumanMessage(content="done"), "report"

    monkeypatch.setattr(fundamentals_analyst, "take_turn", fake_take_turn)
    monkeypatch.setattr(fundamentals_analyst, "get_config", lambda: {
        "metric_reconciliation_enabled": False,
        "sec_earnings_release_enabled": False,
    })

    node = fundamentals_analyst.create_fundamentals_analyst(llm=None)
    node({
        "trade_date": "2026-10-21",
        "company_of_interest": "ACME",
        "asset_type": "stock",
        "instrument_context": "Company: ACME",
        "output_language": "en",
        "messages": [],
    })

    prompt_text = captured["text"]
    assert "9%–11%" not in prompt_text
    assert "47%–48%" not in prompt_text
    assert "Greater China" not in prompt_text
    assert "Services" not in prompt_text
    assert "gross margin trends" in prompt_text
