"""Unit tests for structured output fallback degradation chain (P0 requirements)."""

from unittest.mock import MagicMock

import pytest

from tradingagents.agents.decision_contract import (
    failed_final,
)
from tradingagents.agents.managers.research_manager import create_research_manager
from tradingagents.agents.schemas import (
    ResearchDecisionContract,
)
from tradingagents.agents.structured import (
    invoke_required_structured,
)
from tradingagents.agents.trader.trader import create_trader
from tradingagents.track_record import evaluate


@pytest.mark.unit
class TestStructuredDegradationChain:
    def test_tier1_success(self):
        """Tier 1: primary bound model succeeds immediately."""
        bound = MagicMock()
        bound.invoke.return_value = ResearchDecisionContract(
            rating="Buy",
            target_type="weight",
            target_value=0.08,
            horizon_days=60,
            one_line_reason="Conviction buy.",
        )
        res = invoke_required_structured(
            bound,
            [{"role": "user", "content": "hi"}],
            agent_name="Research Manager",
            validate=lambda x: None,
            schema=ResearchDecisionContract,
        )
        assert res.rating.value == "Buy"
        assert res.target_value == 0.08

    def test_tier4_code_block_json_extraction(self):
        """When bound model fails, Tier 4 extracts JSON code block from markdown response."""
        bound = MagicMock()
        bound.invoke.side_effect = Exception("Tool call failed")

        base_llm = MagicMock()
        base_llm.with_structured_output.side_effect = Exception("Schema unsupported")
        # Tier 4 response: free text with a markdown JSON block
        markdown_response = MagicMock()
        markdown_response.content = """Here is my complete research summary:
We are bullish on the company due to HBM demand.

```json
{
  "rating": "Overweight",
  "target_type": "weight",
  "target_value": 0.06,
  "horizon_days": 60,
  "one_line_reason": "HBM market share expansion."
}
```
Thank you."""
        base_llm.invoke.return_value = markdown_response

        res = invoke_required_structured(
            bound,
            [{"role": "user", "content": "hi"}],
            agent_name="Research Manager",
            validate=lambda x: None,
            schema=ResearchDecisionContract,
            base_llm=base_llm,
        )
        assert res.rating.value == "Overweight"
        assert res.target_value == 0.06

    def test_tier4_retry_reads_json_from_the_plain_model_message(self):
        """The Tier 4 retry goes to the unbound model, which answers with a message, not a parsed object."""
        from langchain_core.messages import AIMessage

        bound = MagicMock()
        bound.invoke.side_effect = Exception("Tool call failed")
        base_llm = MagicMock()
        base_llm.with_structured_output.side_effect = Exception("Schema unsupported")
        base_llm.invoke.side_effect = [
            AIMessage(content="Prose only."),  # Tier 3 direct json prompt
            AIMessage(content="Still prose."),  # Tier 4 code-block prompt
            AIMessage(content='{"rating": "Hold", "target_type": "weight", "target_value": 0.05, '
                              '"horizon_days": 60, "one_line_reason": "Range-bound."}'),
        ]

        res = invoke_required_structured(
            bound,
            [{"role": "user", "content": "hi"}],
            agent_name="Research Manager",
            validate=lambda x: None,
            schema=ResearchDecisionContract,
            base_llm=base_llm,
        )
        assert res.rating.value == "Hold"
        assert getattr(res, "_extracted_from_text", True) is False

    def test_validation_retry_with_feedback(self):
        """When validation fails, system retries with error feedback."""
        bound = MagicMock()
        # First call returns invalid horizon_days
        invalid_obj = ResearchDecisionContract(
            rating="Buy",
            target_type="weight",
            target_value=0.08,
            horizon_days=30,  # Expected 60
            one_line_reason="Fast trade",
        )
        valid_obj = ResearchDecisionContract(
            rating="Buy",
            target_type="weight",
            target_value=0.08,
            horizon_days=60,
            one_line_reason="Corrected trade",
        )
        bound.invoke.side_effect = [invalid_obj, valid_obj]

        def validator(obj):
            if obj.horizon_days != 60:
                raise ValueError("horizon_days must equal 60")

        res = invoke_required_structured(
            bound,
            [{"role": "user", "content": "hi"}],
            agent_name="Research Manager",
            validate=validator,
            schema=ResearchDecisionContract,
        )
        assert res.horizon_days == 60
        assert res.one_line_reason == "Corrected trade"
        assert bound.invoke.call_count == 2

    def test_tier5_quick_llm_text_extraction(self):
        """When all structured tiers fail, quick_llm extracts structured data from text."""
        bound = MagicMock()
        bound.invoke.side_effect = Exception("All tool calls failed")

        base_llm = MagicMock()
        base_llm.with_structured_output.side_effect = Exception("Structured mode failed")
        base_llm.invoke.return_value = MagicMock(content="We recommend Buy, allocation 8%, horizon 60 days, great tailwinds.")

        quick_llm = MagicMock()
        quick_llm.invoke.return_value = MagicMock(
            content='{"rating": "Buy", "target_type": "weight", "target_value": 0.08, "horizon_days": 60, "one_line_reason": "AI tailwinds"}'
        )

        res = invoke_required_structured(
            bound,
            [{"role": "user", "content": "hi"}],
            agent_name="Research Manager",
            validate=lambda x: None,
            schema=ResearchDecisionContract,
            base_llm=base_llm,
            quick_llm=quick_llm,
        )
        assert res.rating.value == "Buy"
        assert getattr(res, "_extracted_from_text", False) is True

    def test_research_manager_annotates_extracted_from_text(self):
        """Research Manager prepends *[由文本抽取]* if rescued by text extraction."""
        llm = MagicMock()
        llm.with_structured_output.side_effect = Exception("Unsupported")
        llm.invoke.return_value = MagicMock(content="Bullish debate outcome.")

        quick_llm = MagicMock()
        quick_llm.invoke.return_value = MagicMock(
            content='{"rating": "Buy", "target_type": "weight", "target_value": 0.05, "horizon_days": 60, "one_line_reason": "Robust margins"}'
        )

        rm = create_research_manager(llm, quick_llm=quick_llm)
        state = {
            "company_of_interest": "MU",
            "investment_debate_state": {"history": "Debate text..."},
        }
        res = rm(state)
        assert "*[由文本抽取]*" in res["investment_plan"]
        assert "**Rating**: Buy" in res["investment_plan"]

    def test_trader_annotates_extracted_from_text(self):
        """Trader prepends *[由文本抽取]* if rescued by text extraction."""
        llm = MagicMock()
        llm.with_structured_output.side_effect = Exception("Unsupported")
        llm.invoke.return_value = MagicMock(content="Trader recommends buying.")

        quick_llm = MagicMock()
        quick_llm.invoke.return_value = MagicMock(
            content='{"rating": "Buy", "target_type": "weight", "target_value": 0.05, "horizon_days": 60, "one_line_reason": "Trend intact", "entry_price": 90.0, "stop_loss": 82.0}'
        )

        trader = create_trader(llm, quick_llm=quick_llm)
        state = {
            "company_of_interest": "MU",
            "investment_plan": "Investment plan text",
            "market_report": "Support at 85",
            "current_position_quantity": 0,
        }
        res = trader(state)
        assert "*[由文本抽取]*" in res["trader_investment_plan"]
        assert "**Rating**: Buy" in res["trader_investment_plan"]

    def test_failed_final_contract_sets_parse_error_action(self):
        """failed_final must set action='PARSE_ERROR' and never NO_TRADE or HOLD."""
        res = failed_final({}, "LLM produced invalid JSON")
        assert res["final_rating"] == "PARSE_ERROR"
        assert res["final_order"]["action"] == "PARSE_ERROR"
        assert res["final_order"]["action"] != "NO_TRADE"
        assert res["final_order"]["action"] != "HOLD"

    def test_track_record_excludes_parse_error_from_stats(self):
        """track_record.evaluate must exclude PARSE_ERROR from evaluated statistics."""
        records = [
            {
                "run_id": "1",
                "ticker": "MU",
                "as_of_date": "2026-01-05",
                "rating": "Buy",
                "action": "BUY",
                "status": "OK",
            },
            {
                "run_id": "2",
                "ticker": "MU",
                "as_of_date": "2026-01-05",
                "rating": "PARSE_ERROR",
                "action": "PARSE_ERROR",
                "status": "PARSE_ERROR",
            },
        ]
        import pandas as pd
        def mock_fetch(ticker, start, end):
            dates = pd.date_range("2026-01-01", periods=100, freq="B")
            return pd.Series(100.0, index=dates)

        res = evaluate(records, mock_fetch, "2026-05-01")
        # PARSE_ERROR is marked not_scored in evaluated records
        pe_row = next(r for r in res["records"] if r["run_id"] == "2")
        assert pe_row["forward_returns"]["5"]["status"] == "not_scored"
        assert pe_row["forward_returns"]["5"]["reason"] == "PARSE_ERROR"
        # PARSE_ERROR is not in by_rating stats
        assert "PARSE_ERROR" not in res["by_rating"]
        assert "PARSE_ERROR" not in res["rating_distribution"]
