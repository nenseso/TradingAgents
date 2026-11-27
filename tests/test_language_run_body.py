import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from tradingagents.agents.analysts import fundamentals_analyst, market_analyst, news_analyst
from tradingagents.agents.context import get_instrument_context_from_state
from tradingagents.dataflows.config import run_config


class ChineseReportModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "offline-chinese-body-test"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        system = str(messages[0].content)
        assert "zh-CN" in system and "entire response" in system
        assert "valuation marker" not in system
        assert '<untrusted_data label="instrument_and_run_context">\nvaluation marker\n</untrusted_data>' in messages[1].content
        return ChatResult(
            generations=[
                ChatGeneration(message=AIMessage("分析结论：经营趋势稳健，证据不足时降低置信度。"))
            ]
        )


@pytest.mark.parametrize(
    "factory,key",
    [
        (market_analyst.create_market_analyst, "market_report"),
        (news_analyst.create_news_analyst, "news_report"),
        (fundamentals_analyst.create_fundamentals_analyst, "fundamentals_report"),
    ],
)
def test_analyst_receives_run_language_and_emits_chinese_body(factory, key):
    with run_config({"output_language": "English", "sec_earnings_release_enabled": False}):
        state = {
            "company_of_interest": "ABC",
            "trade_date": "2025-01-02",
            "messages": [],
            "output_language": "zh-CN",
            "run_context": "valuation marker",
        }
        result = factory(ChineseReportModel())(state)
    assert "分析结论" in result[key] and "降低置信度" in result[key]


def test_shared_valuation_reaches_research_as_well_as_execution_agents():
    state = {
        "company_of_interest": "ABC",
        "instrument_context": "identity",
        "run_context": "valuation marker",
    }
    assert "valuation marker" in get_instrument_context_from_state(state)


def test_sentiment_report_body_uses_run_language_not_global_default(monkeypatch):
    from langchain_core.runnables import RunnableLambda

    from tradingagents.agents.analysts import sentiment_analyst as sentiment
    from tradingagents.agents.schemas import SentimentReport

    class Model(ChineseReportModel):
        def with_structured_output(self, schema, **kwargs):
            def invoke(messages):
                assert "zh-CN" in str(messages[0].content)
                return SentimentReport(
                    overall_band="Neutral",
                    overall_score=5,
                    confidence="low",
                    narrative="社交样本不足，不能单独确定方向。",
                )

            return RunnableLambda(invoke)

    monkeypatch.setattr(sentiment.get_news, "func", lambda *a, **k: "新闻摘要")
    monkeypatch.setattr(
        sentiment, "fetch_stocktwits_messages", lambda *a, **k: "baseline unavailable"
    )
    monkeypatch.setattr(sentiment, "fetch_reddit_posts", lambda *a, **k: "no posts")
    with run_config({"output_language": "English", "news_coverage_enabled": False}):
        result = sentiment.create_sentiment_analyst(Model())(
            {
                "company_of_interest": "ABC",
                "trade_date": "2025-01-02",
                "messages": [],
                "output_language": "zh-CN",
                "run_context": "valuation marker",
            }
        )
    assert "不能单独确定方向" in result["sentiment_report"]
