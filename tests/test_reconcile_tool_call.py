from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from tradingagents.agents.tools import reconcile_fundamental_metrics


def test_reconcile_tool_call_accepts_nested_observation_objects():
    class State(MessagesState):
        trade_date: str

    graph = StateGraph(State)

    def model_turn(state):
        wire = reconcile_fundamental_metrics.tool_call_schema.model_json_schema()
        assert "$defs" in wire and "MetricObservation" in wire["$defs"]
        assert wire["$defs"]["MetricObservation"]["properties"]["value"]["type"] == "number"
        return {
            "messages": [
                AIMessage(
                    "",
                    tool_calls=[
                        {
                            "name": reconcile_fundamental_metrics.name,
                            "args": {"left": left, "right": right, "adjustments": [-10]},
                            "id": "call-1",
                        }
                    ],
                )
            ]
        }

    graph.add_node("model", model_turn)
    graph.add_node("tool", ToolNode([reconcile_fundamental_metrics]))
    graph.add_edge(START, "model")
    graph.add_edge("model", "tool")
    graph.add_edge("tool", END)
    left = {
        "name": "Capital expenditure",
        "value": 110,
        "source": "8-K",
        "period_type": "FY",
        "definition": "gross capex",
        "published_at": "2026-01-01",
    }
    right = {
        "name": "Capital expenditure",
        "value": 100,
        "source": "8-K",
        "period_type": "FY",
        "definition": "net capex",
        "published_at": "2026-01-01",
    }
    result = graph.compile().invoke(
        {
            "trade_date": "2026-10-19",
            "messages": [],
        }
    )
    assert '"grade": "A"' in result["messages"][-1].content
