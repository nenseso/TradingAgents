"""Offline T18 acceptance with fictional ACME data and real SQLite checkpoints."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path
from threading import Event, Lock
from typing import TypedDict

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from typer.testing import CliRunner

import cli.main
from tests.test_cli_memory_log import _run_cli
from tradingagents import reporting
from tradingagents.agents.analysts import (
    fundamentals_analyst,
    market_analyst,
    news_analyst,
    sentiment_analyst,
)
from tradingagents.agents.state import AgentState
from tradingagents.agents.tool_audit import PrefetchAudit, merge_audit_records, sort_audit_records
from tradingagents.dataflows import event_calendar, market_breadth, news_cache
from tradingagents.dataflows.config import run_config
from tradingagents.dataflows.vendors import polymarket
from tradingagents.default_config import build_default_config
from tradingagents.graph import trading_graph
from tradingagents.graph.analyst_execution import ANALYST_NODE_SPECS, AnalystNodeSpec
from tradingagents.graph.checkpointer import (
    CheckpointLockError,
    checkpoint_step,
    clear_all_checkpoints,
    clear_checkpoint,
    get_checkpointer,
    thread_id,
)
from tradingagents.graph.propagation import Propagator
from tradingagents.graph.setup import _analyst_graph

pytestmark = pytest.mark.unit
TICKER = "ACME"
DAY = "2026-01-10"


def bare_graph(data_dir, workflow, *, audit=True, checkpoint=True):
    graph = object.__new__(trading_graph.TradingAgentsGraph)
    graph.config = {
        "data_cache_dir": str(data_dir), "max_debate_rounds": 1, "max_risk_discuss_rounds": 1,
        "checkpoint_enabled": checkpoint, "report_tool_audit_enabled": audit,
    }
    graph.debug = False
    graph.selected_analysts = ("market",)
    graph.workflow = workflow
    graph.graph = workflow.compile()
    graph.propagator = Propagator()
    graph._checkpoint_guard = Lock()
    graph._checkpointer_ctx = None
    graph._resuming = False
    graph.record_decision = lambda *a: None
    graph.create_run_state = lambda *a: {
        "company_of_interest": TICKER, "trade_date": DAY, "messages": [HumanMessage("ACME")],
    }
    return graph


def one_node(node, schema=AgentState):
    graph = StateGraph(schema)
    graph.add_node("step", node)
    graph.add_edge(START, "step")
    graph.add_edge("step", END)
    return graph


def checkpoint_rows(data_dir, tid):
    with closing(sqlite3.connect(Path(data_dir) / "checkpoints" / "ACME.db")) as conn:
        return tuple(
            conn.execute(f"SELECT count(*) FROM {table} WHERE thread_id = ?", (tid,)).fetchone()[0]
            for table in ("checkpoints", "writes")
        )


def test_t18_1_sync_is_explicit_on_invoke_and_stream(tmp_path, monkeypatch):
    from langgraph.graph.state import CompiledStateGraph

    calls = []
    orig_invoke, orig_stream = CompiledStateGraph.invoke, CompiledStateGraph.stream

    def invoke(self, state, config=None, **kwargs):
        calls.append(("invoke", kwargs.get("durability")))
        return orig_invoke(self, state, config, **kwargs)

    def stream(self, state, config=None, **kwargs):
        calls.append(("stream", kwargs.get("durability")))
        return orig_stream(self, state, config, **kwargs)

    monkeypatch.setattr(CompiledStateGraph, "invoke", invoke)
    monkeypatch.setattr(CompiledStateGraph, "stream", stream)
    graph = bare_graph(tmp_path, one_node(lambda state: {"final_rating": "Buy"}))
    graph.propagate(TICKER, DAY)
    assert calls[0] == ("invoke", "sync")

    calls.clear()
    with graph.checkpoint_scope(TICKER, DAY) as tid:
        args = {"config": {"configurable": {"thread_id": tid}}}
        list(graph.stream_run(graph.create_run_state(), **args))
    assert calls[0] == ("stream", "sync")

    calls.clear()
    plain = bare_graph(tmp_path, graph.workflow, checkpoint=False)
    list(plain.stream_run(plain.create_run_state()))
    assert calls[0] == ("stream", None)


@pytest.mark.parametrize("stage", ["before_tool_update", "after_sqlite_commit"])
def test_t18_1_real_sqlite_resume_keeps_tool_and_audit_atomic(tmp_path, stage):
    attempts = []
    interrupt = True
    observed_durable_pair = []

    @tool
    def read_fictional_prices() -> str:
        """Return a fictional result for ACME."""
        attempts.append(1)
        if interrupt and stage == "before_tool_update":
            raise RuntimeError("before tool update")
        return "Fictional bars"

    def analyst(state, config: RunnableConfig):
        messages = state["messages"]
        if not isinstance(messages[-1], ToolMessage):
            return {"messages": [AIMessage("", tool_calls=[{
                "name": read_fictional_prices.name, "id": "prices-first-round", "args": {},
            }])]}
        if interrupt and stage == "after_sqlite_commit":
            cfg = config["configurable"]
            # A fresh SQLite connection observes only committed state. Since
            # this callback is still inside the child graph, the parent has
            # not yet received its output or merged the audit channel.
            db = tmp_path / "checkpoints" / "ACME.db"
            with closing(sqlite3.connect(db)) as conn:
                saver = SqliteSaver(conn)
                ((namespace,),) = conn.execute(
                    "SELECT DISTINCT checkpoint_ns FROM checkpoints WHERE thread_id = ? AND checkpoint_ns <> ''",
                    (cfg["thread_id"],),
                ).fetchall()
                persisted_config = {"configurable": {"thread_id": cfg["thread_id"], "checkpoint_ns": namespace}}
                persisted = saver.get_tuple(persisted_config)
                parent = saver.get_tuple({"configurable": {"thread_id": cfg["thread_id"]}})
            values = persisted.checkpoint["channel_values"]
            assert values["messages"][-1].tool_call_id == "prices-first-round"
            assert [row["tool_call_id"] for row in values["tool_audit_records"]] == ["prices-first-round"]
            assert not parent.checkpoint["channel_values"].get("tool_audit_records")
            observed_durable_pair.append(True)
            raise RuntimeError("after confirmed SQLite commit")
        return {"messages": [AIMessage("Market report")], "market_report": "Market report"}

    spec = AnalystNodeSpec("market", "Market Analyst", "market_report", (read_fictional_prices,))
    graph = bare_graph(tmp_path, one_node(_analyst_graph(spec, analyst, 3, audit_enabled=True)))
    with pytest.raises(RuntimeError, match="before tool update|after confirmed SQLite commit"):
        graph.propagate(TICKER, DAY)

    tid = thread_id(TICKER, DAY, graph._run_signature("stock"))
    db = tmp_path / "checkpoints" / "ACME.db"
    with closing(sqlite3.connect(db)) as conn:
        saver = SqliteSaver(conn)
        writes = conn.execute(
            "SELECT type, value FROM writes WHERE thread_id = ? AND channel = ?",
            (tid, "tool_audit_records"),
        ).fetchall()
        committed = [rows for blob in writes if (rows := saver.serde.loads_typed(blob))]
    if stage == "before_tool_update":
        assert committed == []
        with get_checkpointer(tmp_path, TICKER) as saver:
            for saved in saver.list(None):
                values = saved.checkpoint["channel_values"]
                assert not values.get("tool_audit_records")
                assert not any(isinstance(message, ToolMessage) for message in values.get("messages", []))
    else:
        assert observed_durable_pair == [True]
        assert [[row["tool_call_id"] for row in batch] for batch in committed] == [["prices-first-round"]]

    interrupt = False
    graph.create_run_state = lambda *a: pytest.fail("a resume must use its saved inputs")
    state, _ = graph.propagate(TICKER, DAY)
    assert state["market_report"] == "Market report"
    assert [row["tool_call_id"] for row in state["tool_audit_records"]] == ["prices-first-round"]
    assert len(attempts) == (2 if stage == "before_tool_update" else 1)
    assert checkpoint_rows(tmp_path, tid) == (0, 0)


def test_t18_1_parallel_appendix_is_sorted_and_stream_uses_parent_records(tmp_path):
    completed, released = [], Event()

    def analyst(key):
        spec = ANALYST_NODE_SPECS[key]

        def fetch(state):
            if key == "market":
                assert released.wait(5)
            audit = PrefetchAudit(spec.agent_node, key, True)
            audit.add("fictional", {}, "Acquired fictional data")
            completed.append(key)
            if key == "news":
                released.set()
            return audit.finish({"messages": [AIMessage(key)], spec.report_key: key})

        return _analyst_graph(AnalystNodeSpec(key, spec.agent_node, spec.report_key), fetch, 3,
                              audit_enabled=True)

    workflow = StateGraph(AgentState)
    for key in ("market", "news"):
        workflow.add_node(key, analyst(key))
        workflow.add_edge(START, key)
        workflow.add_edge(key, END)
    graph = bare_graph(tmp_path, workflow)
    with graph.checkpoint_scope(TICKER, DAY) as tid:
        chunks = list(graph.stream_run(
            graph.create_run_state(), config={"configurable": {"thread_id": tid}},
        ))
    assert completed == ["news", "market"]
    deltas = [state["tool_audit_records"] for _, state in chunks if state and state.get("tool_audit_records")]
    assert len(deltas) == 1 and len(deltas[0]) == 2
    appendix = reporting.render_tool_audit_appendix(deltas[0])
    assert appendix.index("Market Analyst") < appendix.index("News Analyst")
    assert appendix == reporting.render_tool_audit_appendix(list(reversed(deltas[0])))


def test_t18_2_previous_sqlite_signature_and_checkpoint_still_resume(tmp_path):
    # Equivalent to the prior root and node before the audit reducer existed.
    class PreviousState(MessagesState):
        company_of_interest: str
        trade_date: str
        market_report: str

    class PreviousReport(TypedDict):
        market_report: str

    tool_attempts = []

    @tool
    def old_prices() -> str:
        """Return a fictional old ACME response."""
        tool_attempts.append(1)
        return "ACME fixture prices"

    def step(state):
        messages = state["messages"]
        if isinstance(messages[-1], ToolMessage):
            return {"messages": [AIMessage("done")], "market_report": f"Reached step with {messages[0].content}"}
        return {"messages": [AIMessage("", tool_calls=[{"id": "old-call", "args": {}, "name": "old_prices"}])]}

    previous_child = StateGraph(PreviousState, output_schema=PreviousReport)
    previous_child.add_node("agent", step)
    previous_child.add_node("tools", ToolNode([old_prices]))
    previous_child.add_edge(START, "agent")
    previous_child.add_conditional_edges("agent", lambda state: "tools" if state["messages"][-1].tool_calls else END)
    previous_child.add_edge("tools", "agent")

    previous_config = {"max_debate_rounds": 1, "max_risk_discuss_rounds": 1}
    digest = hashlib.sha256(json.dumps(previous_config, sort_keys=True).encode()).hexdigest()[:12]
    previous = (
        "analysts=market|debate=1|risk=1|asset=stock|portfolio=none|analysts=parallel|"
        f"memory=parallel|decisions=strict-target-v2|prompt_boundary=v1|price_cutoff=v1|settings={digest}"
    )
    legacy_tid = hashlib.sha256(f"{TICKER}:{DAY}:{previous}".encode()).hexdigest()[:16]
    with get_checkpointer(tmp_path, TICKER) as saver:
        prior = previous_child.compile(interrupt_after=["tools"])
        one_node(prior, PreviousState).compile(checkpointer=saver).invoke(
            {"messages": [HumanMessage("prior saved ACME")], "company_of_interest": TICKER, "trade_date": DAY},
            {"configurable": {"thread_id": legacy_tid}}, durability="sync",
        )
    assert checkpoint_step(tmp_path, TICKER, DAY, previous) is not None
    assert tool_attempts == [1]

    spec = AnalystNodeSpec("market", "Market Analyst", "market_report", (old_prices,))
    new = bare_graph(tmp_path, one_node(_analyst_graph(spec, step, 3, audit_enabled=True)))
    assert "|price_cutoff=v1|audit=v1|settings=" in new._run_signature("stock")
    with new.checkpoint_scope(TICKER, DAY) as tid:
        assert tid != legacy_tid and not new.resuming
    fresh, _ = new.propagate(TICKER, DAY)
    assert fresh["market_report"] == "Reached step with ACME"
    assert tool_attempts == [1, 1]

    compatible = bare_graph(tmp_path, one_node(_analyst_graph(spec, step, 3)), audit=False)
    assert compatible._run_signature("stock") == previous
    assert thread_id(TICKER, DAY, compatible._run_signature("stock")) == legacy_tid
    compatible.create_run_state = lambda *a: pytest.fail("old checkpoint was not resumed")
    resumed, _ = compatible.propagate(TICKER, DAY)
    assert resumed["market_report"] == "Reached step with prior saved ACME"
    assert tool_attempts == [1, 1]
    assert not resumed.get("tool_audit_records")


def test_t18_2_env_switch_is_strict(monkeypatch):
    name = "TRADINGAGENTS_REPORT_TOOL_AUDIT_ENABLED"
    monkeypatch.delenv(name, raising=False)
    assert build_default_config()["report_tool_audit_enabled"] is False
    for raw, expected in (("YES", True), ("false", False)):
        monkeypatch.setenv(name, raw)
        assert build_default_config()["report_tool_audit_enabled"] is expected
    monkeypatch.setenv(name, "maybe")
    with pytest.raises(ValueError, match=name):
        build_default_config()


def test_t18_3_contention_rejects_only_the_same_thread_and_blocks_cli_clear(tmp_path, monkeypatch):
    graph = bare_graph(tmp_path, one_node(lambda state: {"final_rating": "Buy"}))
    alternate = bare_graph(tmp_path, graph.workflow)
    different_signature = bare_graph(tmp_path, graph.workflow, audit=False)
    signature = graph._run_signature("stock")
    with graph.checkpoint_scope(TICKER, DAY) as tid:
        assert graph.graph.invoke(graph.create_run_state(), {"configurable": {"thread_id": tid}},
                                  durability="sync")["final_rating"] == "Buy"
        db = tmp_path / "checkpoints" / "ACME.db"
        sidecars = [db, db.with_name("ACME.db-wal"), db.with_name("ACME.db-shm")]
        assert all(path.exists() for path in sidecars)
        # The subprocess uses the same on-disk lock namespace.
        probe = subprocess.run(
            [sys.executable, "-B", "-c", """
import sys
from tradingagents.graph.checkpointer import CheckpointLockError, checkpoint_run_lock
try:
    with checkpoint_run_lock(sys.argv[1], "ACME", sys.argv[2]):
        print("acquired")
except CheckpointLockError:
    print("busy")
""", str(tmp_path), tid],
            capture_output=True, text=True, timeout=10, check=True,
        )
        assert probe.stdout.strip() == "busy"
        with pytest.raises(CheckpointLockError):
            alternate.begin_checkpoint(TICKER, DAY)
        with pytest.raises(CheckpointLockError):
            clear_checkpoint(tmp_path, TICKER, DAY, signature)
        with (
            alternate.checkpoint_scope(TICKER, "2026-01-09") as other_tid,
            different_signature.checkpoint_scope(TICKER, DAY) as other_signature_tid,
        ):
            assert len({tid, other_tid, other_signature_tid}) == 3
        assert clear_all_checkpoints(tmp_path) == 0
        assert all(path.exists() for path in sidecars)
        monkeypatch.setitem(cli.main.DEFAULT_CONFIG, "data_cache_dir", str(tmp_path))
        monkeypatch.setattr(cli.main, "run_analysis", lambda **kw: None)
        monkeypatch.setattr("tradingagents.dataflows.reference_price.market_session_state", lambda: {"is_open": False})
        cli_result = CliRunner().invoke(cli.main.app, ["--clear-checkpoints", "--ticker", TICKER])
        assert cli_result.exit_code == 0, cli_result.output
        assert "Skipped active checkpoint(s): ACME" in cli_result.output
        assert all(path.exists() for path in sidecars)
        assert checkpoint_step(tmp_path, TICKER, DAY, signature) is not None
    assert clear_all_checkpoints(tmp_path) == 1
    assert list((tmp_path / "checkpoints").iterdir()) == []
    assert (tmp_path / "checkpoint_locks" / "ACME.db.lock").exists()


def test_t18_3_setup_failure_releases_both_locks_and_sqlite(tmp_path, monkeypatch):
    graph = bare_graph(tmp_path, one_node(lambda state: {}))
    compile_graph = graph.workflow.compile

    def fail_compile(**kwargs):
        raise ValueError("fictional compile failure")

    monkeypatch.setattr(graph.workflow, "compile", fail_compile)
    with pytest.raises(ValueError, match="fictional compile failure"):
        graph.begin_checkpoint(TICKER, DAY)
    assert clear_all_checkpoints(tmp_path) == 1
    monkeypatch.setattr(graph.workflow, "compile", compile_graph)
    with graph.checkpoint_scope(TICKER, DAY):
        assert not graph.resuming


def test_t18_3_sqlite_wal_startup_retries_a_transient_busy_response(tmp_path, monkeypatch):
    original = SqliteSaver.setup
    calls = []

    def setup(saver):
        calls.append(saver)
        if len(calls) == 1:
            exc = sqlite3.OperationalError("database is locked")
            exc.sqlite_errorcode = sqlite3.SQLITE_BUSY
            raise exc
        return original(saver)

    monkeypatch.setattr(SqliteSaver, "setup", setup)
    with get_checkpointer(tmp_path, TICKER) as saver:
        assert saver.is_setup and calls == [saver, saver]


@pytest.mark.parametrize("entry", ["cli", "propagate"])
def test_t18_3_success_clears_the_held_sqlite_thread_before_the_next_run(tmp_path, monkeypatch, entry):
    fresh, counts = [], []
    cache = tmp_path / "cache"

    def step(state):
        return {"market_report": "ACME market report", "final_rating": "Buy", "final_trade_decision": "Rating: Buy"}

    graph = bare_graph(cache, one_node(step))

    original_create = graph.create_run_state

    def initial(*args):
        fresh.append(graph.resuming)
        return original_create(*args)

    def record(*args):
        counts.append(checkpoint_rows(cache, tid))

    graph.create_run_state = initial
    graph.record_decision = record
    tid = thread_id(TICKER, DAY, graph._run_signature("stock"))
    for _ in range(2):
        if entry == "cli":
            _run_cli(monkeypatch, tmp_path, graph, ticker=TICKER)
        else:
            graph.propagate(TICKER, DAY)
        assert checkpoint_rows(cache, tid) == (0, 0)
    assert fresh == [False, False]
    assert all(checkpoints > 0 and writes > 0 for checkpoints, writes in counts)


@pytest.fixture
def prefetch_feeds(monkeypatch):
    for module in (market_analyst, news_analyst, fundamentals_analyst):
        monkeypatch.setattr(module, "take_turn", lambda *a: (AIMessage("Fictional ACME report"), "Fictional ACME report"))
    monkeypatch.setattr(sentiment_analyst, "invoke_structured_or_freetext", lambda *a: "Fictional ACME sentiment")
    monkeypatch.setattr(sentiment_analyst, "jev_screen", lambda *a: None)
    monkeypatch.setattr(sentiment_analyst, "is_etf_instrument", lambda *a, **k: False)
    monkeypatch.setattr(sentiment_analyst, "get_latest_earnings_release_date", lambda *a: None)
    return {"company_of_interest": TICKER, "trade_date": DAY, "asset_type": "stock",
            "messages": [HumanMessage("Fictional ACME analysis")]}


def audit_by_id(update):
    return {row["tool_call_id"]: row for row in update["tool_audit_records"]}


@pytest.mark.parametrize("analyst_key", ["news", "social"])
@pytest.mark.parametrize("origin", ["fetched", "cache_hit", "state_reused"])
def test_t18_4_prefetch_news_provenance(monkeypatch, prefetch_feeds, analyst_key, origin):
    calls = []
    meta = {"is_cached": origin == "cache_hit", "source": "cache" if origin == "cache_hit" else "live"}

    def fetch(*args, **kwargs):
        calls.append(args)
        return "Fictional ACME story", meta

    monkeypatch.setattr(news_cache, "get_or_cache_news", fetch)
    state = prefetch_feeds
    if origin == "state_reused":
        state.update(shared_news="Fictional prior ACME story", news_cache_metadata=meta)
    if analyst_key == "social":
        factory = sentiment_analyst.create_sentiment_analyst
        monkeypatch.setattr(sentiment_analyst, "fetch_stocktwits_messages", lambda *a, **k: "<stocktwits unavailable: test>")
        monkeypatch.setattr(sentiment_analyst, "fetch_reddit_posts", lambda *a, **k: "Reddit source: official test fixture.\nFictional post")
    else:
        factory = news_analyst.create_news_analyst
        if origin == "fetched":
            monkeypatch.setattr(sentiment_analyst, "get_latest_earnings_release_date", lambda *a: "2026-01-09")
    if origin == "state_reused":
        state["event_calendar"] = "Fictional event already in state"
    fetch_calendar = []
    monkeypatch.setattr(event_calendar, "get_event_calendar",
                        lambda *a: fetch_calendar.append(a) or "Fictional event calendar" if origin == "fetched" else None)
    result = factory(object(), audit_enabled=True)(state)
    audit = audit_by_id(result)

    news = audit["prefetch:shared_news"]
    assert news["status"] == "ok" and news["origin"] == origin and news["source"] == "unknown"
    assert len(calls) == (0 if origin == "state_reused" else 1)
    date = audit["prefetch:latest_earnings_date"]
    assert date["origin"] == "fetched"
    assert date["status"] == ("ok" if origin == "fetched" and analyst_key == "news" else "unavailable")
    if analyst_key == "news":
        assert set(audit) == {"prefetch:shared_news", "prefetch:latest_earnings_date"}
    else:
        assert set(audit) == {"prefetch:shared_news", "prefetch:stocktwits", "prefetch:reddit",
                              "prefetch:latest_earnings_date", "prefetch:event_calendar"}
        assert audit["prefetch:stocktwits"]["status"] == "unavailable"
        assert audit["prefetch:stocktwits"]["source"] == "unknown"
        assert audit["prefetch:reddit"]["source"] == "official test fixture."
        calendar = audit["prefetch:event_calendar"]
        assert calendar["origin"] == ("state_reused" if origin == "state_reused" else "fetched")
        assert calendar["status"] == ("unavailable" if origin == "cache_hit" else "ok")
        assert len(fetch_calendar) == int(origin == "fetched")
    assert all(row["analyst_key"] == analyst_key and row["round_idx"] == 0 for row in audit.values())


def test_t18_4_fundamentals_prefetch_occurs_once_and_etf_skips_it(monkeypatch, prefetch_feeds):
    calls = []

    def release(*args):
        calls.append(args)
        return "Fictional filing\n- Source: https://filing.example/fictional-acme\nContent"

    monkeypatch.setattr(fundamentals_analyst.get_latest_earnings_release, "func", release)
    analyst = fundamentals_analyst.create_fundamentals_analyst(object(), audit_enabled=True)
    with run_config({"sec_earnings_release_enabled": True}):
        initial = analyst(prefetch_feeds)
        continued = analyst({**prefetch_feeds, "messages": initial["messages"]})
        etf = analyst({**prefetch_feeds, "asset_type": "etf"})
    record = audit_by_id(initial)["prefetch:earnings_release"]
    assert record["status"] == "ok" and record["origin"] == "fetched"
    assert record["source"] == "https://filing.example/fictional-acme"
    assert calls == [(TICKER, DAY, DAY)]
    assert "tool_audit_records" not in continued and "tool_audit_records" not in etf


def test_t18_4_market_breadth_and_sentiment_etf_polls(monkeypatch, prefetch_feeds):
    state = {**prefetch_feeds, "asset_type": "etf", "shared_news": "Fictional story", "event_calendar": "Fictional event"}
    breadth_calls, markets = [], []

    def breadth(*args):
        breadth_calls.append(args)
        return {"source": "ACME fictional close feed", "eq_ticker": "ACME-EQ", "cap_ticker": TICKER,
                "data_date": DAY, "as_of_date": DAY, "cache_key": "fictional-cache"}

    monkeypatch.setattr(market_breadth, "get_market_breadth", breadth)
    monkeypatch.setattr(market_breadth, "render_market_breadth", lambda data: "Fictional breadth")
    result = market_analyst.create_market_analyst(object(), audit_enabled=True)(state)
    assert breadth_calls == [(TICKER, DAY)]
    assert "Breadth data provenance" in result["market_report"]
    data = audit_by_id(result)["prefetch:market_breadth"]
    assert (data["origin"], data["status"], data["source"]) == ("fetched", "ok", "ACME fictional close feed")
    monkeypatch.setattr(market_breadth, "get_market_breadth", lambda *a: None)
    missing = market_analyst.create_market_analyst(object(), audit_enabled=True)(state)
    assert audit_by_id(missing)["prefetch:market_breadth"]["status"] == "unavailable"

    def prediction(topic, **kwargs):
        markets.append(topic)
        if len(markets) == 1:
            return "Fictional Polymarket data"
        raise RuntimeError("fictional unavailability")

    monkeypatch.setattr(sentiment_analyst, "fetch_stocktwits_messages", lambda *a, **k: "Fictional posts")
    monkeypatch.setattr(sentiment_analyst, "fetch_reddit_posts", lambda *a, **k: "<unavailable>")
    monkeypatch.setattr(sentiment_analyst, "fetch_vix_indicator", lambda *a: "VIX (VIXCLS) data unavailable from FRED")
    monkeypatch.setattr(polymarket, "get_prediction_markets", prediction)
    spec = ANALYST_NODE_SPECS["social"]
    sentiment_node = sentiment_analyst.create_sentiment_analyst(object(), audit_enabled=True)
    result = _analyst_graph(spec, sentiment_node, 3, audit_enabled=True).invoke(state)
    audit = audit_by_id(result)
    assert (audit["prefetch:vix"]["source"], audit["prefetch:vix"]["status"]) == ("FRED", "unavailable")
    assert audit["prefetch:reddit"]["status"] == "unavailable"
    assert len(markets) == 2
    for idx, status in enumerate(("ok", "unavailable")):
        row = audit[f"prefetch:polymarket:{idx}"]
        assert (row["source"], row["status"]) == ("Polymarket", status)
        assert markets[idx] in row["args_summary"]


@pytest.mark.parametrize(("value", "status"), [
    ("DATA_UNAVAILABLE: fictional credentials missing", "unavailable"),
    ("NO_DATA_AVAILABLE: no ACME data", "unavailable"),
    ("indicator unavailable: fictional", "unavailable"),
    ("ETF fundamentals unavailable for ACME: fictional", "unavailable"),
    ("Metric comparison invalid: fictional", "error"),
    ({"unrecognized": 1}, "unknown"), (None, "unknown"), (" ", "unknown"),
    ([{"type": "image_url", "image_url": {"url": "https://example.test"}}], "unknown"),
    ("Fictional stock data", "ok"), (["fictional", "untyped"], "unknown"),
    ([{"type": "text", "text": "Fictional stock data"}], "ok"),
])
def test_t18_4_classifies_the_actual_tool_response(value, status):
    @tool
    def retrieve() -> str:
        """Retrieve fictional ACME data."""
        return value

    def agent(state):
        if isinstance(state["messages"][-1], ToolMessage):
            return {"messages": [AIMessage("done")], "market_report": "done"}
        return {"messages": [AIMessage("", tool_calls=[{"name": "retrieve", "id": "one", "args": {}}])]}

    spec = AnalystNodeSpec("market", "Market Analyst", "market_report", (retrieve,))
    output = _analyst_graph(spec, agent, 3, audit_enabled=True).invoke({"messages": [HumanMessage(TICKER)]})
    result = audit_by_id(output)["one"]
    assert result["status"] == status and result["source"] == "unknown"
    assert bool(result["error_summary"]) == (status in {"unavailable", "error"})
    assert result["round_idx"] == 1 and result["origin"] == "tool_call"
    assert datetime.fromisoformat(result["recorded_at_utc"]).utcoffset().total_seconds() == 0


def test_t18_4_tool_errors_and_rounds_preserve_the_fundamentals_guard(monkeypatch):
    from tradingagents.dataflows.vendors import etf

    calls = []
    monkeypatch.setattr(etf, "get_etf_fundamentals", lambda *a: calls.append(a) or {"fixture": True})
    monkeypatch.setattr(etf, "render_etf_fundamentals", lambda *a: "Source: ACME fictional provider\nETF metrics")
    stock = fundamentals_analyst.get_fundamentals.name
    allowed = fundamentals_analyst.etf_fundamentals.name
    turns = [
        [{"name": stock, "id": "denied", "args": {"curr_date": DAY}},
         {"name": allowed, "id": "invalid", "args": {}}],
        [{"name": allowed, "id": "success", "args": {"curr_date": DAY}}],
    ]

    def agent(state):
        return ({"messages": [AIMessage("", tool_calls=turns.pop(0))]} if turns else
                {"messages": [AIMessage("done")], "fundamentals_report": "done"})

    spec = ANALYST_NODE_SPECS["fundamentals"]
    output = _analyst_graph(spec, agent, 3, audit_enabled=True).invoke({
        "company_of_interest": TICKER, "asset_type": "etf", "trade_date": DAY, "messages": [HumanMessage(TICKER)],
    })
    records = audit_by_id(output)
    assert set(records) == {"denied", "invalid", "success"}
    assert records["denied"]["status"] == records["invalid"]["status"] == "error"
    assert "not permitted" in records["denied"]["error_summary"]
    assert records["invalid"]["error_summary"]
    assert records["success"]["status"] == "ok"
    assert records["success"]["source"] == "ACME fictional provider"
    assert [records[key]["round_idx"] for key in ("denied", "invalid", "success")] == [1, 1, 2]
    assert calls == [(TICKER, DAY)]


def test_t18_5_secrets_are_redacted_before_limiting_and_appending(tmp_path):
    @tool
    def output_error() -> str:
        """Return a fictional tool failure."""
        return ""

    from tradingagents.agents.tool_audit import tool_result_records

    spec = AnalystNodeSpec("market", "Market Analyst", "market_report", (output_error,))
    attack = (
        '<script>alert(1)</script> | \\ `two cells?`\n'
        'api_key=SECRET123 Authorization: Bearer tok_xyz https://user:pass@host/x?token=abc&safe=yes'
        + " z" * 180
    )
    args = {"query": attack, "secret": "fake-hidden-value"}
    records = tool_result_records(spec, 1, [{"name": "output_error", "args": args, "id": "row"}], [
        ToolMessage(attack, tool_call_id="row", status="error"),
    ])
    row = records[0]
    for field in ("args_summary", "error_summary"):
        assert len(row[field]) == 200 and row[field].endswith("…")
        assert "\n" not in row[field] and "[REDACTED]" in row[field]
    values = json.dumps(records)
    for secret in ("SECRET123", "tok_xyz", "user:pass", "token=abc", "fake-hidden-value"):
        assert secret not in values

    reporting.write_report_tree({"tool_audit_records": records}, TICKER, tmp_path)
    markdown = (tmp_path / "complete_report.md").read_text()
    html = (tmp_path / "complete_report.html").read_text()
    row_text = next(line for line in markdown.splitlines() if line.startswith("| Market Analyst"))
    assert row_text.count("|") == 10
    assert all(entity in row_text for entity in ("&#124;", "&#96;", "&#92;", "&lt;script&gt;"))
    section = html.split('<section id="tool-audit-appendix">')[1].split("</section>")[0]
    assert section.count("<td>") == 9 and "&lt;script&gt;" in section
    assert "<script>" not in html and "<script>" not in markdown
    for secret in ("SECRET123", "tok_xyz", "user:pass", "token=abc", "fake-hidden-value"):
        assert secret not in markdown + html


def test_t18_5_redaction_covers_encoded_query_names_and_is_idempotent():
    from tradingagents.agents.tool_audit import sanitize_audit_text

    text = "apikey=A0 access_token=B0 secret=C0 password=D0 https://example.test/?%74oken=E0&view=safe"
    sanitized = sanitize_audit_text(text)
    assert sanitized.count("[REDACTED]") == 5 and "view=safe" in sanitized
    assert all(secret not in sanitized for secret in ("A0", "B0", "C0", "D0", "E0"))
    assert sanitize_audit_text(sanitized) == sanitized


def test_t18_6_explicitly_enabled_report_with_no_retrievals(tmp_path):
    assert reporting.render_tool_audit_appendix([]) == ""
    reporting.write_report_tree({}, TICKER, tmp_path, settings={"report_tool_audit_enabled": True})
    for name in ("complete_report.md", "complete_report.html"):
        report = (tmp_path / name).read_text()
        assert "No retrievals were recorded." in report


def test_t18_8_merge_deduplicates_replayed_calls_by_analyst_round_and_id():
    market = PrefetchAudit("Market Analyst", "market", True)
    news = PrefetchAudit("News Analyst", "news", True)
    market.add("same_name", {}, "Fictional data")
    news.add("same_name", {}, "Fictional data")
    first, other_analyst = market.records[0], news.records[0]
    later_round = {**first, "round_idx": 1}
    replay = {**first, "source": "Fictional replay value"}
    expected = [first, later_round, other_analyst]
    merged = merge_audit_records([first], [first, replay, other_analyst, later_round])
    assert sort_audit_records(merged) == expected
    assert merge_audit_records(merged, [first, replay, other_analyst, later_round]) == merged
