"""Tests for the codex provider, which runs each call through ``codex exec``.

A fake ``codex`` executable records its argv, stdin, working directory, output
schema and environment, and prints a canned JSONL event stream, so the tests pin
the exact CLI contract without a ChatGPT plan.
"""

import json
import logging
import os
import shutil
import stat
import sys
import tomllib

import pytest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError

from tradingagents.llm_clients import build_llm_kwargs, create_llm_client
from tradingagents.llm_clients.api_key_env import get_api_key_env
from tradingagents.llm_clients.codex_client import ChatCodex, CodexClient, CodexError
from tradingagents.llm_clients.validators import validate_model

FAKE = f"""#!{sys.executable}
import json, os, sys
argv = sys.argv[1:]
schema = None
if "--output-schema" in argv:
    schema = json.load(open(argv[argv.index("--output-schema") + 1]))
with open(os.environ["FAKE_CODEX_RECORD"], "a") as f:
    f.write(json.dumps({{"argv": argv, "stdin": sys.stdin.read(), "cwd_files": os.listdir("."),
                        "schema": schema,
                        "env": sorted(k for k in os.environ if k.startswith(("OPENAI", "CODEX")))}}) + "\\n")
sys.stdout.write(open(os.environ["FAKE_CODEX_RESPONSE"]).read())
sys.stderr.write(os.environ.get("FAKE_CODEX_STDERR", ""))
sys.exit(int(os.environ.get("FAKE_CODEX_EXIT", "0")))
"""


@tool
def get_price(ticker: str, date: str) -> str:
    """Closing price of a ticker on a date."""
    return "100"


@tool
def get_news(query: str, limit: int | None = None) -> str:
    """News matching a query."""
    return "none"


class Decision(BaseModel):
    rating: str
    note: str | None = None


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """Install the fake CLI; returns (path, respond, calls)."""
    exe = tmp_path / "codex"
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    record, response = tmp_path / "record.jsonl", tmp_path / "response.jsonl"
    monkeypatch.setenv("FAKE_CODEX_RECORD", str(record))
    monkeypatch.setenv("FAKE_CODEX_RESPONSE", str(response))

    def respond(*texts, exit_code=0, raw=None, events=(), usage=None):
        """Answer with one agent message per text, any extra events, then turn.completed."""
        stream = [{"type": "thread.started", "thread_id": "t"}, {"type": "turn.started"}]
        stream += list(events)
        stream += [{"type": "item.completed", "item": {"id": f"item_{i}", "type": "agent_message", "text": t}}
                   for i, t in enumerate(texts)]
        stream.append({"type": "turn.completed", "usage": usage or {
            "input_tokens": 10, "cached_input_tokens": 4, "output_tokens": 5, "reasoning_output_tokens": 2}})
        response.write_text(raw if raw is not None else "".join(json.dumps(e) + "\n" for e in stream))
        monkeypatch.setenv("FAKE_CODEX_EXIT", str(exit_code))

    def calls():
        return [json.loads(line) for line in record.read_text().splitlines()]

    return str(exe), respond, calls


def model(exe, **kwargs):
    return ChatCodex(model="gpt-6.1-sol", executable=exe, **kwargs)


def config(argv):
    """The ``-c key=value`` overrides, each value parsed as TOML the way the CLI parses it."""
    pairs = (argv[i + 1].split("=", 1) for i, arg in enumerate(argv) if arg == "-c")
    return {key: tomllib.loads(f"v = {value}")["v"] for key, value in pairs}


def assert_strict(schema):
    """Every object closes its properties and requires all of them, as strict mode demands."""
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            assert schema["additionalProperties"] is False
            assert schema["required"] == list(schema["properties"])
        for value in schema.values():
            assert_strict(value)
    elif isinstance(schema, list):
        for value in schema:
            assert_strict(value)


@pytest.mark.unit
class TestPlainCalls:
    def test_runs_an_isolated_exec_with_the_transcript_on_stdin(self, fake):
        exe, respond, calls = fake
        respond("Hello")
        system = 'Be terse.\n"Quote" \\ tab\t ünïcode \x7f'
        out = model(exe, reasoning_effort="high").invoke(
            [SystemMessage(system), SystemMessage("Use English."), HumanMessage("Hi")])

        assert out.content == "Hello"
        assert out.usage_metadata == {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
        (call,) = calls()
        argv = call["argv"]
        assert argv[:3] == ["exec", "--model", "gpt-6.1-sol"] and argv[-1] == "-"
        for flag in ("--sandbox", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
                     "--ignore-rules", "--json"):
            assert flag in argv
        assert argv[argv.index("--sandbox") + 1] == "read-only"
        assert "--output-schema" not in argv
        overrides = config(argv)
        assert overrides["developer_instructions"] == f"{system}\n\nUse English."
        assert overrides["model_reasoning_effort"] == "high"
        assert overrides["web_search"] == "disabled"
        assert overrides["include_environment_context"] is False
        assert overrides["features.shell_tool"] is False and overrides["features.unified_exec"] is False
        assert call["stdin"] == "[user]\nHi"
        assert call["cwd_files"] == []

    def test_unset_effort_and_no_system_message_add_no_overrides(self, fake):
        exe, respond, calls = fake
        respond("ok")
        model(exe).invoke("Hi")
        overrides = config(calls()[0]["argv"])
        assert "model_reasoning_effort" not in overrides and "developer_instructions" not in overrides

    def test_settings_that_route_away_from_the_sign_in_do_not_reach_the_cli(self, fake, monkeypatch):
        exe, respond, calls = fake
        respond("ok")
        for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"):
            monkeypatch.setenv(name, "x")
        monkeypatch.setenv("OPENAI_LOG", "debug")
        model(exe).invoke("Hi")
        env = calls()[0]["env"]
        assert "OPENAI_LOG" in env
        assert not {"OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL"} & set(env)

    def test_the_last_agent_message_is_the_answer(self, fake):
        exe, respond, _ = fake
        respond("Let me think.", "Final.")
        assert model(exe).invoke("Hi").content == "Final."

    def test_tools_of_its_own_are_reported(self, fake, caplog):
        exe, respond, _ = fake
        respond("ok", events=[{"type": "item.completed", "item": {
            "id": "c", "type": "command_execution", "command": "ls", "aggregated_output": "",
            "exit_code": 0, "status": "completed"}}])
        with caplog.at_level(logging.WARNING):
            out = model(exe).invoke("Hi")
        assert out.response_metadata["codex"]["own_tools"] == ["command_execution"]
        assert "command_execution" in caplog.text

    def test_stop_sequences_are_refused(self, fake):
        exe, _, _ = fake
        with pytest.raises(ValueError):
            model(exe).invoke("Hi", stop=["x"])


@pytest.mark.unit
class TestTools:
    def test_strict_envelope_has_one_branch_per_tool(self, fake):
        exe, respond, calls = fake
        respond(json.dumps({"content": "done", "tool_calls": []}))
        out = model(exe).bind_tools([get_price, get_news]).invoke("Hi")

        assert out.content == "done" and out.tool_calls == []
        call = calls()[0]
        schema = call["schema"]
        assert_strict(schema)
        branches = schema["properties"]["tool_calls"]["items"]["anyOf"]
        assert [b["properties"]["name"]["enum"] for b in branches] == [["get_price"], ["get_news"]]
        # Strict mode requires the optional argument too; null stays allowed.
        news_args = branches[1]["properties"]["args"]
        assert news_args["required"] == ["query", "limit"]
        assert {"type": "null"} in news_args["properties"]["limit"]["anyOf"]
        assert "caller, not by you" in config(call["argv"])["developer_instructions"]

    def test_keywords_strict_mode_refuses_move_into_the_description(self, fake):
        @tool
        def get_bars(ticker: str, freq: str = "daily", default: str = "x") -> str:
            """Price bars."""
            return "none"

        exe, respond, calls = fake
        respond(json.dumps({"content": "done", "tool_calls": []}))
        model(exe).bind_tools([get_bars]).invoke("Hi")
        args = calls()[0]["schema"]["properties"]["tool_calls"]["items"]["anyOf"][0]["properties"]["args"]
        assert list(args["properties"]) == ["ticker", "freq", "default"]  # a property may be named "default"
        assert "default" not in args["properties"]["freq"]
        assert args["properties"]["freq"]["description"].endswith('default: "daily".')

    def test_tool_calls_get_ids_that_the_next_turn_replays(self, fake):
        exe, respond, calls = fake
        llm = model(exe).bind_tools([get_price])
        respond(json.dumps({"content": "", "tool_calls": [
            {"name": "get_price", "args": {"ticker": "NVDA", "date": "2026-10-30"}}]}))
        first = llm.invoke([HumanMessage("Price?")])
        (call,) = first.tool_calls
        assert (call["name"], call["args"]) == ("get_price", {"ticker": "NVDA", "date": "2026-10-30"})

        respond(json.dumps({"content": "It closed at 100.", "tool_calls": []}))
        second = llm.invoke([HumanMessage("Price?"), first, ToolMessage("100", tool_call_id=call["id"])])
        assert second.content == "It closed at 100."
        assert f"[tool result for {call['id']}]\n100" in calls()[1]["stdin"]

    def test_an_unknown_tool_is_an_error(self, fake):
        exe, respond, _ = fake
        respond(json.dumps({"content": "", "tool_calls": [{"name": "rm", "args": {}}]}))
        with pytest.raises(CodexError, match="unknown tool"):
            model(exe).bind_tools([get_price]).invoke("Hi")

    def test_an_answer_that_is_not_json_is_an_error(self, fake):
        exe, respond, _ = fake
        respond("I would call get_price.")
        with pytest.raises(CodexError, match="no JSON object"):
            model(exe).bind_tools([get_price]).invoke("Hi")

    @pytest.mark.parametrize("options", [{"tool_choice": "any"}, {"parallel_tool_calls": False}, {"strict": True}])
    def test_unsupported_tool_options_are_refused(self, fake, options):
        exe, _, _ = fake
        with pytest.raises(ValueError):
            model(exe).bind_tools([get_price], **options)

    def test_tools_and_structured_output_do_not_combine(self, fake):
        exe, _, _ = fake
        with pytest.raises(NotImplementedError):
            model(exe).bind_tools([get_price]).with_structured_output(Decision)
        with pytest.raises(ValueError):
            model(exe).with_structured_output(Decision).first.bind_tools([get_price])


@pytest.mark.unit
class TestStructuredOutput:
    def test_pydantic_schema_returns_an_instance(self, fake):
        exe, respond, calls = fake
        respond(json.dumps({"rating": "Buy", "note": None}))
        assert model(exe).with_structured_output(Decision).invoke("Rate NVDA") == Decision(rating="Buy")
        schema = calls()[0]["schema"]
        assert_strict(schema)
        assert schema["required"] == ["rating", "note"]

    def test_a_moved_length_limit_is_still_checked_on_the_answer(self, fake):
        class Rated(BaseModel):
            rating: str = Field(min_length=1)

        exe, respond, calls = fake
        respond(json.dumps({"rating": ""}))
        with pytest.raises(ValidationError):
            model(exe).with_structured_output(Rated).invoke("Rate")
        assert "minLength" not in calls()[0]["schema"]["properties"]["rating"]

    def test_dict_schema_returns_a_dict(self, fake):
        exe, respond, _ = fake
        respond(json.dumps({"rating": "Hold"}))
        schema = {"type": "object", "properties": {"rating": {"type": "string"}}}
        assert model(exe).with_structured_output(schema).invoke("Rate") == {"rating": "Hold"}
        assert "additionalProperties" not in schema  # the caller's schema is not mutated

    @pytest.mark.parametrize("options", [{"include_raw": True}, {"method": "json_mode"}])
    def test_other_modes_are_not_implemented(self, fake, options):
        exe, _, _ = fake
        with pytest.raises(NotImplementedError):
            model(exe).with_structured_output(Decision, **options)


@pytest.mark.unit
class TestFailures:
    def test_missing_executable(self, tmp_path):
        with pytest.raises(CodexError, match="codex login"):
            model(str(tmp_path / "nope")).invoke("Hi")

    def test_a_failed_turn_reports_its_error(self, fake):
        exe, respond, _ = fake
        respond(events=[{"type": "turn.failed", "error": {"message": "usage limit reached"}}], exit_code=1)
        with pytest.raises(CodexError, match="usage limit reached"):
            model(exe).invoke("Hi")

    def test_an_error_event_with_exit_zero_is_still_an_error(self, fake):
        exe, respond, _ = fake
        respond("partial", events=[{"type": "error", "message": "stream disconnected"}])
        with pytest.raises(CodexError, match="stream disconnected"):
            model(exe).invoke("Hi")

    def test_a_non_zero_exit_reports_stderr(self, fake, monkeypatch):
        exe, respond, _ = fake
        monkeypatch.setenv("FAKE_CODEX_STDERR", "Not signed in. Run codex login")
        respond(raw="", exit_code=1)
        with pytest.raises(CodexError, match="Run codex login"):
            model(exe).invoke("Hi")

    def test_output_that_is_not_json(self, fake):
        exe, respond, _ = fake
        respond(raw="Usage: codex exec [OPTIONS]\n", exit_code=2)
        with pytest.raises(CodexError, match="without a JSON event stream"):
            model(exe).invoke("Hi")

    def test_no_agent_message(self, fake):
        exe, respond, _ = fake
        respond()
        with pytest.raises(CodexError, match="no answer"):
            model(exe).invoke("Hi")


@pytest.mark.unit
class TestWiring:
    def test_factory_and_config(self, caplog):
        kwargs = build_llm_kwargs({"llm_provider": "codex", "openai_reasoning_effort": "low",
                                   "temperature": 0.2})
        assert kwargs == {"reasoning_effort": "low", "temperature": 0.2}
        client = create_llm_client("codex", "gpt-6.1-sol", **kwargs)
        assert isinstance(client, CodexClient)
        with caplog.at_level(logging.WARNING):
            llm = client.get_llm()
        assert (llm.model, llm.reasoning_effort, llm.executable) == ("gpt-6.1-sol", "low", "codex")
        assert "temperature" in caplog.text

    def test_needs_no_api_key_and_knows_its_models(self):
        assert get_api_key_env("codex") is None
        assert validate_model("codex", "gpt-6.1-sol")
        assert not validate_model("codex", "claude-opus-5-5")


@pytest.mark.integration
@pytest.mark.skipif(shutil.which("codex") is None, reason="Codex CLI not installed")
def test_real_cli_answers_calls_a_tool_and_fills_a_schema():
    """Runs on the signed-in ChatGPT plan: pytest -m integration.

    CODEX_SMOKE_MODEL and CODEX_SMOKE_EFFORT choose the model and reasoning effort.
    """
    llm = ChatCodex(model=os.environ.get("CODEX_SMOKE_MODEL", "gpt-6.1-terra"),
                    reasoning_effort=os.environ.get("CODEX_SMOKE_EFFORT", "low") or None)
    answer = llm.invoke([SystemMessage("Reply with only the word PINEAPPLE."), HumanMessage("Hi")])
    assert "PINEAPPLE" in answer.content
    assert not answer.response_metadata["codex"]["own_tools"]
    # A ticker no model knows, so only the tool can answer.
    out = llm.bind_tools([get_price, get_news]).invoke("What did XYZZQ close at on 2026-08-07? Use the tool.")
    assert [c["name"] for c in out.tool_calls] == ["get_price"], out.content
    assert llm.with_structured_output(Decision).invoke("Rate a stock you know nothing about.").rating
