"""OpenAI models on the person's own ChatGPT plan, through the Codex CLI.

Every model call runs the unmodified Codex CLI once (``codex exec``), signed in
with the person's own ChatGPT account (``codex login``). It covers plans the
``chatgpt`` provider's app sign-in does not, such as ChatGPT Business, where
that sign-in stops at ``3p_delegated_access_policy_denied``. The CLI holds the
sign-in: this module never reads, stores or passes a credential. Calls count
toward the plan's Codex usage limits, and past them a Business workspace may
draw on its credits. The CLI also takes an API key from its environment, so the
variables that select a key or another endpoint are left out of it: settings
made for the ``openai`` provider must not turn plan calls into billed ones.

Codex is a coding agent, so each call runs it as a plain model: in an empty
temporary directory, read-only and ephemeral, without the person's config,
rules, shell, web search or other built-in tools, and without the environment
context that would tell the model the real current date. System messages become
its developer instructions and the rest of the conversation goes on stdin. Tool
calls and structured output come back through ``--output-schema``, which the
API validates in strict mode: bound tools become an envelope whose
``tool_calls`` items are one schema branch per tool, so LangGraph's ToolNode
still runs the tools in Python. Strict mode makes every field required, so the
model fills optional tool arguments itself, with null where the schema allows.

Limits: no token streaming, no async calls, no sampling or length settings.
"""

import copy
import json
import logging
import os
import subprocess
import tempfile
import uuid
from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool

# ponytail: private helper of the installed openai SDK (the strict-schema rules
# it applies to response_format); vendor it if a release moves it.
from openai.lib._pydantic import _ensure_strict_json_schema
from pydantic import BaseModel

from .base_client import BaseLLMClient
from .claude_code_client import _TOOL_INSTRUCTIONS, _render, _text
from .validators import validate_model

logger = logging.getLogger(__name__)

# Codex features that give the model tools of its own; TradingAgents' tools are
# the only ones a call may use.
_TOOL_FEATURES = (
    "shell_tool", "unified_exec", "view_image", "multi_agent", "apps", "plugins",
    "image_generation", "browser_use", "computer_use", "hooks",
)

# Keep the person's own Codex configuration, and Codex's own context, out of
# every call.
_ISOLATION = (
    "--sandbox", "read-only",
    "--skip-git-repo-check",
    "--ephemeral",
    "--ignore-user-config",
    "--ignore-rules",
    "--json",
    "-c", 'web_search="disabled"',
    *(arg for feature in _TOOL_FEATURES for arg in ("-c", f"features.{feature}=false")),
    "-c", "include_environment_context=false",
    "-c", "include_permissions_instructions=false",
    "-c", "include_apps_instructions=false",
)

# Variables that would route the CLI away from the sign-in.
_ROUTING_ENV = ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL")

# Settings the CLI has no flag for.
_NOT_SENT = ("temperature", "max_tokens", "max_retries")

# Thread items that mean Codex used a tool of its own despite _TOOL_FEATURES.
_OWN_TOOL_ITEMS = ("command_execution", "file_change", "mcp_tool_call", "web_search", "collab_tool_call")


class CodexError(RuntimeError):
    """A Codex call failed or returned no usable answer."""


def _toml_string(text: str) -> str:
    """``text`` as a TOML basic string, for a ``-c key=value`` override."""
    # JSON string escapes are TOML escapes; TOML alone forbids a raw DEL.
    return json.dumps(text, ensure_ascii=False).replace("\x7f", "\\u007f")


# Keywords strict mode does not permit. They move into the description, and
# Pydantic still checks them on the parsed answer.
_NOT_STRICT = ("default", "minLength", "maxLength")


def _move_not_strict(node: Any) -> None:
    """Move the keywords strict mode does not permit into each description."""
    if isinstance(node, list):
        for item in node:
            _move_not_strict(item)
        return
    if not isinstance(node, dict):
        return
    hints = [f"{key}: {json.dumps(node.pop(key), ensure_ascii=False)}." for key in _NOT_STRICT if key in node]
    if hints:
        node["description"] = " ".join([node.get("description", ""), *hints]).strip()
    for key, value in node.items():
        if key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            # Keys here are names, not keywords: a property may be called "default".
            for sub in value.values():
                _move_not_strict(sub)
        else:
            _move_not_strict(value)


def _strict(schema: dict) -> dict:
    """A copy of a JSON Schema in the strict form ``--output-schema`` requires."""
    schema = copy.deepcopy(schema)
    schema = _ensure_strict_json_schema(schema, path=(), root=schema)
    _move_not_strict(schema)
    return schema


def _tool_envelope(tools: Sequence[Any]) -> tuple[dict, tuple[str, ...]]:
    """The strict response schema for bound tools, and the tool names."""
    specs = [convert_to_openai_tool(tool)["function"] for tool in tools]
    branches = []
    for spec in specs:
        params = spec.get("parameters") or {"type": "object", "properties": {}}
        if "$defs" in params or "definitions" in params:
            # A branch is nested, so a "#/$defs/..." reference would miss its target.
            raise NotImplementedError(f"codex cannot bind tool {spec['name']!r}: its arguments use $defs")
        branches.append({
            "type": "object",
            "description": spec.get("description", ""),
            "properties": {"name": {"type": "string", "enum": [spec["name"]]}, "args": params},
        })
    schema = {
        "type": "object",
        "properties": {
            "content": {"type": "string"},
            "tool_calls": {"type": "array", "items": {"anyOf": branches}},
        },
    }
    return _strict(schema), tuple(spec["name"] for spec in specs)


def _usage(usage: dict | None) -> dict | None:
    """LangChain usage metadata from the CLI's token counts."""
    if not usage:
        return None
    # OpenAI counts cached input inside input_tokens and reasoning inside output_tokens.
    inputs = usage.get("input_tokens") or 0
    outputs = usage.get("output_tokens") or 0
    return {"input_tokens": inputs, "output_tokens": outputs, "total_tokens": inputs + outputs}


class ChatCodex(BaseChatModel):
    """A LangChain chat model that runs each call through ``codex exec``."""

    model: str
    reasoning_effort: str | None = None
    executable: str = "codex"
    # Set by bind_tools / with_structured_output on a copy of the model.
    tool_envelope: dict | None = None
    tool_names: tuple[str, ...] = ()
    response_schema: dict | None = None

    @property
    def _llm_type(self) -> str:
        return "codex"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model": self.model, "reasoning_effort": self.reasoning_effort,
                "tool_envelope": self.tool_envelope, "response_schema": self.response_schema}

    def bind_tools(self, tools: Sequence[Any], *, tool_choice: Any = None,
                   parallel_tool_calls: bool | None = None, **kwargs: Any) -> "ChatCodex":
        if tool_choice not in (None, "auto"):
            raise ValueError(f"codex does not support tool_choice={tool_choice!r}")
        if parallel_tool_calls is False:
            raise ValueError("codex cannot restrict a turn to one tool call")
        if kwargs:
            raise ValueError(f"codex does not support bind_tools options {sorted(kwargs)}")
        if self.response_schema is not None:
            raise ValueError("codex cannot bind tools to a structured-output model")
        if not tools:
            return self.model_copy(update={"tool_envelope": None, "tool_names": ()})
        schema, names = _tool_envelope(tools)
        return self.model_copy(update={"tool_envelope": schema, "tool_names": names})

    def with_structured_output(self, schema: Any, *, include_raw: bool = False, **kwargs: Any):
        if include_raw or kwargs:
            raise NotImplementedError("codex supports with_structured_output(schema) only")
        if self.tool_envelope is not None:
            raise NotImplementedError("codex cannot combine bound tools with structured output")
        is_model = isinstance(schema, type) and issubclass(schema, BaseModel)
        if not is_model and not (isinstance(schema, dict) and "properties" in schema):
            raise NotImplementedError("codex takes a Pydantic model or a JSON Schema object")
        json_schema = _strict(schema.model_json_schema() if is_model else schema)
        bound = self.model_copy(update={"response_schema": json_schema})

        def parse(message: AIMessage):
            if is_model:
                return schema.model_validate_json(message.content)
            return json.loads(message.content)

        return bound | RunnableLambda(parse)

    def _argv(self, system: str, schema_file: str | None) -> list[str]:
        argv = [self.executable, "exec", "--model", self.model, *_ISOLATION]
        if self.reasoning_effort:
            argv += ["-c", f"model_reasoning_effort={_toml_string(self.reasoning_effort)}"]
        if system:
            # ponytail: one argv entry, so Linux caps it at 128 KiB; system
            # prompts are a few KiB. Move it to stdin if one ever grows that big.
            argv += ["-c", f"developer_instructions={_toml_string(system)}"]
        if schema_file:
            argv += ["--output-schema", schema_file]
        return argv + ["-"]

    def _run(self, system: str, transcript: str) -> tuple[list[str], dict | None, list[str]]:
        """Run the CLI once; return its agent messages, token usage and own tool items, or raise CodexError."""
        env = {k: v for k, v in os.environ.items() if k not in _ROUTING_ENV}
        schema = self.response_schema or self.tool_envelope
        with tempfile.TemporaryDirectory(prefix="codex-") as directory:
            schema_file = None
            if schema is not None:
                schema_file = os.path.join(directory, "output-schema.json")
                with open(schema_file, "w", encoding="utf-8") as f:
                    json.dump(schema, f)
            # An empty working directory: there is nothing for Codex to look at.
            workdir = os.path.join(directory, "work")
            os.mkdir(workdir)
            try:
                done = subprocess.run(self._argv(system, schema_file), input=transcript, cwd=workdir,
                                      capture_output=True, text=True, env=env)
            except FileNotFoundError as exc:
                raise CodexError(
                    f"Codex CLI not found at {self.executable!r}; install it and sign in "
                    "with `codex login`") from exc
        try:
            events = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
        except json.JSONDecodeError:
            events = None
        if events is None or not all(isinstance(event, dict) for event in events):
            raise CodexError(f"Codex exited {done.returncode} without a JSON event stream: "
                             f"{(done.stderr or done.stdout).strip()[-2000:]}")
        errors = [(event.get("error") or {}).get("message") if event.get("type") == "turn.failed"
                  else event.get("message")
                  for event in events if event.get("type") in ("turn.failed", "error")]
        if done.returncode != 0 or errors:
            detail = "; ".join(e for e in errors if e) or done.stderr.strip()[-2000:]
            raise CodexError(f"Codex call failed (exit {done.returncode}): {detail}")
        items = [event.get("item") or {} for event in events if event.get("type") == "item.completed"]
        texts = [item.get("text") or "" for item in items if item.get("type") == "agent_message"]
        own_tools = [item["type"] for item in items if item.get("type") in _OWN_TOOL_ITEMS]
        usage = next((event.get("usage") for event in reversed(events)
                      if event.get("type") == "turn.completed"), None)
        if not texts:
            raise CodexError("Codex returned no answer")
        return texts, usage, own_tools

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        if stop:
            raise ValueError("codex does not support stop sequences")
        system = "\n\n".join(_text(m.content) for m in messages if isinstance(m, SystemMessage))
        if self.tool_envelope is not None:
            system = f"{system}\n\n{_TOOL_INSTRUCTIONS}".strip()
        transcript = _render([m for m in messages if not isinstance(m, SystemMessage)])
        texts, usage, own_tools = self._run(system, transcript)
        if own_tools:
            logger.warning("Codex used tools of its own (%s); their results do not reach the caller",
                           ", ".join(own_tools))

        # The last agent message is the answer; with a schema it is the JSON object.
        answer = texts[-1]
        metadata = {"model_name": self.model, "codex": {"usage": usage, "own_tools": own_tools}}
        if self.response_schema is not None:
            message = AIMessage(content=json.dumps(self._structured(answer)), response_metadata=metadata)
        elif self.tool_envelope is not None:
            message = self._tool_message(self._structured(answer), metadata)
        else:
            message = AIMessage(content=answer, response_metadata=metadata)
        message.usage_metadata = _usage(usage)
        return ChatResult(generations=[ChatGeneration(message=message)])

    @staticmethod
    def _structured(answer: str) -> dict:
        try:
            structured = json.loads(answer)
        except json.JSONDecodeError:
            structured = None
        if not isinstance(structured, dict):
            raise CodexError(f"Codex returned no JSON object for the schema: {answer[:500]!r}")
        return structured

    def _tool_message(self, envelope: dict, metadata: dict) -> AIMessage:
        tool_calls = []
        for call in envelope.get("tool_calls") or []:
            if call.get("name") not in self.tool_names:
                raise CodexError(f"Codex called an unknown tool {call.get('name')!r}")
            tool_calls.append({"name": call["name"], "args": call.get("args") or {},
                               "id": f"call_{uuid.uuid4().hex}", "type": "tool_call"})
        return AIMessage(content=envelope.get("content") or "", tool_calls=tool_calls,
                         response_metadata=metadata)


class CodexClient(BaseLLMClient):
    """Client for OpenAI models through the person's own Codex CLI sign-in."""

    provider = "codex"

    def get_llm(self) -> Any:
        """Return a ChatCodex for the configured model."""
        self.warn_if_unknown_model()
        for name in _NOT_SENT:
            if self.kwargs.get(name) is not None:
                logger.warning("Codex has no setting for %s; it is not sent.", name)
        return ChatCodex(
            model=self.model,
            reasoning_effort=self.kwargs.get("reasoning_effort"),
            callbacks=self.kwargs.get("callbacks"),
        )

    def validate_model(self) -> bool:
        """Validate model for Codex."""
        return validate_model("codex", self.model)
