"""Model invocation helpers.

Final decisions use invoke_required_structured: multi-tier fallback chain
(json_schema -> function_calling -> json_mode -> free-text with JSON code block),
validation retry, and quick-model text extraction fallback.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any, TypeVar

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from tradingagents.agents.context import DATA_NOT_INSTRUCTIONS, wrap_untrusted_data

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class StructuredParseError(RuntimeError):
    """A required final decision could not be parsed into its schema."""


NO_EXTERNAL_TOOLS = (
    "Use only the evidence provided in this prompt. Do not call external tools "
    "or search the web; if something is missing, say so explicitly."
)


def _to_messages(prompt: Any) -> list[BaseMessage]:
    """Convert prompt to a list of messages."""
    if isinstance(prompt, list):
        return list(prompt)
    if hasattr(prompt, "to_messages"):
        return prompt.to_messages()
    if isinstance(prompt, str):
        return [HumanMessage(content=prompt)]
    return [HumanMessage(content=str(prompt))]


def _extract_raw_content(raw: Any) -> str:
    """Extract string content from raw LLM message or dict."""
    if hasattr(raw, "content"):
        content = raw.content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict) and "text" in item:
                    parts.append(item["text"])
            return "\n".join(parts)
        return str(content or "")
    if isinstance(raw, dict):
        if "content" in raw:
            return str(raw["content"])
        if "text" in raw:
            return str(raw["text"])
    return str(raw or "")


def _extract_json_from_text(text: str) -> dict | None:
    """Extract and parse a JSON dictionary from text or markdown code block."""
    if not text:
        return None
    # 1. Look for ```json ... ``` or ``` ... ``` code blocks
    matches = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    for block in reversed(matches):
        try:
            val = json.loads(block)
            if isinstance(val, dict):
                return val
        except (ValueError, json.JSONDecodeError):
            pass

    # 2. Look for outermost matching curly braces
    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = text[first_brace : last_brace + 1]
        try:
            val = json.loads(candidate)
            if isinstance(val, dict):
                return val
        except (ValueError, json.JSONDecodeError):
            pass
    return None


def _diagnose_failure(raw: Any, exc: Any) -> str:
    """Categorize the structured invocation failure."""
    if raw is None:
        return f"model returned no response ({exc})"
    raw_text = _extract_raw_content(raw)
    tool_calls = getattr(raw, "tool_calls", None)
    invalid_calls = getattr(raw, "invalid_tool_calls", None)

    if invalid_calls:
        return f"model produced invalid tool calls: {invalid_calls}"
    if not tool_calls and "```json" in raw_text:
        return "model returned JSON inside markdown code block instead of calling tool"
    if not tool_calls and "{" in raw_text and "}" in raw_text:
        return "model returned raw JSON text without calling tool"
    if not tool_calls:
        return "model answered in free text without invoking structured tool"
    if exc:
        return f"schema parsing / validation failed on tool call ({exc})"
    return f"unknown structured failure ({exc})"


def bind_structured(llm: Any, schema: type[T], agent_name: str) -> Any | None:
    """Return ``llm.with_structured_output(schema)`` or ``None`` if unsupported."""
    try:
        return llm.with_structured_output(schema)
    except (NotImplementedError, AttributeError, Exception) as exc:
        logger.warning(
            "%s: provider does not support with_structured_output (%s); "
            "no structured binding available",
            agent_name,
            exc,
        )
        return None


def invoke_structured(structured_llm: Any | None, prompt: Any, agent_name: str) -> T | None:
    """Run the structured call; ``None`` when there is none or it fails."""
    if structured_llm is None:
        return None
    try:
        result = structured_llm.invoke(prompt)
        if result is None:
            raise ValueError("structured output returned no parsed result")
        return result
    except Exception as exc:
        logger.warning(
            "%s: structured-output invocation failed (%s); retrying once as free text",
            agent_name,
            exc,
        )
        return None


def invoke_structured_or_freetext(
    structured_llm: Any | None,
    plain_llm: Any,
    prompt: Any,
    render: Callable[[T], str],
    agent_name: str,
) -> str:
    """Run the structured call and render to markdown; fall back to free-text on any failure."""
    result = invoke_structured(structured_llm, prompt, agent_name)
    if result is not None:
        return render(result)
    return plain_llm.invoke(prompt).content


def _unwrap_base_llm(structured_llm: Any | None, base_llm: Any | None, depth: int = 0) -> Any | None:
    """Unwrap underlying LLM client from structured runnable."""
    if base_llm is not None:
        return base_llm
    if structured_llm is None or depth > 5:
        return structured_llm
    if structured_llm.__class__.__name__ in ("MagicMock", "Mock", "AsyncMock"):
        return structured_llm
    for attr in ("bound", "llm", "first"):
        nested = getattr(structured_llm, attr, None)
        if nested is not None and nested is not structured_llm:
            return _unwrap_base_llm(nested, None, depth + 1)
    return structured_llm


def _attempt_with_method(
    llm: Any,
    prompt: Any,
    schema: type[T],
    method: str,
    agent_name: str,
) -> tuple[T | None, Any | None, Exception | None]:
    """Attempt invocation using with_structured_output with include_raw=True."""
    try:
        bound = llm.with_structured_output(schema, method=method, include_raw=True)
        res = bound.invoke(prompt)
        raw = res.get("raw") if isinstance(res, dict) else res
        parsed = res.get("parsed") if isinstance(res, dict) else res
        err = res.get("parsing_error") if isinstance(res, dict) else None
        return parsed, raw, err
    except Exception as exc:
        return None, None, exc


def _retry_with_error(
    bound_or_llm: Any,
    original_prompt: Any,
    raw_content: str,
    error: Exception,
    schema: type[T],
    agent_name: str,
    validate: Callable[[T], None] | None = None,
) -> T | None:
    """Send validation error back to model and retry once."""
    logger.info("%s: Retrying structured output with validation feedback: %s", agent_name, error)
    correction = (
        "Your previous structured response was invalid. "
        f"Please provide the corrected decision strictly matching the schema: "
        f"{json.dumps(schema.model_json_schema())}"
    )
    messages = _to_messages(original_prompt) + [
        HumanMessage(content=(
            f"{correction}\n\n"
            + wrap_untrusted_data("validation_feedback", str(error)) + "\n\n"
            + wrap_untrusted_data("previous_response", raw_content[:2000] if raw_content else "{}")
        )),
    ]
    try:
        res = bound_or_llm.invoke(messages)
        if isinstance(res, dict) and "parsed" in res:
            parsed = res.get("parsed")
        elif isinstance(res, BaseMessage):
            # An unbound chat model answers with a message; the decision is the JSON in its text.
            parsed = _extract_json_from_text(_extract_raw_content(res))
        else:
            parsed = res
        if parsed is not None:
            if hasattr(parsed, "model_dump"):
                parsed = schema.model_validate(parsed.model_dump())
            elif isinstance(parsed, dict):
                parsed = schema.model_validate(parsed)
            if validate:
                validate(parsed)
            return parsed
    except Exception as exc:
        logger.warning("%s: Structured retry with error feedback failed: %s", agent_name, exc)
    return None


def invoke_required_structured(
    structured_llm: Any | None,
    prompt: Any,
    agent_name: str,
    validate: Callable[[T], None] | None = None,
    *,
    schema: type[T] | None = None,
    base_llm: Any | None = None,
    quick_llm: Any | None = None,
) -> T:
    """Invoke structured output with 4-tier fallback chain + validation retry + quick model extraction.

    Degradation order:
      Tier 1: json_schema (native OpenAI/compatible strict schema)
      Tier 2: function_calling (native tools calling)
      Tier 3: json_mode (response_format={'type':'json_object'})
      Tier 4: Free text + end JSON code block
      Tier 5: Quick-thinking LLM extraction from narrative text

    Sets `result._extracted_from_text = True` if rescued by Tier 5.
    """
    base_llm = _unwrap_base_llm(structured_llm, base_llm)
    collected_raw_texts: list[str] = []
    last_error: Exception | None = None

    # Determine schema if not supplied
    if schema is None and structured_llm is not None:
        schema = getattr(structured_llm, "schema", None)

    # If schema is still None or base_llm has no structured output methods, fall back to basic loop
    if schema is None or base_llm is None or not hasattr(base_llm, "with_structured_output"):
        # Fall back to legacy 2-attempt invocation
        if structured_llm is None:
            raise StructuredParseError(f"{agent_name}: structured output is unavailable")
        for attempt in range(2):
            try:
                res = structured_llm.invoke(prompt)
                parsed = res.get("parsed") if isinstance(res, dict) else res
                if parsed is None:
                    raise ValueError("structured output returned no parsed result")
                if validate is not None:
                    validate(parsed)
                return parsed
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "%s: structured parse attempt %d failed: %s", agent_name, attempt + 1, exc
                )
        raise StructuredParseError(f"{agent_name}: {last_error}") from last_error

    # =========================================================================
    # Tier 1: json_schema
    # =========================================================================
    logger.info("%s: Attempting Tier 1 structured output (json_schema)...", agent_name)
    parsed = None
    raw = None
    err = None
    if structured_llm is not None:
        try:
            res = structured_llm.invoke(prompt)
            if isinstance(res, dict) and ("parsed" in res or "raw" in res):
                raw = res.get("raw")
                parsed = res.get("parsed")
                err = res.get("parsing_error")
            else:
                parsed = res
                raw = res
        except Exception as exc:
            err = exc

    if parsed is None and base_llm is not None and hasattr(base_llm, "with_structured_output"):
        parsed, raw, err = _attempt_with_method(base_llm, prompt, schema, "json_schema", agent_name)
    raw_text = _extract_raw_content(raw)
    if raw_text:
        collected_raw_texts.append(raw_text)
    if raw is not None:
        diag = _diagnose_failure(raw, err)
        logger.info("%s [Tier 1 raw log]: %s | Raw content snippet: %s", agent_name, diag, raw_text[:300].replace("\n", " "))

    if parsed is not None:
        try:
            if validate is not None:
                validate(parsed)
            parsed._extracted_from_text = False
            return parsed
        except Exception as exc:
            last_error = exc
            target = structured_llm or (base_llm.with_structured_output(schema, method="json_schema", include_raw=True) if (base_llm and hasattr(base_llm, "with_structured_output")) else base_llm)
            retried = _retry_with_error(
                target,
                prompt, raw_text, exc, schema, agent_name, validate
            )
            if retried is not None:
                retried._extracted_from_text = False
                return retried
    elif err:
        last_error = err

    # =========================================================================
    # Tier 2: function_calling
    # =========================================================================
    logger.info("%s: Tier 1 failed; attempting Tier 2 structured output (function_calling)...", agent_name)
    parsed, raw, err = _attempt_with_method(base_llm, prompt, schema, "function_calling", agent_name)
    raw_text = _extract_raw_content(raw)
    if raw_text:
        collected_raw_texts.append(raw_text)
    if raw is not None:
        diag = _diagnose_failure(raw, err)
        logger.info("%s [Tier 2 raw log]: %s | Raw content snippet: %s", agent_name, diag, raw_text[:300].replace("\n", " "))

    if parsed is not None:
        try:
            if validate is not None:
                validate(parsed)
            parsed._extracted_from_text = False
            return parsed
        except Exception as exc:
            last_error = exc
            retried = _retry_with_error(
                base_llm.with_structured_output(schema, method="function_calling", include_raw=True),
                prompt, raw_text, exc, schema, agent_name, validate
            )
            if retried is not None:
                retried._extracted_from_text = False
                return retried
    elif err:
        last_error = err

    # =========================================================================
    # Tier 3: json_mode
    # =========================================================================
    logger.info("%s: Tier 2 failed; attempting Tier 3 structured output (json_mode)...", agent_name)
    try:
        # First try method="json_mode" via LangChain
        parsed, raw, err = _attempt_with_method(base_llm, prompt, schema, "json_mode", agent_name)
        raw_text = _extract_raw_content(raw)
        if raw_text:
            collected_raw_texts.append(raw_text)
        if parsed is not None:
            if validate is not None:
                validate(parsed)
            parsed._extracted_from_text = False
            return parsed
    except Exception as exc:
        last_error = exc

    # Direct json_mode prompt fallback
    try:
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        json_instruction = (
            f"\n\nCRITICAL: Return ONLY a valid JSON object matching this schema, with no markdown wrapping or prose:\n"
            f"{schema_json}"
        )
        messages = _to_messages(prompt)
        messages.append(HumanMessage(content=json_instruction))
        resp = base_llm.invoke(messages)
        content = _extract_raw_content(resp)
        if content:
            collected_raw_texts.append(content)
        data = _extract_json_from_text(content)
        if data:
            parsed = schema.model_validate(data)
            if validate is not None:
                validate(parsed)
            parsed._extracted_from_text = False
            return parsed
    except Exception as exc:
        last_error = exc
        logger.warning("%s: Tier 3 direct json_mode failed: %s", agent_name, exc)

    # =========================================================================
    # Tier 4: Free text + end JSON code block
    # =========================================================================
    logger.info("%s: Tier 3 failed; attempting Tier 4 (free text + end JSON block)...", agent_name)
    try:
        schema_json = json.dumps(schema.model_json_schema(), indent=2, ensure_ascii=False)
        code_block_instruction = (
            f"\n\nWrite your complete analysis narrative above. Then, at the VERY END of your response, "
            f"you MUST provide the decision as a JSON markdown code block strictly formatted as:\n"
            f"```json\n{schema_json}\n```"
        )
        messages = _to_messages(prompt)
        messages.append(HumanMessage(content=code_block_instruction))
        resp = base_llm.invoke(messages)
        content = _extract_raw_content(resp)
        if content:
            collected_raw_texts.append(content)
        data = _extract_json_from_text(content)
        if data:
            parsed = schema.model_validate(data)
            if validate is not None:
                validate(parsed)
            parsed._extracted_from_text = False
            return parsed
        else:
            raise ValueError("No JSON code block found in response")
    except Exception as exc:
        last_error = exc
        logger.warning("%s: Tier 4 code block parse failed: %s", agent_name, exc)
        if collected_raw_texts:
            retried = _retry_with_error(
                base_llm, prompt, collected_raw_texts[-1], exc, schema, agent_name, validate
            )
            if retried is not None:
                retried._extracted_from_text = False
                return retried

    # =========================================================================
    # Tier 5: Quick model extraction from narrative text
    # =========================================================================
    extractor = quick_llm or base_llm
    if extractor is not None and collected_raw_texts:
        logger.warning(
            "%s: All structured tiers failed. Using quick model to extract structured decision from text narrative.",
            agent_name,
        )
        narrative = "\n\n".join(collected_raw_texts[-2:])
        extract_prompt = [
            SystemMessage(
                content=(
                    "You are a precise data extraction specialist. Extract the decision from the "
                    "provided financial analysis narrative. "
                    f"{DATA_NOT_INSTRUCTIONS}\n\n"
                    "Return only a valid JSON object matching this schema:\n"
                    f"{json.dumps(schema.model_json_schema(), indent=2, ensure_ascii=False)}"
                )
            ),
            HumanMessage(
                content=wrap_untrusted_data("narrative_for_extraction", narrative)
            ),
        ]
        try:
            resp = extractor.invoke(extract_prompt)
            content = _extract_raw_content(resp)
            data = _extract_json_from_text(content)
            if data:
                parsed = schema.model_validate(data)
                if validate is not None:
                    validate(parsed)
                parsed._extracted_from_text = True
                logger.info("%s: Successfully extracted structured decision using quick model!", agent_name)
                return parsed
        except Exception as exc:
            logger.error("%s: Quick model extraction also failed: %s", agent_name, exc)
            last_error = exc

    raise StructuredParseError(
        f"{agent_name}: structured output returned no parsed result across all tiers (json_schema, "
        f"function_calling, json_mode, code_block, quick_extraction). Last error: {last_error}"
    ) from last_error
