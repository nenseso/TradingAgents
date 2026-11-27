"""Report-only records of retrieval activity."""

from __future__ import annotations

import json
import re
import unicodedata
from collections.abc import Sequence
from datetime import UTC, datetime
from urllib.parse import unquote_plus

_ANALYST_ORDER = {"market": 0, "social": 1, "news": 2, "fundamentals": 3}
_SECRET_NAMES = r"api[_-]?key|(?:access[_-]?)?token|secret|password"
_SECRET_KEY = re.compile(_SECRET_NAMES, re.I)
_URL_USERINFO = re.compile(r"(\b[a-z][a-z0-9+.-]*://)[^\s/@?#\"']+@", re.I)
_BEARER = re.compile(r"(\bauthorization[\"']?\s*[:=]\s*[\"']?\s*bearer\s+)[^\s,;\"'<>]+", re.I)
_QUERY_PAIR = re.compile(r"([?&])([^\s?&=/#]+)=([^\s&#\"'<>]*)")
_SECRET = re.compile(
    rf"(\b(?:{_SECRET_NAMES})[\"']?\s*[:=]\s*)"
    r"""(?:\[REDACTED\]|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^\s&#,;\]}"'<>]+)""",
    re.I,
)
_UNAVAILABLE = re.compile(
    r"^\s*(?:DATA_UNAVAILABLE:|NO_DATA_AVAILABLE:|"
    r"<(?:(?:stocktwits|reddit)\s+)?unavailable\b|"
    r"(?:Market Breadth\s*\([^\n]+\):\s*)?Data (?:is )?(?:not available|unavailable)\b|"
    r"(?:Official (?:event )?)?Calendar unavailable\b|"
    r"(?:Market Breadth |VIX )?indicator unavailable\b|"
    r"VIX(?: \(VIXCLS\))? data (?:not available|unavailable)\b|"
    r"ETF fundamentals unavailable\b|No data available\b|"
    r"(?:Metric reconciliation|SEC earnings release) disabled\b|"
    r"Polymarket data (?:is currently )?(?:not available|unavailable)\b|"
    r"Prediction-market odds are withheld\b|"
    r"unavailable from FRED\b|No open prediction markets matched\b|N/A\s*:\s*Not a trading day\b)",
    re.I | re.M,
)
_ERROR = re.compile(
    r"^(?:Metric comparison invalid:|Provide both metric observations\b|"
    r"start_date .+ (?:is not a date|is after end_date)\b|Indicator .+ is not supported\b)",
    re.I,
)
_SOURCE = re.compile(r"^\s*(?:[-*]\s+)?(?:\*\*)?(?:Reddit )?source(?:\*\*)?:[ \t]*(?:\*\*)?([^\n]+)", re.I | re.M)


def sanitize_audit_text(text: str, max_len: int = 200) -> str:
    """Redact credentials before truncating and flattening text for storage."""
    text = "".join(" " if unicodedata.category(char).startswith("C") else char for char in text)
    text = _URL_USERINFO.sub(r"\1[REDACTED]@", text)
    text = _QUERY_PAIR.sub(
        lambda match: f"{match[1]}{match[2]}=[REDACTED]"
        if _SECRET_KEY.fullmatch(unquote_plus(match[2])) else match[0],
        text,
    )
    text = _BEARER.sub(r"\1[REDACTED]", text)
    text = _SECRET.sub(r"\1[REDACTED]", text)
    text = " ".join(text.split())
    return text if len(text) <= max_len else text[:max_len - 1] + "…"


def _safe_args(value):
    if isinstance(value, dict):
        return {
            key: "[REDACTED]" if _SECRET_KEY.fullmatch(key) else _safe_args(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_safe_args(item) for item in value]
    if isinstance(value, str):
        return sanitize_audit_text(value)
    return value


def _audit_text(payload) -> str:
    if isinstance(payload, list):
        return "\n".join(
            item["text"] for item in payload
            if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str)
        ).strip()
    if not isinstance(payload, str):
        return ""
    text = payload.strip()
    if text.lower() in {"", "none", "null", "true", "false", "unknown", "n/a", "{}", "[]"}:
        return ""
    if text[0] in "[{":
        try:
            return _audit_text(json.loads(text))
        except ValueError:
            pass  # Ordinary text can also begin with a bracket.
    return text


def _record(
    analyst: str, analyst_key: str, round_idx: int, call_id: str, tool_name: str, origin: str,
    args: dict, payload, *, source=None, error=False, empty_unavailable=False,
) -> dict:
    text = _audit_text(payload)
    unavailable = _UNAVAILABLE.search(text)
    if error or _ERROR.match(text):
        status, note = "error", text or "Tool execution returned an error."
    elif unavailable is not None:
        status, note = "unavailable", text[unavailable.start():].lstrip().splitlines()[0]
    elif empty_unavailable and (payload is None or isinstance(payload, str) and not payload.strip()):
        status, note = "unavailable", "No result was returned."
    else:
        status, note = ("ok" if text else "unknown"), ""
    if not isinstance(source, str) or not source.strip():
        matched = _SOURCE.search(text) if status == "ok" else None
        source = matched.group(1) if matched is not None else "unknown"
    return {
        "analyst": analyst, "analyst_key": analyst_key, "round_idx": round_idx,
        "tool_call_id": call_id, "tool_name": tool_name, "origin": origin, "status": status,
        "source": sanitize_audit_text(source) or "unknown",
        "args_summary": sanitize_audit_text(json.dumps(
            _safe_args(args), ensure_ascii=False, sort_keys=True, default=lambda _: "<non-JSON value>",
        )),
        "error_summary": sanitize_audit_text(note),
        "recorded_at_utc": datetime.now(UTC).isoformat(),
    }


def tool_result_records(spec, round_idx: int, tool_calls: list[dict], messages) -> list[dict]:
    calls = {call["id"]: call for call in tool_calls}
    records = []
    for message in messages:
        call = calls.get(message.tool_call_id)
        if call is None:
            continue
        source = message.artifact.get("source") if isinstance(message.artifact, dict) else None
        records.append(_record(
            spec.agent_node, spec.key, round_idx, message.tool_call_id, call["name"],
            "tool_call", call["args"], message.content, source=source, error=message.status == "error",
        ))
    return records


class PrefetchAudit:
    """Collect this analyst node's own prefetches before returning its update."""

    def __init__(self, analyst: str, analyst_key: str, enabled: bool):
        self.analyst, self.analyst_key, self.enabled = analyst, analyst_key, enabled
        self.records: list[dict] = []

    def add(self, name: str, args: dict, payload, *, origin="fetched", source=None,
            empty_unavailable=False, suffix=""):
        if self.enabled:
            self.records.append(_record(
                self.analyst, self.analyst_key, 0, f"prefetch:{name}{suffix}", name, origin, args, payload,
                source=source, empty_unavailable=empty_unavailable,
            ))

    def shared_news(self, args: dict, payload, metadata, *, reused: bool):
        metadata = metadata or {}
        origin = "state_reused" if reused else ("cache_hit" if metadata.get("is_cached") else "fetched")
        # The cache's own "source" field is just "cache" or "live", not a provider.
        source = metadata.get("vendor") or metadata.get("source")
        self.add("shared_news", args, payload, origin=origin,
                 source=None if source in ("cache", "live") else source)

    def finish(self, update: dict) -> dict:
        if self.records:
            update["tool_audit_records"] = self.records
        return update


def merge_audit_records(existing: list[dict] | None, incoming: list[dict] | None) -> list[dict]:
    """Retain the first committed record for each analyst, round and tool call."""
    distinct = {}
    for row in (*(existing or []), *(incoming or [])):
        key = (row["analyst"], row["round_idx"], row["tool_call_id"])
        distinct.setdefault(key, row)
    return list(distinct.values())


def sort_audit_records(records: Sequence[dict]) -> list[dict]:
    return sorted(records, key=lambda row: (
        _ANALYST_ORDER.get(row["analyst_key"], len(_ANALYST_ORDER)),
        row["round_idx"], row["tool_call_id"], row["analyst"],
    ))
