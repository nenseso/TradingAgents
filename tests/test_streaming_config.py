"""Tests for configurable LLM streaming output.

Streaming is a cross-provider knob: when enabled, it forwards ``streaming=True``
to the underlying chat client so HTTP requests send ``stream: true`` over SSE.
This prevents gateway / reverse-proxy idle timeouts (e.g. Cloudflare HTTP 524)
on long-running reasoning model generations.
"""

from __future__ import annotations

import importlib

import pytest

from tradingagents.llm_clients.factory import create_llm_client


@pytest.mark.unit
class TestStreamingForwarding:
    @pytest.mark.parametrize(
        "provider,model",
        [
            ("openai", "gpt-4.1"),
            ("anthropic", "claude-sonnet-5"),
            ("google", "gemini-3.5-flash"),
            ("deepseek", "deepseek-chat"),
        ],
    )
    def test_streaming_reaches_client_when_enabled(self, provider, model):
        llm = create_llm_client(
            provider=provider, model=model, streaming=True, api_key="placeholder"
        ).get_llm()
        assert getattr(llm, "streaming", False) is True

    def test_streaming_omitted_leaves_default_false(self):
        llm = create_llm_client(
            provider="openai", model="gpt-4.1", api_key="placeholder"
        ).get_llm()
        assert getattr(llm, "streaming", False) is False

    def test_openai_compatible_payload_has_stream_flag(self):
        llm = create_llm_client(
            provider="openai_compatible",
            model="gpt-5.6-sol",
            base_url="https://example.com/v1",
            streaming=True,
            api_key="placeholder",
        ).get_llm()
        payload = llm._get_request_payload(["test message"])
        assert payload.get("stream") is True


@pytest.mark.unit
class TestStreamingEnvOverlay:
    @pytest.mark.parametrize("raw,expected", [("true", True), ("1", True), ("yes", True), ("false", False), ("0", False)])
    def test_env_sets_streaming(self, monkeypatch, raw, expected):
        import tradingagents.default_config as dc
        monkeypatch.setenv("TRADINGAGENTS_STREAMING", raw)
        importlib.reload(dc)
        assert dc.DEFAULT_CONFIG["streaming"] is expected
        monkeypatch.delenv("TRADINGAGENTS_STREAMING", raising=False)
        importlib.reload(dc)

    def test_default_streaming_is_false(self, monkeypatch):
        import tradingagents.default_config as dc
        monkeypatch.delenv("TRADINGAGENTS_STREAMING", raising=False)
        importlib.reload(dc)
        assert dc.DEFAULT_CONFIG["streaming"] is False


@pytest.mark.unit
class TestProviderKwargsStreaming:
    """build_llm_kwargs forwards streaming=True when enabled, or omits it."""

    def _kwargs_for(self, streaming):
        from tradingagents.llm_clients.factory import build_llm_kwargs
        return build_llm_kwargs({"llm_provider": "openai", "streaming": streaming})

    def test_streaming_true_forwarded(self):
        assert self._kwargs_for(True).get("streaming") is True

    def test_streaming_false_omitted(self):
        assert "streaming" not in self._kwargs_for(False)

    def test_streaming_none_omitted(self):
        assert "streaming" not in self._kwargs_for(None)

