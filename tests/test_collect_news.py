"""Offline regression tests for cli/collect_news.py, scripts/collect_news.py, and CLI news prefetch."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import typer
from typer.testing import CliRunner

from cli import main as cli_main, news_prefetch, run as cli_run
from cli.models import AnalystType
from tradingagents.dataflows.news_cache import NEWS_CACHE_VERSION

ROOT = Path(__file__).resolve().parents[1]


def _load_script_wrapper():
    path = ROOT / "scripts" / "collect_news.py"
    spec = importlib.util.spec_from_file_location("collect_news_wrapper", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules["collect_news_wrapper"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.unit
def test_collect_news_default_paths_stay_outside_repo(monkeypatch, tmp_path):
    custom_dir = tmp_path / "collector-state"
    monkeypatch.setenv("TRADINGAGENTS_NEWS_COLLECTOR_DIR", str(custom_dir))
    mod = _load_script_wrapper()
    state_dir = mod.default_state_dir()
    assert mod.REPO == ROOT
    assert state_dir == custom_dir
    assert ROOT not in state_dir.parents


@pytest.mark.unit
def test_collect_news_selftest_passes_offline():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "collect_news.py"), "--selftest"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "selftest ok:" in proc.stdout


@pytest.mark.unit
def test_should_collect_news_precedence(monkeypatch):
    monkeypatch.delenv("TRADINGAGENTS_COLLECT_NEWS", raising=False)
    assert news_prefetch.should_collect_news({}, {}) is False
    assert news_prefetch.should_collect_news({}, {"collect_news_before_run": True}) is True

    monkeypatch.setenv("TRADINGAGENTS_COLLECT_NEWS", "true")
    assert news_prefetch.should_collect_news({}, {"collect_news_before_run": False}) is True
    assert news_prefetch.should_collect_news({"collect_news": False}, {}) is False

    monkeypatch.setenv("TRADINGAGENTS_COLLECT_NEWS", "false")
    assert news_prefetch.should_collect_news({}, {"collect_news_before_run": True}) is False
    assert news_prefetch.should_collect_news({"collect_news": True}, {}) is True


@pytest.mark.unit
def test_prefetch_skips_when_valid_cache_exists_or_not_needed(monkeypatch, tmp_path):
    def _forbid(*args, **kwargs):
        raise AssertionError("Subprocess must not be called when skipping or on cache hit")

    monkeypatch.setattr(news_prefetch.subprocess, "run", _forbid)

    status, _ = news_prefetch.prefetch_news_if_needed(
        "NVDA", "2026-11-28", tmp_path, selected_analysts=["news"], from_cache=True
    )
    assert status == "skipped_from_cache"

    status, _ = news_prefetch.prefetch_news_if_needed(
        "NVDA", "2026-11-28", tmp_path, selected_analysts=["market", "fundamentals"]
    )
    assert status == "skipped_no_news_analyst"

    cache_file = news_prefetch.news_cache_file(tmp_path, "NVDA", "2026-11-28")
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps({"version": NEWS_CACHE_VERSION, "content": "# cached news"}),
        encoding="utf-8",
    )
    status, returned = news_prefetch.prefetch_news_if_needed(
        "NVDA", "2026-11-28", tmp_path, selected_analysts=["market", "news"]
    )
    assert status == "cache_hit"
    assert returned == cache_file


@pytest.mark.unit
def test_prefetch_invokes_collector_subprocess_and_scrubs_sec_env(monkeypatch, tmp_path):
    monkeypatch.setenv("SEC_USER_AGENT", "private@example.com")
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "private@example.com")
    seen: dict = {}

    def _fake_run(cmd, *, env, capture_output, text, check):
        seen["cmd"] = cmd
        seen["env"] = env
        return SimpleNamespace(returncode=0, stdout='{"chars": 1000}', stderr="")

    monkeypatch.setattr(news_prefetch.subprocess, "run", _fake_run)
    status, target = news_prefetch.prefetch_news_if_needed(
        "nvda",
        "2026-11-28",
        tmp_path,
        aliases=["TSM=TSMC"],
        selected_analysts=["market", "news"],
    )
    assert status == "collected"
    assert target == tmp_path / "news" / "NVDA_2026-11-28.json"
    assert seen["cmd"] == [
        sys.executable,
        "-m",
        "cli.collect_news",
        "NVDA",
        "2026-11-28",
        "--out",
        str(tmp_path),
        "--alias",
        "TSM=TSMC",
    ]
    assert "SEC_USER_AGENT" not in seen["env"]
    assert "SEC_EDGAR_USER_AGENT" not in seen["env"]


@pytest.mark.unit
def test_cli_collect_news_flag_forwarded_and_aborts_before_graph_on_failure(monkeypatch, tmp_path):
    captured: dict = {}

    def _fake_run_analysis(checkpoint=None, portfolio=None, flags=None):
        captured["flags"] = flags

    monkeypatch.setattr(cli_main, "run_analysis", _fake_run_analysis)
    monkeypatch.setattr(
        "tradingagents.dataflows.reference_price.market_session_state",
        lambda: {"is_open": False, "et_time": ""},
    )

    runner = CliRunner()
    res = runner.invoke(
        cli_main.app,
        [
            "--ticker", "NVDA",
            "--date", "2026-11-28",
            "--collect-news",
            "--news-alias", "NVDA=Nvidia",
        ],
    )
    assert res.exit_code == 0, res.output
    assert captured["flags"]["collect_news"] is True
    assert captured["flags"]["news_alias"] == ["NVDA=Nvidia"]

    # When pre-collection fails inside run_analysis, abort cleanly before instantiating TradingAgentsGraph.
    monkeypatch.setattr(cli_run.sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(
        cli_run,
        "get_user_selections",
        lambda flags: {
            "ticker": "NVDA",
            "analysis_date": "2026-11-28",
            "analysts": [AnalystType.MARKET, AnalystType.NEWS],
            "quick_think_llm": "q",
            "deep_think_llm": "d",
            "backend_url": None,
            "llm_provider": "openai",
            "output_language": "zh-CN",
        },
    )
    monkeypatch.setattr(
        cli_run,
        "prefetch_news_if_needed",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("synthetic RSS failure")),
    )

    def _forbid_graph(*args, **kwargs):
        raise AssertionError("TradingAgentsGraph must not be constructed if news pre-collection fails")

    monkeypatch.setattr(cli_run, "TradingAgentsGraph", _forbid_graph)

    with pytest.raises(typer.Exit) as exc:
        cli_run.run_analysis(flags={"collect_news": True})
    assert exc.value.exit_code == 1
