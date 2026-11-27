"""Offline regression tests for scripts/collect_news.py."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_collector():
    path = ROOT / "scripts" / "collect_news.py"
    spec = importlib.util.spec_from_file_location("collect_news", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    sys.modules["collect_news"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.unit
def test_collect_news_default_paths_stay_outside_repo(monkeypatch, tmp_path):
    custom_dir = tmp_path / "collector-state"
    monkeypatch.setenv("TRADINGAGENTS_NEWS_COLLECTOR_DIR", str(custom_dir))
    mod = _load_collector()
    state_dir = mod.DEFAULT_STATE_DIR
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
