"""Optional pre-run news collection hook for the TradingAgents CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from tradingagents.dataflows.news_cache import NEWS_CACHE_VERSION
from tradingagents.default_config import _coerce

_NEWS_CONSUMING_ANALYSTS = {"news", "sentiment", "social"}


def should_collect_news(flags: dict | None, config: dict | None) -> bool:
    """Resolve whether to pre-collect news before analysis.

    Precedence: CLI ``--collect-news``/``--no-collect-news`` >
    ``TRADINGAGENTS_COLLECT_NEWS`` env var > ``config["collect_news_before_run"]`` (default False).
    """
    flags = flags or {}
    if flags.get("collect_news") is not None:
        return bool(flags["collect_news"])
    env_val = os.environ.get("TRADINGAGENTS_COLLECT_NEWS")
    if env_val is not None and env_val != "":
        return bool(_coerce(env_val, False))
    return bool((config or {}).get("collect_news_before_run", False))


def news_cache_file(cache_dir: str | Path, ticker: str, analysis_date: str) -> Path:
    return Path(cache_dir).expanduser() / "news" / f"{ticker.upper()}_{analysis_date}.json"


def has_valid_news_cache(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and "content" in data and data.get("version") == NEWS_CACHE_VERSION
    except Exception:
        return False


def prefetch_news_if_needed(
    ticker: str,
    analysis_date: str,
    cache_dir: str | Path,
    *,
    aliases: list[str] | None = None,
    selected_analysts: list[str] | None = None,
    from_cache: bool = False,
) -> tuple[str, Path]:
    """Run ``cli.collect_news`` in an isolated subprocess if no valid cache exists yet.

    Returns ``(status, cache_path)`` where ``status`` is one of:
    ``"skipped_from_cache"``, ``"skipped_no_news_analyst"``, ``"cache_hit"``, ``"collected"``.
    Raises ``RuntimeError`` if the collector subprocess exits non-zero.
    """
    cache_root = Path(cache_dir).expanduser()
    target = news_cache_file(cache_root, ticker, analysis_date)

    if from_cache:
        return "skipped_from_cache", target
    if selected_analysts is not None and not (_NEWS_CONSUMING_ANALYSTS & set(selected_analysts)):
        return "skipped_no_news_analyst", target
    if has_valid_news_cache(target):
        return "cache_hit", target

    cmd = [
        sys.executable,
        "-m",
        "cli.collect_news",
        ticker.upper(),
        analysis_date,
        "--out",
        str(cache_root),
    ]
    for alias in aliases or []:
        cmd.extend(["--alias", alias])

    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"SEC_USER_AGENT", "SEC_EDGAR_USER_AGENT"}
    }
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        raise RuntimeError(detail)
    return "collected", target
