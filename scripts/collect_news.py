#!/usr/bin/env python3
"""CLI wrapper for ``cli.collect_news`` so ``python scripts/collect_news.py`` keeps working."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if (_REPO / "cli").is_dir() and str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from cli.collect_news import REPO, default_state_dir, main, selftest  # noqa: E402

DEFAULT_STATE_DIR = default_state_dir()

__all__ = ["DEFAULT_STATE_DIR", "REPO", "default_state_dir", "main", "selftest"]

if __name__ == "__main__":
    main()
