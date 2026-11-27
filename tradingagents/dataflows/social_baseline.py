"""SQLite history of actual StockTwits observations and dated daily baselines."""
from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.date_window import get_current_date
from tradingagents.dataflows.symbols import safe_ticker_component


def observed_baseline(ticker: str, as_of_date: str, bullish: int, bearish: int) -> str:
    cutoff = date.fromisoformat(as_of_date)
    cfg = get_config()
    if not cfg.get("stocktwits_baseline_enabled", True):
        return "StockTwits baseline disabled."
    if bullish < 0 or bearish < 0:
        raise ValueError("sentiment counts must be nonnegative")
    total = bullish + bearish
    if total == 0:
        return "Baseline unavailable: no sentiment-labeled messages."
    path = Path(cfg.get("stocktwits_database_path") or Path(cfg["data_cache_dir"]) / "stocktwits" / "sentiment.sqlite3")
    path.parent.mkdir(parents=True, exist_ok=True)
    today = get_current_date()
    with sqlite3.connect(path, timeout=10) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS observations (
            id INTEGER PRIMARY KEY, ticker TEXT NOT NULL, sample_date TEXT NOT NULL,
            observed_at TEXT NOT NULL, bullish INTEGER, bearish INTEGER,
            ratio REAL NOT NULL, labeled_count INTEGER NOT NULL,
            created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')))
        """)
        # Migrate only genuine dated legacy observations; never manufacture history.
        legacy = path.parent / (safe_ticker_component(ticker) + ".json")
        db.execute("CREATE TABLE IF NOT EXISTS migrated (filename TEXT PRIMARY KEY)")
        if legacy.exists() and not db.execute("SELECT 1 FROM migrated WHERE filename=?", (str(legacy),)).fetchone():
            try:
                rows = json.loads(legacy.read_text(encoding="utf-8"))
                for row in rows if isinstance(rows, list) else []:
                    try:
                        day = date.fromisoformat(row["date"]).isoformat()
                        observed = date.fromisoformat(row["observed_at"]).isoformat()
                        ratio = float(row["ratio"])
                        count = int(row["labeled_count"])
                        if not 0 <= ratio <= 1 or count <= 0:
                            continue
                    except (ValueError, KeyError, TypeError):
                        continue
                    db.execute("INSERT INTO observations(ticker,sample_date,observed_at,ratio,labeled_count) VALUES(?,?,?,?,?)",
                               (ticker.upper(), day, observed, ratio, count))
                db.execute("INSERT INTO migrated VALUES(?)", (str(legacy),))
            except (ValueError, KeyError, TypeError):
                pass
        # Every current run is retained. Historical queries must not backfill today's observations.
        if as_of_date == today:
            db.execute("INSERT INTO observations(ticker,sample_date,observed_at,bullish,bearish,ratio,labeled_count) "
                       "VALUES(?,?,?,?,?,?,?)", (ticker.upper(), as_of_date, today, bullish, bearish, bullish / total, total))
        history = db.execute("""SELECT sample_date,ratio FROM observations WHERE ticker=? AND id IN (
            SELECT max(id) FROM observations WHERE ticker=? AND observed_at<=? AND sample_date<? GROUP BY sample_date)
            ORDER BY sample_date""", (ticker.upper(), ticker.upper(), as_of_date, as_of_date)).fetchall()
    lines = [f"Labeled bullish ratio: {bullish / total:.1%}; labeled sample={total}."]
    for days in cfg.get("stocktwits_baseline_days", [90, 180]):
        start = cutoff - timedelta(days=days)
        eligible = [(day, ratio) for day, ratio in history if start.isoformat() <= day]
        if (len(eligible) < max(20, days // 4) or
                min((day for day, _ in eligible), default=as_of_date) > (start + timedelta(days=7)).isoformat()):
            lines.append(f"{days}-day baseline unavailable: {len(eligible)} observed days, insufficient coverage.")
            continue
        percentile = sum(value <= bullish / total for _, value in eligible) / len(eligible)
        lines.append(f"{days}-day own-history percentile: {percentile:.1%} ({len(eligible)} sampled days).")
        if days == 180 and (percentile <= .1 or percentile >= .9):
            lines.append("Possible contrarian signal; cannot determine direction by itself.")
    return "\n".join(lines)
