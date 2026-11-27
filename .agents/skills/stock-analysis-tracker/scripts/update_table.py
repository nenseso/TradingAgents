#!/usr/bin/env python3
"""
Helper script to update analysis_summary_table.md with stock analysis results.
"""

from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[4]
TABLE_PATH = WORKSPACE_ROOT / "analysis_summary_table.md"

def update_or_add_entry(ticker: str, data: dict):
    """
    data keys:
      - date: str (e.g. '2026-09-24')
      - rating: str (e.g. 'Overweight')
      - allocation: str (e.g. '0.9x ~ 1.1x')
      - ref_price: str (e.g. '$338.98')
      - action: str (e.g. '分批低吸，禁止追高')
      - entry_zone: str (e.g. '$331.5 / $327.5–$324.1')
      - stop_loss: str (e.g. '$317.5 硬止损')
      - target_price: str (e.g. '$358.8')
      - key_thesis: str (e.g. '毛利突破50%，均线多头，需防范高估值与美债利率')
      - report_link: str (e.g. '[完整研报](...)')
    """
    ticker = ticker.upper()
    if TABLE_PATH.exists():
        with open(TABLE_PATH, encoding="utf-8") as f:
            _ = f.readlines()

    # We will build or update the table rows
    # Look for header line and rows
    pass

if __name__ == "__main__":
    print(f"Table script ready at {TABLE_PATH}")
