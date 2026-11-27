"""Evaluate logged decisions: python scripts/evaluate_track_record.py --help."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tradingagents.track_record import evaluate, read_records, update_summary_html, write_evaluation


def fetch(ticker: str, start: str, end: str):
    import pandas as pd

    from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv
    frame = load_ohlcv(ticker, end)
    return pd.Series(frame["Close"].to_numpy(), index=pd.to_datetime(frame["Date"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", default="runs/track_record.jsonl")
    parser.add_argument("--as-of-date", default=date.today().isoformat())
    parser.add_argument("--recent-n", type=int, default=30)
    parser.add_argument("--output", default="runs/track_record_evaluation.json")
    parser.add_argument("--summary-html", default="analysis_summary_table.html",
                        help="Existing dashboard to update; an empty string disables it")
    args = parser.parse_args()
    result = evaluate(read_records(args.path), fetch, args.as_of_date, args.recent_n)
    write_evaluation(args.output, result)
    if args.summary_html:
        update_summary_html(args.summary_html, result)
    print(json.dumps({k: v for k, v in result.items() if k != "records"}, ensure_ascii=False, indent=2))
    if not result["records"]:
        print("No track records yet; insufficient history for forward returns.")


if __name__ == "__main__":
    main()
