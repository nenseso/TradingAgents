"""Score past ratings from the reports on disk: python scripts/backfill_track_record.py --help."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from datetime import date
from html import escape
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tradingagents.dataflows.files import replace_file  # noqa: E402
from tradingagents.track_record import (  # noqa: E402
    direction_hit,
    direction_warnings,
    forward_returns,
    replace_track_record_section,
    to_date_return,
)

RATINGS = ("Buy", "Overweight", "Hold", "Underweight", "Sell")
_RATING = "|".join(RATINGS)
# "**Rating**: X", "**Rating: X**", "评级：X"; only the head of a file counts, never quoted body text.
LABELLED_RATING = re.compile(rf"^[\s*]*(?:Rating|评级)[\s*]*[:：][\s*]*({_RATING}|PARSE_ERROR)\b", re.I | re.M)
BARE_RATING = re.compile(rf"\s*({_RATING})\s*(?:\n|$)")  # older reports open with the rating alone
FILE_DATE = re.compile(r"^[\s*]*(?:Decision date|Analysis date|Trade date|分析日期|决策日期)[\s*]*[:：][\s*]*(\d{4}-\d{2}-\d{2})",
                       re.I | re.M)
DATED_DIR = re.compile(r"\d{4}-\d{2}-\d{2}")
STAMPED_DIR = re.compile(r"(?P<ticker>.+)_(?P<day>\d{8})_\d{6}")
HEAD_LINES = 20
NOTE = ("样本量小、持有期短（多数运行距今只有几个到十几个交易日），以上结果不构成统计显著的结论，"
        "不能据此判断评级是否系统性偏空或偏多。")


def discover(roots) -> list[tuple[str, str, Path]]:
    """(ticker, directory date, decision file) for both known report layouts, each file once."""
    found: dict[Path, tuple[str, str]] = {}
    for root in map(Path, roots):
        root = root.expanduser()
        for path in root.glob("*/*/reports/final_trade_decision.md"):
            if DATED_DIR.fullmatch(path.parts[-3]):
                found[path.resolve()] = (path.parts[-4], path.parts[-3])
        for path in root.glob("reports/*/5_portfolio/decision.md"):
            match = STAMPED_DIR.fullmatch(path.parts[-3])
            if match:
                day = match["day"]
                found[path.resolve()] = (match["ticker"], f"{day[:4]}-{day[4:6]}-{day[6:]}")
    return [(ticker, day, path) for path, (ticker, day) in sorted(found.items())]


def parse_report(text: str) -> tuple[str | None, str | None, str | None]:
    """(rating, rating_format, file_date). A rating that is not stated is never inferred."""
    head = "\n".join(text.splitlines()[:HEAD_LINES])
    file_date = FILE_DATE.search(head)
    file_date = file_date[1] if file_date else None
    labelled = LABELLED_RATING.search(head)
    if labelled:
        rating = labelled[1]
        return (rating if rating == "PARSE_ERROR" else rating.title()), "labelled", file_date
    bare = BARE_RATING.match(text.lstrip("﻿"))
    return (bare[1].title(), "bare_first_line", file_date) if bare else (None, None, file_date)


def build_records(roots, benchmarks) -> list[dict]:
    groups: dict[tuple, dict] = {}
    for ticker, folder_date, path in discover(roots):
        warnings = []
        try:
            rating, rating_format, file_date = parse_report(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError) as exc:
            rating, rating_format, file_date = None, None, None
            warnings.append(f"report unreadable: {type(exc).__name__}")
        as_of = folder_date
        if file_date and file_date != folder_date:
            warnings.append(f"folder date {folder_date} differs from the date in the file {file_date}; using the file")
            as_of = file_date
        parsed = rating in RATINGS
        key = (ticker.upper(), as_of, rating if parsed else "UNPARSED")
        if key in groups:
            groups[key]["report_paths"].append(str(path))
            groups[key]["warnings"].extend(w for w in warnings if w not in groups[key]["warnings"])
            continue
        reason = (None if parsed else "report rating is PARSE_ERROR" if rating == "PARSE_ERROR"
                  else warnings[0] if warnings else "no stated rating found in the report")
        groups[key] = {
            "ticker": ticker, "as_of_date": as_of, "rating": rating if parsed else None,
            "rating_format": rating_format, "action": "unknown",
            "status": "OK" if parsed else "UNPARSED", "reason": reason,
            "benchmark": benchmarks[0], "benchmarks": list(benchmarks), "source": "backfill",
            "report_paths": [str(path)], "warnings": warnings}
    records = sorted(groups.values(), key=lambda r: (r["as_of_date"], r["ticker"]))
    for record in records:
        record["report_paths"].sort()
        record["run_id"] = hashlib.sha256("|".join(record["report_paths"]).encode()).hexdigest()[:16]
    return records


def score(record: dict, closes_for, benchmarks, as_of_date: str) -> dict:
    """Attach ``forward``: entry, to-date and 5/20/60-day results, each with excess per benchmark."""
    if record["status"] != "OK":
        return {"status": "not_scored", "reason": record["reason"]}
    try:
        closes = closes_for(record["ticker"])
    except Exception as exc:
        return {"status": "unavailable", "reason": f"{type(exc).__name__}: {str(exc)[:160]}"}
    series, excess_reason = {}, {}
    for name in benchmarks:
        if name.upper() == record["ticker"].upper():
            excess_reason[name] = "ticker is the benchmark itself"
            continue
        try:
            series[name] = closes_for(name)
        except Exception as exc:
            excess_reason[name] = f"benchmark price unavailable ({type(exc).__name__})"
    empty = closes.iloc[0:0]
    results = {name: to_date_return(record, closes, series.get(name, empty), as_of_date) for name in benchmarks}
    base = next(iter(results.values())) if results else to_date_return(record, closes, empty, as_of_date)
    to_date = {k: v for k, v in base.items() if not k.startswith("excess")}
    horizons = {n: {"status": "pending", "excess_return": {}} for n in ("5", "20", "60")}
    forward = {"status": to_date["status"], "to_date": to_date, "horizons": horizons,
               "excess_return": {}, "direction_hit": {}, "excess_reason": excess_reason}
    for name in benchmarks:
        if name not in series:
            forward["excess_return"][name] = None
            forward["direction_hit"][name] = None
            for horizon in horizons.values():
                horizon["excess_return"][name] = None
            continue
        excess = results[name].get("excess_return")
        if to_date["status"] == "complete" and excess is None:
            forward["excess_reason"][name] = "benchmark lacks matching session closes"
        forward["excess_return"][name] = excess
        forward["direction_hit"][name] = None if excess is None else direction_hit(record["rating"], excess)
        for n, result in forward_returns(record, closes, series[name], as_of_date).items():
            horizon = horizons[n]
            if result["status"] == "complete":
                horizon.update(status="complete", **{k: result[k] for k in ("return", "entry_date", "exit_date")})
                horizon["excess_return"][name] = result["excess_return"]
            else:
                horizon["excess_return"][name] = None
                if horizon["status"] != "complete":
                    horizon.update(status=result["status"], reason=result.get("reason"))
    if to_date["status"] != "complete":
        forward["reason"] = to_date["reason"]
    return forward


def by_rating(records, benchmarks) -> dict:
    stats = {}
    scored = [r for r in records if r["forward"]["status"] == "complete"]
    for rating in RATINGS:
        rows = [r for r in scored if r["rating"] == rating]
        if not rows:
            continue
        stats[rating] = {"samples": len(rows)}
        for name in benchmarks:
            values = [r["forward"]["excess_return"][name] for r in rows
                      if r["forward"]["excess_return"].get(name) is not None]
            hits = [r["forward"]["direction_hit"][name] for r in rows
                    if r["forward"]["direction_hit"].get(name) is not None]
            stats[rating][name] = {"observations": len(values),
                                   "mean_excess_return": sum(values) / len(values) if values else None,
                                   "hits": sum(hits), "hit_observations": len(hits)}
    return stats


def pct(value, signed=True) -> str:
    return "n/a" if value is None else f"{value:{'+' if signed else ''}.2%}"


def hit_cell(hit) -> str:
    return "–" if hit is None else "✓" if hit else "✗"


def horizon_cell(record, n, benchmarks) -> str:
    result = record["forward"].get("horizons", {}).get(n)
    if record["forward"]["status"] not in ("complete", "pending"):
        return record["forward"]["status"]
    if not result or result["status"] != "complete":
        return (result or {}).get("status", "pending")
    excess = " / ".join(f"{name} {pct(result['excess_return'].get(name))}" for name in benchmarks)
    return f"{pct(result['return'])} ({excess})"


def table_rows(records, benchmarks) -> list[list[str]]:
    rows = []
    for record in records:
        forward, to_date = record["forward"], record["forward"].get("to_date") or {}
        done = forward["status"] == "complete"
        rows.append([
            record["ticker"], record["as_of_date"], record["rating"] or record["status"],
            to_date.get("entry_date", "–") if done else "–",
            f"{to_date['entry_price']:.2f}" if done else "–",
            f"{pct(to_date['return'])} / {to_date['trading_days']}d" if done else forward["status"],
            *[pct(forward["excess_return"].get(name)) if done else "–" for name in benchmarks],
            horizon_cell(record, "5", benchmarks), horizon_cell(record, "20", benchmarks),
            " / ".join(f"{name} {hit_cell(forward.get('direction_hit', {}).get(name))}" for name in benchmarks)
            if done else "–"])
    return rows


def headers(benchmarks) -> list[str]:
    return (["代码", "分析日期", "评级", "入场日", "入场价", "至今收益 / 交易日"]
            + [f"超额 vs {name}" for name in benchmarks] + ["5日", "20日", "方向命中"])


def markdown_table(head, rows) -> str:
    def line(row):
        return "| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |"
    return "\n".join([line(head), line(["---"] * len(head)), *map(line, rows)])


def rating_rows(stats, benchmarks) -> tuple[list[str], list[list[str]]]:
    head = (["评级", "样本数"] + [f"平均超额 vs {name}" for name in benchmarks]
            + [f"命中率 vs {name}" for name in benchmarks])
    rows = []
    for rating, entry in stats.items():
        hits = [f"{entry[n]['hits']}/{entry[n]['hit_observations']} ({entry[n]['hits'] / entry[n]['hit_observations']:.0%})"
                if entry[n]["hit_observations"] else "n/a (Hold 不计命中)" if rating == "Hold" else "n/a"
                for n in benchmarks]
        rows.append([rating, entry["samples"], *[pct(entry[n]["mean_excess_return"]) for n in benchmarks], *hits])
    return head, rows


def summarize(records, benchmarks, as_of_date, warnings) -> str:
    stats = by_rating(records, benchmarks)
    parsed = [r for r in records if r["status"] == "OK"]
    skipped = [r for r in records if r["forward"]["status"] != "complete"]
    distribution = Counter(r["rating"] for r in parsed)
    lines = [f"# 历史评级回填打分（截至 {as_of_date}）", "",
             f"报告 {len(records)} 条（可解析 {len(parsed)}，无法解析 {len(records) - len(parsed)}）；"
             f"入场价为分析日之后的第一个收盘价，基准：{', '.join(benchmarks)}。", "",
             "## 按评级汇总（至今收益）", "", markdown_table(*rating_rows(stats, benchmarks)), "",
             "## 方向分布", "",
             "、".join(f"{rating}: {count}" for rating, count in distribution.most_common()) or "无",
             "", *[f"- {w}" for w in warnings], "",
             "## 每条运行", "",
             markdown_table(headers(benchmarks), table_rows(records, benchmarks)), ""]
    if skipped:
        lines += ["## 未参与打分", "", *[
            f"- {r['ticker']} {r['as_of_date']} {r['rating'] or r['status']}: "
            f"{r['forward'].get('reason') or r['forward']['status']}" for r in skipped], ""]
    gaps = [f"- {r['ticker']} {r['as_of_date']} vs {name}: {why}" for r in records
            for name, why in r["forward"].get("excess_reason", {}).items()
            if r["forward"]["status"] == "complete"]
    if gaps:
        lines += ["## 缺少超额收益的项", "", *gaps, ""]
    lines += ["## 说明", "", NOTE, ""]
    return "\n".join(lines)


def dashboard_fragment(records, benchmarks, as_of_date, warnings) -> str:
    stats = by_rating(records, benchmarks)
    def table(head, rows):
        return ("<table><tr>" + "".join(f"<th>{escape(h)}</th>" for h in head) + "</tr>"
                + "".join("<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>"
                          for row in rows) + "</table>")
    return ('<!-- TRACK_RECORD_START --><section id="track-record"><h2>历史评级回填打分</h2>'
            f"<p>截至 {escape(as_of_date)}；入场价为分析日之后的第一个收盘价；基准：{escape(', '.join(benchmarks))}。</p>"
            f"<h3>按评级汇总（至今收益）</h3>{table(*rating_rows(stats, benchmarks))}"
            + "".join(f"<p>{escape(w)}</p>" for w in warnings)
            + f"<h3>每条运行</h3>{table(headers(benchmarks), table_rows(records, benchmarks))}"
            f"<p>{escape(NOTE)}</p></section><!-- TRACK_RECORD_END -->")


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records)
    replace_file(path, lambda temp: Path(temp).write_text(body, encoding="utf-8"))


def make_closes_for(as_of_date: str):
    import pandas as pd

    from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv
    cache: dict[str, object] = {}

    def closes_for(ticker: str):
        if ticker not in cache:
            try:
                # fill_gaps=False: a session the vendor never reported stays missing instead of carrying a price forward
                frame = load_ohlcv(ticker, as_of_date, fill_gaps=False)
                cache[ticker] = pd.Series(frame["Close"].to_numpy(), index=pd.to_datetime(frame["Date"]))
            except Exception as exc:
                cache[ticker] = exc
        if isinstance(cache[ticker], Exception):
            raise cache[ticker]
        return cache[ticker]
    return closes_for


def run(sources, output, as_of_date, benchmarks, summary_md, summary_html, closes_for) -> str:
    date.fromisoformat(as_of_date)
    records = build_records(sources, benchmarks)
    for record in records:
        record["forward"] = score(record, closes_for, benchmarks, as_of_date)
    write_jsonl(Path(output), records)
    scored = [r for r in records if r["status"] == "OK"]
    warnings = direction_warnings(scored, len(scored))
    summary = summarize(records, benchmarks, as_of_date, warnings)
    if summary_md:
        Path(summary_md).parent.mkdir(parents=True, exist_ok=True)
        replace_file(summary_md, lambda temp: Path(temp).write_text(summary, encoding="utf-8"))
    if summary_html and not Path(summary_html).exists():
        print(f"Dashboard not found, not updated: {summary_html}", file=sys.stderr)
    elif summary_html:
        backup = Path(f"{summary_html}.bak")
        if not backup.exists():  # keep the copy from before the first rewrite
            shutil.copy2(summary_html, backup)
        replace_track_record_section(summary_html, dashboard_fragment(records, benchmarks, as_of_date, warnings))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append",
                        help="Report root (repeatable); default ~/.tradingagents/logs and ./reports")
    parser.add_argument("--output", default="runs/track_record_backfill.jsonl")
    parser.add_argument("--as-of-date", default=date.today().isoformat())
    parser.add_argument("--benchmarks", default="QQQ,SPY")
    parser.add_argument("--summary-md", default="runs/track_record_backfill_summary.md")
    parser.add_argument("--summary-html", default="analysis_summary_table.html",
                        help="Existing dashboard to update; an empty string disables it")
    args = parser.parse_args()
    sources = args.source or ["~/.tradingagents/logs", str(REPO / "reports")]
    benchmarks = [b.strip().upper() for b in args.benchmarks.split(",") if b.strip()]
    print(run(sources, args.output, args.as_of_date, benchmarks, args.summary_md, args.summary_html,
              make_closes_for(args.as_of_date)))


if __name__ == "__main__":
    main()
