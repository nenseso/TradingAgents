"""Append-only decision history and forward-return evaluation."""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from datetime import date
from functools import cache
from pathlib import Path

from tradingagents.dataflows.files import locked, replace_file


def config_hash(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]


@cache
def code_hash() -> str:
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py"), key=lambda p: p.relative_to(root).as_posix()):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()[:16]


@cache
def code_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "describe", "--always", "--dirty"], cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, check=True, timeout=2,
        ).stdout.strip() or None
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def append_record(path: str | Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A retry of the same completed state is idempotent, reruns have a new run_id.
    with locked(path):
        existing = read_records(path)
        if record.get("run_id") and any(r.get("run_id") == record["run_id"] for r in existing):
            return
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def read_records(path: str | Path) -> list[dict]:
    path = Path(path)
    records = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                if isinstance(row, dict):
                    records.append(row)
            except ValueError:
                continue
    return records


def _clean_closes(series, cutoff):
    import pandas as pd
    series = series.copy()
    series.index = pd.to_datetime(series.index).tz_localize(None).normalize()
    series = series[~series.index.duplicated(keep="last")].sort_index().dropna()
    return series[series.index <= pd.Timestamp(cutoff)]


def forward_returns(record: dict, closes, benchmark, as_of_date: str) -> dict:
    """Enter at first close AFTER the decision, matching backtest execution."""
    import pandas as pd
    cutoff = pd.Timestamp(as_of_date)
    stock, bench = _clean_closes(closes, cutoff), _clean_closes(benchmark, cutoff)
    stock = stock[stock.index > pd.Timestamp(record["as_of_date"])]
    results = {}
    for horizon in (5, 20, 60):
        if len(stock) <= horizon or stock.iloc[0] <= 0:
            results[str(horizon)] = {"status": "pending", "reason": "insufficient trading history"}
            continue
        start, end = stock.index[0], stock.index[horizon]
        aligned = bench.reindex([start, end])
        if aligned.isna().any() or aligned.iloc[0] <= 0:
            results[str(horizon)] = {"status": "unavailable", "reason": "benchmark lacks matching session closes"}
            continue
        raw = float(stock.iloc[horizon] / stock.iloc[0] - 1)
        excess = raw - float(aligned.iloc[-1] / aligned.iloc[0] - 1)
        results[str(horizon)] = {"status": "complete", "return": raw, "excess_return": excess,
                                "entry_date": start.date().isoformat(), "exit_date": end.date().isoformat()}
    return results


def to_date_return(record: dict, closes, benchmark, as_of_date: str) -> dict:
    """Return from the first close after the decision to the latest close on or before ``as_of_date``.

    Status is "complete" once the stock has at least one session after entry; the excess
    return is None (with ``excess_reason``) when ``benchmark`` lacks either session close.
    """
    import pandas as pd
    cutoff = pd.Timestamp(as_of_date)
    stock = _clean_closes(closes, cutoff)
    stock = stock[stock.index > pd.Timestamp(record["as_of_date"])]
    if stock.empty or stock.iloc[0] <= 0:
        return {"status": "pending", "reason": "no usable close after the decision date"}
    if len(stock) < 2:
        return {"status": "pending", "reason": "entry session is the latest close"}
    start, end = stock.index[0], stock.index[-1]
    result = {"status": "complete", "entry_date": start.date().isoformat(),
              "entry_price": float(stock.iloc[0]), "exit_date": end.date().isoformat(),
              "exit_price": float(stock.iloc[-1]), "trading_days": len(stock) - 1,
              "return": float(stock.iloc[-1] / stock.iloc[0] - 1)}
    aligned = _clean_closes(benchmark, cutoff).reindex([start, end])
    if aligned.isna().any() or aligned.iloc[0] <= 0:
        return {**result, "excess_return": None,
                "excess_reason": "benchmark lacks matching session closes"}
    return {**result, "excess_return": result["return"] - float(aligned.iloc[-1] / aligned.iloc[0] - 1)}


def direction_hit(rating: str, excess_return: float) -> bool | None:
    """Buy/Overweight hit on positive excess, Underweight/Sell on negative; Hold never counts."""
    if rating in {"Buy", "Overweight"}:
        return excess_return > 0
    if rating in {"Underweight", "Sell"}:
        return excess_return < 0
    return None


def direction_warnings(valid_records: list[dict], recent_n: int = 30) -> list[str]:
    recent = valid_records[-max(1, recent_n):]
    direction = Counter("bullish" if r.get("rating") in {"Buy", "Overweight"} else
                        "bearish" if r.get("rating") in {"Sell", "Underweight"} else "neutral"
                        for r in recent)
    return [f"Direction bias warning: {key} accounts for {count}/{len(recent)} recent runs."
            for key, count in direction.items() if len(recent) >= 5 and count / len(recent) > 0.6]


def evaluate(records: list[dict], fetch, as_of_date: str, recent_n: int = 30) -> dict:
    date.fromisoformat(as_of_date)
    evaluated = []
    groups = defaultdict(list)
    for record in records:
        row = dict(record)
        if record.get("status") == "PARSE_ERROR" or record.get("rating") == "PARSE_ERROR" or record.get("action") == "PARSE_ERROR":
            row["forward_returns"] = {str(n): {"status": "not_scored", "reason": "PARSE_ERROR"}
                                      for n in (5, 20, 60)}
            evaluated.append(row)
            continue
        try:
            row["forward_returns"] = forward_returns(
                record, fetch(record["ticker"], record["as_of_date"], as_of_date),
                fetch(record.get("benchmark") or "QQQ", record["as_of_date"], as_of_date), as_of_date)
        except Exception as exc:
            row["forward_returns"] = {str(n): {"status": "unavailable", "reason": type(exc).__name__}
                                      for n in (5, 20, 60)}
        evaluated.append(row)
        groups[record.get("rating", "REVIEW")].append(row)
    stats = {}
    for rating, rows in groups.items():
        stats[rating] = {}
        for n in ("5", "20", "60"):
            values = [r["forward_returns"][n]["excess_return"] for r in rows
                      if r["forward_returns"][n]["status"] == "complete"]
            hits = [direction_hit(rating, v) for v in values]
            hits = [hit for hit in hits if hit is not None]
            stats[rating][n] = {"observations": len(values),
                               "mean_excess_return": sum(values) / len(values) if values else None,
                               "hit_rate": sum(hits) / len(hits) if hits else None}
    valid_records = [row for row in records if row.get("rating") != "PARSE_ERROR" and row.get("status") != "PARSE_ERROR" and row.get("action") != "PARSE_ERROR"]
    warnings = direction_warnings(valid_records, recent_n)
    return {"as_of_date": as_of_date, "records": evaluated, "by_rating": stats,
            "rating_distribution": dict(Counter(r.get("rating", "REVIEW") for r in valid_records)),
            "warnings": warnings, "note": "Returns use first post-decision close; incomplete windows remain pending."}


_POSITION = {"Buy": 1, "Overweight": 1, "Hold": 0, "Underweight": -1, "Sell": -1}


def scoreboard(records: list[dict], fetch, as_of_date: str) -> dict:
    """Score the ratings against baselines that need no model.

    ``fetch(ticker)`` returns that ticker's full close history. A call earns
    position x (forward return - cash): +1 for Buy/Overweight, 0 for Hold, -1 for
    Underweight/Sell. ``always_long`` holds every time. ``prior_only`` is long when past
    days in the same technical state beat cash on average over 60 sessions, flat otherwise,
    and reads no close after the decision date. ``same_tilt`` holds the system's average
    position every time, so the system's gap over it is what its choice of when and what
    to rate added beyond a standing bullish or bearish lean.

    Cash is the T-bill yield the run logged, else FRED's DTB3 on the decision date; a call
    with neither, or with no price history, is left out and counted in ``skipped``.
    Reruns that repeat a rating count once. ``t`` takes each decision date as one
    observation; windows from nearby dates still overlap, so it overstates significance.
    """
    from statistics import mean

    from tradingagents.benchmark import _get_dtb3_rate, historical_state_prior

    closes, yields = {}, {}

    def outcome(record):
        if record.get("rating") not in _POSITION:
            return None
        ticker, day = record["ticker"], record["as_of_date"]
        estimate = record.get("benchmark_estimate") or {}
        annual = (estimate.get("risk_free_rate") or {}).get("annual_yield")
        if annual is None:
            if day not in yields:
                yields[day] = _get_dtb3_rate(day, 60)["annual_yield"]
            annual = yields[day]
        if annual is None:
            return None  # no cash rate for that day, so nothing to compare with
        cash = annual / 252
        try:
            if ticker not in closes:
                closes[ticker] = None  # Cache failures too, across all versions and reruns.
                closes[ticker] = _clean_closes(fetch(ticker), as_of_date)
            forward = forward_returns(record, closes[ticker], closes[ticker], as_of_date)
            # The prior the run saw when it logged one, else the same function on closes up to that day.
            prior = estimate.get("state_prior") or historical_state_prior(closes[ticker][:day], 60)
            prior = None if prior is None else int(mean(prior["returns"]) > cash * 60)
        except Exception:
            return None  # no usable price history, so nothing to score
        return day, ticker, _POSITION[record["rating"]], forward, cash, prior

    rows, versions = [], defaultdict(list)
    for record in records:
        row = (record, outcome(record))
        rows.append(row)
        versions[record.get("code_hash") or None].append(row)
    board = {"as_of_date": as_of_date, **_score_calls(rows), "versions": []}
    for version, group in versions.items():
        days = [r["as_of_date"] for r, _ in group]
        board["versions"].append({
            "code_hash": version,
            "code_commit": next((r.get("code_commit") for r, _ in group if r.get("code_commit")), None),
            "start_date": min(days), "end_date": max(days),
            **_score_calls(group), "forecast": _forecast_quality(group),
        })
    return board


def _score_calls(records) -> dict:
    """Apply the same deduplication and comparisons to the total and each version."""
    from statistics import mean, stdev

    baselines = ("always_long", "prior_only", "same_tilt")
    valid = [(r, call) for r, call in records if r.get("rating") in _POSITION]
    seen = defaultdict(list)
    for r, _ in valid:
        seen[r["ticker"], r["as_of_date"]].append(r["rating"])
    reruns = [ratings for ratings in seen.values() if len(ratings) > 1]
    unique = {(r["ticker"], r["as_of_date"], r["rating"]): (r, call) for r, call in valid}
    calls = [call for _, call in unique.values() if call is not None]
    board = {"calls": len(calls), "skipped": len(unique) - len(calls),
             "reruns": {"dates": len(reruns), "flipped": sum(len(set(r)) > 1 for r in reruns)},
             "horizons": {}}
    for n in (20, 60):
        scored = [(day, ticker, position, forward[str(n)]["return"] - cash * n, prior)
                  for day, ticker, position, forward, cash, prior in calls
                  if forward[str(n)]["status"] == "complete"]
        tilt = mean(position for _, _, position, _, _ in scored) if scored else 0
        rows = [(day, {"system": position * x, "always_long": x, "same_tilt": tilt * x,
                       "prior_only": None if prior is None else prior * x})
                for day, _, position, x, prior in scored]

        def edge(name, rows=rows):
            by_day = defaultdict(list)
            for day, pnl in rows:
                if pnl[name] is not None:
                    by_day[day].append(pnl["system"] - pnl[name])
            gaps = [gap for day_gaps in by_day.values() for gap in day_gaps]
            days = [mean(day_gaps) for day_gaps in by_day.values()]
            spread = stdev(days) if len(days) > 2 else 0
            return {"mean": mean(gaps) if gaps else None, "dates": len(days),
                    "t": mean(days) / (spread / len(days) ** 0.5) if spread else None}

        board["horizons"][str(n)] = {
            "calls": len(scored), "tickers": len({ticker for _, ticker, *_ in scored}),
            "positions": dict(Counter(position for _, _, position, _, _ in scored)),
            "mean": {name: mean(values) if values else None for name in ("system", *baselines)
                     for values in [[pnl[name] for _, pnl in rows if pnl[name] is not None]]},
            "edge": {name: edge(name) for name in baselines},
        }
    return board


def _forecast_quality(records) -> dict:
    """Average reruns into ticker/day points before computing daily rank correlations."""
    from statistics import mean, median, stdev

    import pandas as pd

    forecasts = defaultdict(list)
    for record, _ in records:
        value = (record.get("forecast") or {}).get("excess_vs_cash")
        if record.get("rating") in _POSITION and value is not None:
            forecasts[record["ticker"], record["as_of_date"]].append(value)
    ranges = [max(values) - min(values) for values in forecasts.values() if len(values) > 1]
    result = {"reruns": {"groups": len(ranges), "median_range": median(ranges) if ranges else None},
              "horizons": {}}
    for n in (20, 60):
        points = defaultdict(list)
        for record, call in records:
            value = (record.get("forecast") or {}).get("excess_vs_cash")
            if call is None or value is None:
                continue
            day, ticker, _, forward, cash, _ = call
            if forward[str(n)]["status"] == "complete":
                points[day, ticker].append((value, forward[str(n)]["return"] - cash * n))
        by_day = defaultdict(list)
        for (day, _), values in points.items():
            by_day[day].append((mean(v[0] for v in values), mean(v[1] for v in values)))
        correlations = []
        for values in by_day.values():
            if len(values) < 5:
                continue
            ranks = pd.DataFrame(values, columns=["expected", "actual"]).rank()
            if ranks["expected"].nunique() < 2 or ranks["actual"].nunique() < 2:
                continue  # Spearman is undefined when either side is constant.
            correlations.append(float(ranks["expected"].corr(ranks["actual"], method="pearson")))
        spread = stdev(correlations) if len(correlations) >= 3 else 0
        result["horizons"][str(n)] = {
            "mean": mean(correlations) if correlations else None, "dates": len(correlations),
            "eligible_dates": sum(len(values) >= 5 for values in by_day.values()),
            "t": mean(correlations) / (spread / len(correlations) ** 0.5) if spread else None,
        }
    return result


def write_evaluation(path: str | Path, result: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    replace_file(path, lambda temp: Path(temp).write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"))


def update_summary_html(path: str | Path, result: dict) -> bool:
    """Refresh only the generated forward-return section of an existing dashboard."""
    from html import escape

    path = Path(path)
    if not path.exists():
        return False
    start, end = '<!-- TRACK_RECORD_START -->', '<!-- TRACK_RECORD_END -->'
    rows = []
    for record in result.get('records', []):
        cells = [record.get('ticker', ''), record.get('as_of_date', ''), record.get('rating', ''),
                 record.get('action', '')]
        for horizon in ('5', '20', '60'):
            outcome = (record.get('forward_returns') or {}).get(horizon, {})
            if outcome.get('status') == 'complete':
                cells.append(f"{outcome['return']:+.2%} / {outcome['excess_return']:+.2%}")
            else:
                cells.append(outcome.get('status', 'pending'))
        rows.append('<tr>' + ''.join(f'<td>{escape(str(value))}</td>' for value in cells) + '</tr>')
    heading = '<tr>' + ''.join(f'<th>{label}</th>' for label in
        ('标的', '分析日期', '评级', '动作', '5日收益 / 超额', '20日收益 / 超额', '60日收益 / 超额')) + '</tr>'
    fragment = (start + '<section id="track-record"><h2>前向收益跟踪</h2>'
                f'<p>评估日期：{escape(result.get("as_of_date", ""))}；分析日之后首个收盘价入场。</p>'
                f'<table>{heading}{"".join(rows)}</table>'
                + ('<p>尚无真实运行记录。</p>' if not rows else '') + '</section>' + end)
    return replace_track_record_section(path, fragment)


def replace_track_record_section(path: str | Path, fragment: str) -> bool:
    """Swap the text between the TRACK_RECORD markers (or append before </body>) and touch nothing else."""
    import re

    path = Path(path)
    start, end = '<!-- TRACK_RECORD_START -->', '<!-- TRACK_RECORD_END -->'
    with path.open(encoding='utf-8', newline='') as handle:  # newline='' keeps CRLF bytes as they are
        original = handle.read()
    if start in original and end in original:
        updated = re.sub(re.escape(start) + r'.*?' + re.escape(end), lambda m: fragment, original,
                         count=1, flags=re.S)
    else:
        position = original.lower().rfind('</body>')
        if position < 0:
            return False
        updated = original[:position] + fragment + original[position:]
    replace_file(path, lambda temp: Path(temp).write_text(updated, encoding='utf-8', newline=''))
    return True
