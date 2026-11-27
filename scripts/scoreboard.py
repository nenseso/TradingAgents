"""Score logged ratings against model-free baselines: python scripts/scoreboard.py --help."""
from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tradingagents.dataflows.files import replace_file  # noqa: E402
from tradingagents.default_config import DEFAULT_CONFIG  # noqa: E402
from tradingagents.track_record import read_records, scoreboard  # noqa: E402

NAMES = {"system": "系统评级", "always_long": "永远持有", "prior_only": "只用同类先验",
         "same_tilt": "系统的平均仓位"}
NOTE = ("- 每次判断的收益 = 仓位 ×（之后的涨跌 − 同期现金收益）；看多 +1，观望 0，看空 −1。\n"
        "- 「只用同类先验」：历史上同样技术状态之后 60 日平均跑赢现金就持有，否则空仓，不用任何模型。\n"
        "- 「系统的平均仓位」：每次都按系统的平均多空倾向持仓。系统比它多出来的部分，才是挑时机、挑标的带来的。\n"
        "- t 值把每个决策日当作一个样本；相邻日期的持有窗口仍然重叠，所以它还是偏高。|t| 小于 2 时按「没有差别」看待。")


def pct(value) -> str:
    return "–" if value is None else f"{value * 100:+.2f}%"


def comparisons(board: dict, heading: str) -> list[str]:
    lines = []
    for horizon, block in board["horizons"].items():
        held = block["positions"]
        lines += ["", f"{heading} {horizon} 个交易日", ""]
        if not block["calls"]:
            lines.append("还没有到期的判断。")
            continue
        lines += [f"已到期 {block['calls']} 次，{block['tickers']} 只标的；"
                  f"看多 {held.get(1, 0)} / 观望 {held.get(0, 0)} / 看空 {held.get(-1, 0)}。", "",
                  "| 做法 | 每次判断平均收益 | 系统比它多 | t 值 | 决策日数 |", "| --- | --- | --- | --- | --- |",
                  f"| {NAMES['system']} | {pct(block['mean']['system'])} | – | – | – |"]
        for name, edge in block["edge"].items():
            t ="–" if edge["t"] is None else f"{edge['t']:+.1f}"
            lines.append(f"| {NAMES[name]} | {pct(block['mean'][name])} | {pct(edge['mean'])} | {t} | {edge['dates']} |")
    return lines


def render(board: dict) -> str:
    lines = [f"# 评级记分板（截至 {board['as_of_date']}）", "",
             f"共 {board['calls']} 次判断。同一标的同一天重跑过 {board['reruns']['dates']} 组，"
             f"其中 {board['reruns']['flipped']} 组评级前后不一致。"
             + (f"另有 {board['skipped']} 次缺少价格或现金利率，未计入。" if board["skipped"] else "")]
    lines += comparisons(board, "##")
    for version in board.get("versions", []):
        label = (f"{version['code_commit'] or '提交信息不可用'} / {version['code_hash'][:8]}"
                 if version["code_hash"] else "未记录代码版本")
        lines += ["", f"## {label}；决策日 {version['start_date']} 至 {version['end_date']}；"
                  f"{version['calls'] + version['skipped']} 次判断", ""]
        lines.append(f"本版本同一标的同一天重跑过 {version['reruns']['dates']} 组，"
                     f"其中 {version['reruns']['flipped']} 组评级前后不一致。")
        reruns = version["forecast"]["reruns"]
        spread = (f"{reruns['median_range'] * 100:.2f} 个百分点"
                  if reruns["median_range"] is not None else "不可用")
        lines += ["", f"重跑离散度：{reruns['groups']} 组，预期超额收益极差的中位数 {spread}。"]
        if not any(block["calls"] for block in version["horizons"].values()):
            lines.append("还没有到期的判断。")
            continue
        lines += comparisons(version, "###")
        lines += ["", "### 预期质量", ""]
        for horizon, quality in version["forecast"]["horizons"].items():
            prefix = f"{horizon} 个交易日排序相关："
            if not quality["eligible_dates"]:
                lines.append(prefix + "还没有哪个决策日有 5 只以上到期标的。")
            elif not quality["dates"]:
                lines.append(prefix + "预期或实际收益没有差异，无法计算相关系数。")
            else:
                line = prefix + f"均值 {quality['mean']:+.3f}，{quality['dates']} 个决策日"
                if quality["dates"] >= 3:
                    line += f"，t 值 {quality['t']:+.2f}" if quality["t"] is not None else "，t 值无法计算（相关系数无差异）"
                lines.append(line + "。")
    return "\n".join(lines + ["", NOTE, ""])


def main():
    from tradingagents.dataflows.vendors.yahoo.market import get_closes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", action="append",
                        help="Decision log (repeatable); default: the live log and runs/track_record_backfill.jsonl")
    parser.add_argument("--as-of-date", default=date.today().isoformat())
    parser.add_argument("--output", default="runs/scoreboard.md")
    args = parser.parse_args()
    paths = args.path or [Path(DEFAULT_CONFIG["results_dir"]) / "runs" / "track_record.jsonl",
                          REPO / "runs" / "track_record_backfill.jsonl"]
    end = (date.fromisoformat(args.as_of_date) + timedelta(days=1)).isoformat()
    text = render(scoreboard([row for path in paths for row in read_records(path)],
                             lambda ticker: get_closes(ticker, "1990-01-01", end), args.as_of_date))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    replace_file(args.output, lambda temp: Path(temp).write_text(text, encoding="utf-8"))
    print(text)


if __name__ == "__main__":
    main()
