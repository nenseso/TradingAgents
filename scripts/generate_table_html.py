import os
import re
import sys

WORKSPACE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MD_FILE = os.path.join(WORKSPACE_DIR, "analysis_summary_table.md")
HTML_FILE = os.path.join(WORKSPACE_DIR, "analysis_summary_table.html")
ARTIFACT_DIR = os.environ.get("TRADINGAGENTS_TABLE_ARTIFACT_DIR", "")
ARTIFACT_HTML = os.path.join(ARTIFACT_DIR, "analysis_summary_table.html") if ARTIFACT_DIR else ""

if not os.path.exists(MD_FILE):
    sys.exit(
        f"Input file not found: {MD_FILE}\n"
        "Create analysis_summary_table.md in the workspace root before running this script."
    )

with open(MD_FILE, encoding="utf-8") as f:
    text = f.read()

# Extract last sync time
sync_match = re.search(r"最后同步时间[：:]\s*([^\n\r]+)", text)
sync_time = sync_match.group(1).strip() if sync_match else "2026-10-08 14:45"

# Extract table lines
table_lines = []
in_table = False
for line in text.splitlines():
    if line.strip().startswith("| 标的代码"):
        in_table = True
        continue
    if in_table:
        if re.match(r"\|\s*:?---", line.strip()):
            continue
        if line.strip().startswith("|"):
            table_lines.append(line.strip())
        else:
            if line.strip() == "" or line.strip().startswith("---"):
                break

rows_data = []
overweight_count = 0
hold_count = 0
underweight_count = 0
sell_count = 0

def md_format(s):
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    return s

for line in table_lines:
    parts = [p.strip() for p in line.strip("|").split("|")]
    if len(parts) >= 12:
        ticker = parts[0]
        date = parts[1]
        rating = parts[2].replace("**", "")
        target_size = parts[3]
        analysis_price = parts[4]
        curr_price = parts[5]
        pct_change = parts[6]
        strategy = parts[7].replace("**", "")
        entry = parts[8]
        stop = parts[9]
        tp = parts[10]
        logic = parts[11]

        if "Overweight" in rating:
            overweight_count += 1
            badge_class = "badge-overweight"
        elif "Hold" in rating:
            hold_count += 1
            badge_class = "badge-hold"
        elif "Underweight" in rating:
            underweight_count += 1
            badge_class = "badge-underweight"
        elif "Sell" in rating:
            sell_count += 1
            badge_class = "badge-sell"
        else:
            badge_class = "badge-neutral"

        # Percentage change color badge
        clean_pct = pct_change.replace("%", "").replace("+", "").strip()
        try:
            val = float(clean_pct)
            if val > 0:
                pct_html = f'<span class="badge-pct pct-up mono">{pct_change}</span>'
            elif val < 0:
                pct_html = f'<span class="badge-pct pct-down mono">{pct_change}</span>'
            else:
                pct_html = f'<span class="badge-pct pct-neutral mono">{pct_change}</span>'
        except ValueError:
            pct_html = f'<span class="badge-pct pct-neutral mono">{pct_change}</span>'

        rows_data.append({
            "ticker": md_format(ticker),
            "date": date,
            "rating": rating,
            "badge_class": badge_class,
            "target_size": md_format(target_size),
            "analysis_price": analysis_price,
            "curr_price": curr_price,
            "pct_html": pct_html,
            "strategy": md_format(strategy),
            "entry": md_format(entry),
            "stop": md_format(stop),
            "tp": md_format(tp),
            "logic": md_format(logic),
        })

table_rows_html = ""
for idx, r in enumerate(rows_data):
    row_bg = "#111827" if idx % 2 == 0 else "#0f172a"
    table_rows_html += f"""
    <tr style="background: {row_bg};">
        <td class="col-ticker">{r['ticker']}</td>
        <td class="col-date">{r['date']}</td>
        <td class="col-rating"><span class="badge {r['badge_class']}">{r['rating']}</span></td>
        <td class="col-size">{r['target_size']}</td>
        <td class="col-price mono">{r['analysis_price']}</td>
        <td class="col-curr-price mono">{r['curr_price']}</td>
        <td class="col-pct">{r['pct_html']}</td>
        <td class="col-strategy">{r['strategy']}</td>
        <td class="col-entry">{r['entry']}</td>
        <td class="col-stop">{r['stop']}</td>
        <td class="col-tp mono">{r['tp']}</td>
        <td class="col-logic">{r['logic']}</td>
    </tr>
    """

html_content = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>TradingAgents 股票分析决策与操作策略跟踪看板</title>
<style>
    * {{
        box-sizing: border-box;
        margin: 0;
        padding: 0;
    }}
    body {{
        font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "PingFang SC", "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
        background-color: #090d16;
        background-image:
            radial-gradient(at 15% 15%, rgba(30, 58, 138, 0.25) 0px, transparent 50%),
            radial-gradient(at 85% 85%, rgba(88, 28, 135, 0.2) 0px, transparent 50%);
        color: #e2e8f0;
        padding: 32px;
        min-width: 1860px;
    }}
    .dashboard-container {{
        max-width: 1960px;
        margin: 0 auto;
        background: rgba(15, 23, 42, 0.85);
        backdrop-filter: blur(16px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 36px 40px;
        box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5), 0 0 0 1px rgba(255, 255, 255, 0.05);
    }}
    .header {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        margin-bottom: 28px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        padding-bottom: 24px;
    }}
    .title-area {{
        display: flex;
        align-items: center;
        gap: 16px;
    }}
    .title-icon {{
        width: 48px;
        height: 48px;
        background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%);
        border-radius: 14px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 24px;
        box-shadow: 0 8px 16px rgba(59, 130, 246, 0.3);
    }}
    .title-text h1 {{
        font-size: 26px;
        font-weight: 700;
        letter-spacing: -0.02em;
        background: linear-gradient(to right, #ffffff, #cbd5e1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 4px;
    }}
    .title-text p {{
        font-size: 14px;
        color: #94a3b8;
    }}
    .meta-badges {{
        display: flex;
        gap: 12px;
        align-items: center;
    }}
    .meta-chip {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 13px;
        font-weight: 500;
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        color: #cbd5e1;
    }}
    .meta-chip.sync {{
        background: rgba(59, 130, 246, 0.15);
        border-color: rgba(59, 130, 246, 0.3);
        color: #93c5fd;
    }}
    .pulse-dot {{
        width: 8px;
        height: 8px;
        background-color: #3b82f6;
        border-radius: 50%;
        display: inline-block;
        box-shadow: 0 0 8px #3b82f6;
    }}

    .stats-bar {{
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 16px;
        margin-bottom: 28px;
    }}
    .stat-card {{
        background: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 14px;
        padding: 16px 20px;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }}
    .stat-card .label {{
        font-size: 13px;
        color: #94a3b8;
        font-weight: 500;
    }}
    .stat-card .num {{
        font-size: 22px;
        font-weight: 700;
        font-family: ui-monospace, Menlo, Consolas, monospace;
    }}
    .stat-overweight .num {{ color: #34d399; }}
    .stat-hold .num {{ color: #fbbf24; }}
    .stat-underweight .num {{ color: #fb7185; }}
    .stat-sell .num {{ color: #a855f7; }}
    .stat-total .num {{ color: #60a5fa; }}

    .table-wrapper {{
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 14px;
        overflow: hidden;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
    }}
    table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 13.5px;
        line-height: 1.5;
        text-align: left;
    }}
    thead th {{
        background: #1e293b;
        color: #94a3b8;
        font-weight: 600;
        font-size: 12px;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        padding: 14px 14px;
        border-bottom: 2px solid rgba(255, 255, 255, 0.12);
        white-space: nowrap;
    }}
    tbody tr {{
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        transition: background 0.15s ease;
    }}
    tbody tr:hover {{
        background: rgba(51, 65, 85, 0.5) !important;
    }}
    tbody td {{
        padding: 14px 14px;
        vertical-align: top;
    }}
    .col-ticker {{
        white-space: nowrap;
        font-size: 15px;
        font-weight: 600;
        color: #f8fafc;
    }}
    .col-ticker strong {{
        color: #60a5fa;
        font-size: 16px;
    }}
    .col-date {{
        white-space: nowrap;
        color: #94a3b8;
        font-size: 12.5px;
        font-family: ui-monospace, Menlo, Consolas, monospace;
    }}
    .col-rating {{
        white-space: nowrap;
    }}
    .badge {{
        display: inline-block;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.02em;
    }}
    .badge-overweight {{
        background: rgba(16, 185, 129, 0.16);
        color: #34d399;
        border: 1px solid rgba(52, 211, 153, 0.4);
    }}
    .badge-hold {{
        background: rgba(245, 158, 11, 0.16);
        color: #fbbf24;
        border: 1px solid rgba(251, 191, 36, 0.4);
    }}
    .badge-underweight {{
        background: rgba(244, 63, 94, 0.16);
        color: #fb7185;
        border: 1px solid rgba(251, 113, 133, 0.4);
    }}
    .badge-sell {{
        background: rgba(168, 85, 247, 0.16);
        color: #c084fc;
        border: 1px solid rgba(168, 85, 247, 0.4);
    }}
    .badge-neutral {{
        background: rgba(148, 163, 184, 0.16);
        color: #cbd5e1;
        border: 1px solid rgba(148, 163, 184, 0.4);
    }}
    .col-size {{
        white-space: nowrap;
        font-weight: 600;
        color: #e2e8f0;
        font-size: 13px;
    }}
    .col-price {{
        white-space: nowrap;
        font-weight: 600;
        color: #cbd5e1;
        font-size: 13.5px;
    }}
    .col-curr-price {{
        white-space: nowrap;
        font-weight: 700;
        color: #ffffff;
        font-size: 14px;
    }}
    .col-pct {{
        white-space: nowrap;
        text-align: center;
    }}
    .badge-pct {{
        display: inline-block;
        padding: 3px 8px;
        border-radius: 6px;
        font-size: 12.5px;
        font-weight: 700;
    }}
    .pct-up {{
        color: #34d399;
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(52, 211, 153, 0.3);
    }}
    .pct-down {{
        color: #fb7185;
        background: rgba(244, 63, 94, 0.15);
        border: 1px solid rgba(251, 113, 133, 0.3);
    }}
    .pct-neutral {{
        color: #94a3b8;
        background: rgba(148, 163, 184, 0.12);
        border: 1px solid rgba(148, 163, 184, 0.25);
    }}
    .mono {{
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    }}
    .col-strategy {{
        color: #f8fafc;
        font-weight: 600;
        min-width: 170px;
        max-width: 220px;
    }}
    .col-entry {{
        color: #cbd5e1;
        min-width: 180px;
        max-width: 240px;
        font-size: 13px;
    }}
    .col-stop {{
        color: #fca5a5;
        min-width: 170px;
        max-width: 220px;
        font-size: 12.5px;
    }}
    .col-stop strong {{
        color: #ef4444;
        background: rgba(239, 68, 68, 0.15);
        padding: 1px 4px;
        border-radius: 4px;
        font-family: ui-monospace, Menlo, Consolas, monospace;
    }}
    .col-tp {{
        white-space: nowrap;
        color: #86efac;
        font-weight: 700;
        font-size: 14px;
    }}
    .col-tp strong {{
        color: #10b981;
    }}
    .col-logic {{
        color: #94a3b8;
        font-size: 12.5px;
        line-height: 1.5;
        min-width: 260px;
    }}

    .footer-rules {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 16px;
        margin-top: 28px;
    }}
    .rule-card {{
        background: rgba(30, 41, 59, 0.35);
        border: 1px solid rgba(255, 255, 255, 0.06);
        border-radius: 12px;
        padding: 16px 20px;
    }}
    .rule-card h4 {{
        font-size: 14px;
        font-weight: 600;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 8px;
    }}
    .rule-card p {{
        font-size: 12.5px;
        color: #94a3b8;
        line-height: 1.5;
    }}
</style>
</head>
<body>

<div class="dashboard-container">
    <div class="header">
        <div class="title-area">
            <div class="title-icon">📈</div>
            <div class="title-text">
                <h1>TradingAgents 股票分析决策与操作策略跟踪看板</h1>
                <p>基于 TradingAgents 多智能体投研体系（市场分析师、基本面分析师、交易员、风控与组合经理）的最新决策汇总</p>
            </div>
        </div>
        <div class="meta-badges">
            <span class="meta-chip sync"><span class="pulse-dot"></span> 最后同步时间: {sync_time}</span>
            <span class="meta-chip">{len(rows_data)} 只重点标的</span>
        </div>
    </div>

    <div class="stats-bar">
        <div class="stat-card stat-total">
            <span class="label">跟踪标的总数</span>
            <span class="num">{len(rows_data)} 只</span>
        </div>
        <div class="stat-card stat-overweight">
            <span class="label">🟢 Overweight (超配/低吸)</span>
            <span class="num">{overweight_count} 只</span>
        </div>
        <div class="stat-card stat-hold">
            <span class="label">🟡 Hold (中性持有/观望)</span>
            <span class="num">{hold_count} 只</span>
        </div>
        <div class="stat-card stat-underweight">
            <span class="label">🔴 Underweight (防守减持)</span>
            <span class="num">{underweight_count} 只</span>
        </div>
        <div class="stat-card stat-sell">
            <span class="label">🟣 Sell (坚决规避/清空)</span>
            <span class="num">{sell_count} 只</span>
        </div>
    </div>

    <div class="table-wrapper">
        <table>
            <thead>
                <tr>
                    <th>标的代码</th>
                    <th>分析日期</th>
                    <th>核心评级</th>
                    <th>建议目标仓位</th>
                    <th>分析日价格</th>
                    <th>当前价格</th>
                    <th>涨跌幅</th>
                    <th>核心操作策略</th>
                    <th>入场 / 挂单区间</th>
                    <th>止损 / 风控防线</th>
                    <th>目标价</th>
                    <th>核心逻辑要点</th>
                </tr>
            </thead>
            <tbody>
                {table_rows_html}
            </tbody>
        </table>
    </div>

    <div class="footer-rules">
        <div class="rule-card">
            <h4 style="color: #34d399;">🟢 Overweight (超配 / 逢低吸纳)</h4>
            <p>标的基本面强劲，拥有结构性竞争壁垒与加速动能。执行原则：绝不盲目追高，采用金字塔式或均线回踩分批建仓；设置明确的硬止损点与事件对冲。</p>
        </div>
        <div class="rule-card">
            <h4 style="color: #fbbf24;">🟡 Hold (持有 / 观望等待)</h4>
            <p>多空因素相互制衡，估值无明显安全边际，但主营引擎健康缺乏减持理由。执行原则：维持 1.0x 标准仓位不动，严守“回踩买点”或“右侧放量突破买点”。</p>
        </div>
        <div class="rule-card">
            <h4 style="color: #fb7185;">🔴 Underweight (低配 / 防守减持)</h4>
            <p>并非彻底看空或做空，多因自由现金流萎缩、资本开支激增或短线估值过度透支。执行原则：将仓位主动降至 50%~80% 核心底仓，留出安全垫防范回撤。</p>
        </div>
        <div class="rule-card">
            <h4 style="color: #c084fc;">🟣 Sell (规避 / 坚决撤离)</h4>
            <p>缺乏透明审计财报、二级市场无公开撮合通道，或基本面发生永久性逆转。执行原则：目标仓位降至 0%，严禁建立新增敞口，持股者逢可信买盘坚决变现。</p>
        </div>
    </div>
</div>

</body>
</html>
"""

with open(HTML_FILE, "w", encoding="utf-8") as f:
    f.write(html_content)

try:
    if ARTIFACT_HTML and os.path.exists(os.path.dirname(ARTIFACT_HTML)):
        with open(ARTIFACT_HTML, "w", encoding="utf-8") as f:
            f.write(html_content)
        print(f"Generated {ARTIFACT_HTML}")
except Exception:
    pass

print(f"Generated {HTML_FILE}")
