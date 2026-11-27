---
name: stock-analysis-tracker
description: >-
  Use this skill whenever the user asks for the analysis results of a stock
  (e.g., "帮我看看XX的分析结果", "XX分析结果是什么", "苹果的分析结果", "查看股票操作表"),
  or asks to track and summarize trading recommendations. It guides searching for the
  latest report across workspace and global logs, synthesizing a comprehensive executive
  briefing, and updating or adding the stock's operational strategy in the master table
  (analysis_summary_table.md).
---

# Stock Analysis Tracker & Summary Skill

This skill standardizes the workflow for retrieving, summarizing, and tracking stock analysis results produced by TradingAgents, and keeping the master operational strategy table updated.

## Workflow Overview

When the user inquires about a stock's analysis result (e.g., "帮我看看AMZN的分析结果" or "苹果的分析结果是什么"):
1. **Search**: Locate the latest analysis report across all designated log and report directories.
2. **Synthesize**: Read the decision, research manager, trader, and analyst reports, and formulate a clear, multi-dimensional response for the user.
3. **Update Table**: Update or insert the corresponding stock's record into `analysis_summary_table.md` in the workspace root.
4. **Respond**: Present the analysis briefing to the user, with links to the full report and the tracking table.

---

## Step 1: Locate the Latest Analysis Record

TradingAgents saves reports in multiple potential locations depending on configuration:

1. **Workspace reports**:
   - `reports/reports/<TICKER>_<TIMESTAMP>/complete_report.md`
   - `reports/<TICKER>/<DATE>/reports/final_trade_decision.md`
2. **Global logs**:
   - `~/.tradingagents/logs/reports/<TICKER>_<TIMESTAMP>/complete_report.md`
   - `~/.tradingagents/logs/<TICKER>/<DATE>/reports/final_trade_decision.md`
3. **Decision Memory**:
   - `~/.tradingagents/memory/trading_memory.md` (contains chronological run logs)

### Discovery Procedure:
```bash
# Search for the latest reports of the given ticker
find reports ~/.tradingagents/logs -iname "*<TICKER>*" | sort -r
```
Identify the folder with the most recent timestamp/date. The key files to examine are:
- `final_trade_decision.md` (or `5_portfolio/decision.md`): Portfolio Manager's verdict, rating, target sizing, and conditions.
- `trader_investment_plan.md` (or `3_trading/trader.md`): Practical order plan, entry price, stop-loss, and tranche sizes.
- `market_report.md`: Current verified price, moving averages, RSI, MACD, ATR, support/resistance.
- `fundamentals_report.md`: Revenue, margin, cash flow, debt, and earnings quality.

---

## Step 2: Formulate the Response to the User

Structure the answer into five consistent, professional modules:

1. **核心评级与最终决策 (Rating & Executive Summary)**:
   - 核心评级：`Overweight` / `Underweight` / `Hold` / `Buy` / `Sell`
   - 建议仓位目标（如：标准仓位的 0.75x、1.25x 等）及调仓方式
   - 核心定调（如：防守性减持非清仓、左侧分批布局非一把梭追高等）
2. **核心多空逻辑 (Investment Thesis)**:
   - 核心利好 / 多头壁垒（营收增速、毛利率、市场份额、现金流等）
   - 核心风险 / 压制因素（估值乘数、宏观利率、CapEx与自由现金流、业务竞争等）
3. **关键技术指标与行情快照 (Technical & Price Snapshot)**:
   - 最新参考收盘价、成交量特征
   - 关键均线 (10 EMA, 50 SMA, 200 SMA) 与相对位置
   - 动能与波动率指标 (RSI, MACD, ATR, 布林带通道)
4. **交易执行与风控防守线 (Actionable Execution Plan)**:
   - 挂单与建仓/减持区间（明确禁止追涨的禁区）
   - 分批阶梯（Tranches）与加仓条件
   - 明确的止损位（Hard Stop）、预警减仓线（Review Trigger）与失效条件
   - 目标价 (Price Target) 及预期持有周期
5. **本地研报文件链接 (Report Links)**:
   - 使用 Markdown 链接提供各分项报告的直接点击入口。

---

## Step 3: Update the Master Strategy Table (`analysis_summary_table.md`)

Maintain `analysis_summary_table.md` in the workspace root as the single source of truth for current holdings and operational strategies.

### Table Schema:
| 标的代码 | 最新分析日期 | 核心评级 | 建议目标仓位 | 分析日价格 | 当前价格 | 涨跌幅 | 核心操作策略 | 入场 / 挂单区间 | 止损 / 风控防线 | 目标价 | 核心逻辑要点 | 完整研报链接 |

### Update Rules:
- If the ticker already exists in the table: update the row with the newly analyzed date, rating, levels, and rationale.
- If the ticker is new: insert a row in alphabetical ticker order.
- Always update the `最后更新时间` timestamp at the top of the file.
- Use helper script if available: `python3 .agents/skills/stock-analysis-tracker/scripts/update_table.py` or edit directly.
