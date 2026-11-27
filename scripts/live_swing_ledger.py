#!/usr/bin/env python3
"""CLI for the live QQQ swing brokerage ledger, pre-open order planner, and paper-vs-live reconciler.

Typical two-stage live workflow:
  1. Initialize once:
     PYTHONPATH=. .venv/bin/python scripts/live_swing_ledger.py --ledger-dir results/live_swing/example init --paper-journal results/paper_swing/example/journal.csv
  2. Record initial deposit & broker fills / dividends (with ex-date) / QII tax refunds:
     PYTHONPATH=. .venv/bin/python scripts/live_swing_ledger.py --ledger-dir results/live_swing/example record --date 2026-11-24 --event DEPOSIT --amount 10000 --external-id dep-001
     PYTHONPATH=. .venv/bin/python scripts/live_swing_ledger.py --ledger-dir results/live_swing/example record --date 2026-11-24 --event BUY --symbol SGOV --shares 98 --price 100.64 --commission 1.0 --external-id fill-001
     PYTHONPATH=. .venv/bin/python scripts/live_swing_ledger.py --ledger-dir results/live_swing/example record --date 2026-12-05 --ex-date 2026-12-01 --event DIVIDEND --symbol SGOV --amount 35.20 --tax 3.52 --external-id div-202612
  3. Before market open (after the pre-open paper run), run Stage 1 SELL plan:
     PYTHONPATH=. .venv/bin/python scripts/live_swing_ledger.py --ledger-dir results/live_swing/example plan --stage sell
     # After broker confirms SELL fill and you record it, run Stage 2 BUY with real available cash:
     PYTHONPATH=. .venv/bin/python scripts/live_swing_ledger.py --ledger-dir results/live_swing/example plan --stage buy --price QQQM=264.50
  4. Reconcile real NAV, TWR, persisted drawdown gates (-10%/-15%), slippage coverage, tax drag & paper tracking:
     PYTHONPATH=. .venv/bin/python scripts/live_swing_ledger.py --ledger-dir results/live_swing/example reconcile --broker-nav 10030.18 --broker-cash 80.70
  5. After manual review of a latched WARN_FREEZE or HARD_STOP_LIQUIDATE gate:
     PYTHONPATH=. .venv/bin/python scripts/live_swing_ledger.py --ledger-dir results/live_swing/example unlock-risk --reason "Reviewed drawdown and re-approved"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tradingagents.live_ledger import (
    DEFAULT_HARD_STOP_DD_PCT,
    DEFAULT_WARN_DD_PCT,
    VALID_EVENTS,
    VALID_FLOW_TIMINGS,
    VALID_PLAN_STAGES,
    LiveLedgerConfig,
    append_event,
    init_ledger,
    load_events,
    plan_next_orders,
    reconcile_ledger,
    unlock_risk_gate,
)


def _parse_price_overrides(items: list[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"--price expects SYMBOL=PRICE, got {item!r}")
        sym, raw = item.split("=", 1)
        out[sym.strip().upper()] = float(raw)
    return out


def _fmt_reconcile(res: dict) -> str:
    attr = res["pnl_attribution"]
    ex = res["execution_audit"]
    lines = [
        f"=== {res['account_name']} | 截至 {res['as_of']}（共 {res['valuation_days']} 日） ===",
        (
            f"净值 NAV: ${res['nav']:,.2f}  |  持仓市值: ${res['market_value']:,.2f}  |  "
            f"总现金: ${res['cash']:,.2f}（已结算 ${res['settled_cash']:,.2f}）  |  应收分红: ${res['accrued_dividends']:,.2f}"
        ),
        f"净投入本金: ${res['net_contributed']:,.2f}  |  累计盈亏: ${res['total_pnl_usd']:+,.2f}  |  TWR 收益率: {res['twr_return_pct']:+.2f}%",
        (
            f"当前回撤(历史): {res['current_drawdown_pct']:.2f}%  |  解锁后参考回撤: {res['risk_reference_drawdown_pct']:.2f}%  |  "
            f"最大回撤: {res['max_drawdown_pct']:.2f}%  |  估值已核验: {res['valuation_verified']}"
        ),
        (
            f"锁存风控状态: {res['risk_status']}（实时={res['instant_risk_status']}，警戒 -{res['warn_drawdown_pct']:.0f}% / 硬止损 -{res['hard_stop_drawdown_pct']:.0f}%）"
        ),
        f"当前股票权重({res['equity_symbol']}): {res['equity_weight_pct']:.2f}%  |  现金层: {res['active_sleeve']}",
    ]
    if res["positions"]:
        lines.append("\n[持仓明细]")
        for sym, pos in res["positions"].items():
            lines.append(
                f"  {sym:<6} 股数={pos['shares']:.4f}  均价=${pos['avg_cost']:.4f}  "
                f"现价=${pos['last_close']:.4f}  市值=${pos['market_value']:,.2f} ({pos['weight_pct']:.1f}%)  "
                f"浮盈=${pos['unrealized_pnl']:+,.2f}"
            )
    lines.extend([
        "\n[盈亏与分红/税费拆解]",
        f"  已实现盈亏: ${attr['realized_pnl_usd']:+,.2f}  |  未实现浮盈: ${attr['unrealized_pnl_usd']:+,.2f}  |  在途应收分红: ${attr['accrued_dividends_usd']:+,.2f}",
        (
            f"  分红毛额: ${attr['gross_dividends_usd']:,.2f}  |  预扣税: -${attr['dividend_tax_withheld_usd']:,.2f}  |  "
            f"QII 退税: +${attr['qii_tax_refunds_usd']:,.2f}  |  分红净得: ${attr['net_dividends_usd']:,.2f} "
            f"(实付税率 {attr['effective_dividend_tax_rate_pct']:.1f}%)"
        ),
        (
            f"  闲置利息净得: ${attr['net_interest_usd']:,.2f}  |  佣金: ${attr['total_commissions_usd']:,.2f}  |  "
            f"杂费: ${attr['total_fees_usd']:,.2f}  |  账目校验残差: ${attr['accounting_residual_usd']:+.4f}"
        ),
    ])
    lines.append("\n[成交滑点与交易成本审计]")
    if ex["trade_count"] == 0:
        lines.append("  尚无买卖成交记录")
    else:
        slip_s = "N/A" if ex["vw_slippage_bps"] is None else f"{ex['vw_slippage_bps']:+.2f} bps"
        exp_s = "N/A" if ex["vw_explicit_cost_bps"] is None else f"{ex['vw_explicit_cost_bps']:.2f} bps"
        tot_s = "N/A（缺开盘基准）" if ex["vw_total_execution_bps"] is None else f"{ex['vw_total_execution_bps']:+.2f} bps"
        lines.append(
            f"  成交笔数: {ex['trade_count']}（开盘基准覆盖率 {ex['slippage_coverage_pct']:.1f}%，缺基准 {ex['slippage_missing_open_trades']} 笔）  |  "
            f"成交总额: ${ex['total_traded_notional_usd']:,.2f}"
        )
        lines.append(
            f"  相对开盘滑点: {slip_s} (${ex['total_slippage_usd']:+,.2f})  |  显性费率: {exp_s}  |  "
            f"综合单边摩擦: {tot_s}（回测基准 {ex['backtest_leg_cost_bps']:.0f} bps / 压力 {ex['stress_leg_cost_bps']:.0f} bps）"
        )
    pc = res.get("paper_reconciliation")
    if pc:
        lines.append("\n[实盘 vs 纸盘对账]")
        if pc.get("overlap_days", 0) == 0:
            lines.append(f"  {pc.get('note', '暂无重叠日期')}")
        else:
            sample_tag = "" if pc.get("tracking_sample_sufficient") else " [样本不足(<2日)]"
            lines.append(
                f"  重叠区间: {pc['overlap_start']} → {pc['overlap_end']}（{pc['overlap_days']} 日）{sample_tag}  |  "
                f"实盘: {pc['live_overlap_return_pct']:+.2f}%  vs  纸盘: {pc['paper_overlap_return_pct']:+.2f}%  |  "
                f"跟踪偏差: {pc['tracking_diff_pct']:+.2f}% ({pc['tracking_diff_bps']:+.1f} bps)"
            )
            lines.append(
                f"  权重偏差: 实盘 {pc['live_equity_weight_pct']:.2f}% vs 纸盘 {pc['paper_equity_weight_pct']:.2f}% "
                f"({pc['weight_drift_pct']:+.2f}%)  |  现金层一致: {pc['sleeve_match']} "
                f"(实盘={pc['live_sleeve']}, 纸盘={pc['paper_sleeve']})"
            )
            if pc["unmatched_paper_signals"]:
                lines.append(f"  未匹配股票信号: {pc['unmatched_paper_signals']}")
            if pc.get("unmatched_paper_sleeve_switches"):
                lines.append(f"  未匹配月初换债信号: {pc['unmatched_paper_sleeve_switches']}")
    bc = res.get("broker_check")
    if bc:
        lines.append("\n[券商对账单核验]")
        if bc["broker_nav"] is not None:
            lines.append(
                f"  NAV: 账本 ${bc['ledger_nav']:,.2f} vs 券商 ${bc['broker_nav']:,.2f} "
                f"(差额 ${bc['nav_diff_usd']:+.2f})"
            )
        if bc["broker_cash"] is not None:
            lines.append(
                f"  Cash: 账本 ${bc['ledger_cash']:,.2f} vs 券商 ${bc['broker_cash']:,.2f} "
                f"(差额 ${bc['cash_diff_usd']:+.2f})"
            )
        lines.append(f"  核对通过(误差 <= $1): {bc['reconciled_within_1_usd']}")
    if res["alerts"]:
        lines.append("\n[ALERTS]")
        for item in res["alerts"]:
            lines.append(f"  ALERT: {item}")
    return "\n".join(lines)


def _fmt_plan(plan: dict) -> str:
    tw_str = "维持不变" if plan["paper_target_weight_pct"] is None else f"{plan['paper_target_weight_pct']:.2f}%"
    lines = [
        (
            f"=== 下单计划（stage={plan['stage']}）| {plan['account_name']} | "
            f"目标交易日 {plan['next_session']}（基于 {plan['paper_data_through']} 收盘） ==="
        ),
        (
            f"纸盘信号: {plan['paper_signal']} (目标权重={tw_str} | 现金层={plan['paper_sleeve']} | "
            f"盘前留痕={plan['logged_before_open']} | 信号有效={plan['signal_valid']})"
        ),
        (
            f"实盘状态: NAV=${plan['live_nav']:,.2f} | 账本现金=${plan['live_cash']:,.2f} | "
            f"本次可用现金=${plan['available_cash_used']:,.2f} | 预留缓冲=${plan['reserved_cash_buffer_usd']:,.2f} | "
            f"预留费=${plan['reserved_fees_usd']:,.2f} | 买单最坏总额=${plan['worst_case_total_buy_usd']:,.2f}"
        ),
        (
            f"风控状态: 当前回撤={plan['live_current_drawdown_pct']:.2f}% | 锁存状态={plan['risk_status']}"
        ),
        (
            f"仓位迁移: 股票 {plan['current_equity_weight_pct']:.2f}% → {plan['target_equity_weight_pct']:.2f}%  |  "
            f"现金层 {plan['current_sleeve']} → {plan['target_sleeve']} ({plan['target_sleeve_symbol']})"
        ),
    ]
    if plan["blocks"]:
        lines.append("\n[风控/数据拦截]")
        for b in plan["blocks"]:
            lines.append(f"  BLOCK: {b}")
    if plan.get("incomplete_stage1_sells"):
        lines.append("\n[未完成的第一阶段卖出]")
        for item in plan["incomplete_stage1_sells"]:
            lines.append(f"  REMAINING SELL: {item['symbol']} 尚余 {item['remaining_shares']:.4g} 股未卖")
    if plan.get("pending_stage2_preview"):
        lines.append("\n[待第二阶段确认卖出成交后再算的买入预览（当前不可直接下单）]")
        for pv in plan["pending_stage2_preview"]:
            lines.append(f"  PREVIEW BUY: {pv['symbol']} ({pv['reason']})")
    if not plan["orders"]:
        lines.append("\n今日无需操作（NO ACTION）。")
    else:
        lines.append("\n[当前可执行订单]")
        for o in plan["orders"]:
            cap_s = f"，不超资金上限价 ${o['max_limit_price']:.4f}" if "max_limit_price" in o else ""
            lines.append(
                f"  Step {o['step']}: {o['side']:<4} {o['symbol']:<5} {o['shares']:>8.4g} 股  "
                f"(参考价 ${o['ref_price']:.2f}，约 ${o['est_notional_usd']:,.2f}{cap_s})  [{o['reason']}]"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live swing ledger, order planner, and reconciler")
    parser.add_argument("--ledger-dir", type=Path, required=True,
                        help="directory holding config.json and ledger.csv")
    parser.add_argument("--json", action="store_true", help="output raw JSON")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="initialize a new live ledger directory")
    p_init.add_argument("--account-name", default="Swing Live Ledger")
    p_init.add_argument("--equity", default="QQQM", help="live equity ETF symbol (QQQM or QQQ)")
    p_init.add_argument("--tbill", default="SGOV", help="short T-bill ETF symbol")
    p_init.add_argument("--treasury", default="VGIT", help="intermediate Treasury ETF symbol")
    p_init.add_argument("--paper-journal", type=Path, default=None,
                        help="optional linked paper-trading journal.csv path")
    p_init.add_argument("--max-pos", type=float, default=0.375,
                        help="strategy max equity position fraction cap (default 0.375)")
    p_init.add_argument("--warn-dd", type=float, default=DEFAULT_WARN_DD_PCT)
    p_init.add_argument("--hard-stop-dd", type=float, default=DEFAULT_HARD_STOP_DD_PCT)
    p_init.add_argument("--cash-buffer-pct", type=float, default=0.5)
    p_init.add_argument("--est-comm", type=float, default=2.0,
                        help="estimated commission reserve per BUY order in USD (default 2.0)")
    p_init.add_argument("--cutoff-min", type=int, default=0,
                        help="broker pre-open cutoff minutes before NYSE open (default 0)")
    p_init.add_argument("--fractional", action="store_true", help="allow fractional share quantities in order planner")
    p_init.add_argument("--min-trade-usd", type=float, default=100.0)
    p_init.add_argument("--overwrite", action="store_true")

    p_rec = sub.add_parser("record", help="append one real brokerage event to ledger.csv")
    p_rec.add_argument("--date", required=True, help="YYYY-MM-DD trade/pay date")
    p_rec.add_argument("--event", required=True, choices=sorted(VALID_EVENTS))
    p_rec.add_argument("--symbol", default="", help="ticker symbol (required for BUY/SELL/DIVIDEND/SPLIT)")
    p_rec.add_argument("--shares", type=float, help="share count (or split ratio for SPLIT)")
    p_rec.add_argument("--price", type=float, help="execution fill price per share")
    p_rec.add_argument("--amount", type=float, help="gross USD cash amount (DEPOSIT/WITHDRAW/DIVIDEND/TAX_REFUND/INTEREST/FEE)")
    p_rec.add_argument("--commission", type=float, default=0.0)
    p_rec.add_argument("--fees", type=float, default=0.0, help="exchange/SEC/TAF/wire fees")
    p_rec.add_argument("--tax", type=float, default=0.0, help="withholding tax (e.g., 10% dividend tax)")
    p_rec.add_argument("--ref-open", type=float, help="optional manual benchmark open price for slippage audit")
    p_rec.add_argument("--external-id", default="", help="broker unique transaction/execution ID for deduplication")
    p_rec.add_argument("--timing", default="", choices=["", *sorted(VALID_FLOW_TIMINGS)],
                       help="cash flow timing for DEPOSIT (default SOD) / WITHDRAW (default EOD)")
    p_rec.add_argument("--ex-date", default="", help="optional YYYY-MM-DD ex-dividend date for DIVIDEND accrual")
    p_rec.add_argument("--note", default="")

    p_plan = sub.add_parser("plan", help="generate next-open SELL-then-BUY order ticket from latest paper signal")
    p_plan.add_argument("--paper-journal", type=Path, help="override linked paper journal path")
    p_plan.add_argument("--as-of", help="YYYY-MM-DD valuation cutoff date")
    p_plan.add_argument("--stage", default="all", choices=sorted(VALID_PLAN_STAGES),
                        help="all (preview both legs), sell (Stage 1 sells only), or buy (Stage 2 buys from actual cash)")
    p_plan.add_argument("--available-cash", type=float,
                        help="broker-confirmed available buying power (USD); required for intraday Stage 2 buys")
    p_plan.add_argument("--pending-buy-usd", type=float, default=0.0,
                        help="open/unfilled buy order reservations (USD) to deduct from available cash")
    p_plan.add_argument("--allow-intraday", action="store_true",
                        help="allow planning during today's live session before market close (never allows past sessions)")
    p_plan.add_argument("--price", action="append", metavar="SYM=PX",
                        help="optional live quote override (repeatable, e.g. --price QQQM=264.5)")

    p_recon = sub.add_parser("reconcile", help="mark to market, audit slippage/taxes/GFV, latch drawdown gates, compare vs paper")
    p_recon.add_argument("--as-of", help="YYYY-MM-DD valuation cutoff date (default: latest completed NYSE session)")
    p_recon.add_argument("--paper-journal", type=Path, help="override linked paper journal path")
    p_recon.add_argument("--broker-nav", type=float, help="broker-reported total NAV for cross-check")
    p_recon.add_argument("--broker-cash", type=float, help="broker-reported USD cash for cross-check")

    p_unlock = sub.add_parser("unlock-risk", help="manually unlock a latched WARN_FREEZE or HARD_STOP_LIQUIDATE state")
    p_unlock.add_argument("--reason", required=True, help="audit reason for unlocking risk gate")
    p_unlock.add_argument("--operator", default="", help="operator name/initials")
    p_unlock.add_argument("--as-of", help="YYYY-MM-DD date after which new drawdown breaches will re-latch")

    p_ev = sub.add_parser("events", help="show recent recorded events")
    p_ev.add_argument("--tail", type=int, default=20)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "init":
            cfg = LiveLedgerConfig(
                account_name=args.account_name,
                equity_symbol=args.equity,
                tbill_symbol=args.tbill,
                treasury_symbol=args.treasury,
                paper_journal_path=str(args.paper_journal) if args.paper_journal else None,
                max_position_fraction=args.max_pos,
                warn_drawdown_pct=args.warn_dd,
                hard_stop_drawdown_pct=args.hard_stop_dd,
                cash_buffer_pct=args.cash_buffer_pct,
                est_commission_per_order_usd=args.est_comm,
                allow_fractional_shares=args.fractional,
                rebalance_min_trade_usd=args.min_trade_usd,
                cutoff_minutes_before_open=args.cutoff_min,
            )
            path = init_ledger(args.ledger_dir, cfg, overwrite=args.overwrite)
            payload = {"initialized": str(path.resolve()), "config": cfg.__dict__}
            print(json.dumps(payload, indent=2, ensure_ascii=False) if args.json else f"Initialized live ledger: {path.resolve()}")
            return 0

        if args.cmd == "record":
            row = append_event(
                args.ledger_dir,
                date=args.date,
                event=args.event,
                symbol=args.symbol,
                shares=args.shares,
                price=args.price,
                amount=args.amount,
                commission=args.commission,
                fees=args.fees,
                tax=args.tax,
                ref_open_price=args.ref_open,
                external_id=args.external_id,
                flow_timing=args.timing,
                ex_date=args.ex_date,
                note=args.note,
            )
            print(
                json.dumps(row, indent=2, ensure_ascii=False)
                if args.json
                else f"Recorded #{row['seq']}: {row['date']} {row['event']} {row['symbol']} shares={row['shares']} price={row['price']} amount={row['amount']} ext_id={row['external_id']}"
            )
            return 0

        if args.cmd == "plan":
            plan = plan_next_orders(
                args.ledger_dir,
                paper_journal_path=args.paper_journal,
                price_overrides=_parse_price_overrides(args.price),
                as_of=args.as_of,
                stage=args.stage,
                available_cash_override=args.available_cash,
                pending_buy_usd=args.pending_buy_usd,
                allow_same_session_intraday=args.allow_intraday,
            )
            print(json.dumps(plan, indent=2, ensure_ascii=False, default=str) if args.json else _fmt_plan(plan))
            return 0

        if args.cmd == "reconcile":
            res = reconcile_ledger(
                args.ledger_dir,
                as_of=args.as_of,
                paper_journal_path=args.paper_journal,
                broker_nav=args.broker_nav,
                broker_cash=args.broker_cash,
            )
            print(json.dumps(res, indent=2, ensure_ascii=False, default=str) if args.json else _fmt_reconcile(res))
            return 0

        if args.cmd == "unlock-risk":
            state = unlock_risk_gate(
                args.ledger_dir,
                reason=args.reason,
                operator=args.operator,
                as_of_date=args.as_of,
            )
            print(
                json.dumps(state, indent=2, ensure_ascii=False)
                if args.json
                else f"Risk gate unlocked -> {state['status']} (re-latching breaches strictly after {state['unlocked_after_date']})"
            )
            return 0

        if args.cmd == "events":
            df = load_events(args.ledger_dir).tail(args.tail)
            if args.json:
                print(df.to_json(orient="records", indent=2))
            elif df.empty:
                print("(no events recorded yet)")
            else:
                print(df.to_string(index=False))
            return 0
    except (ValueError, FileNotFoundError, FileExistsError, KeyError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
