"""Live brokerage ledger, order planner, and paper-vs-live reconciliation for QQQ swing trading.

Tracks real unadjusted share counts, actual fill prices, commissions/fees, gross dividends
(with optional ex-date receivable accrual and unrecorded market ex-dividend detection),
withholding taxes, QII tax refunds, external deposits/withdrawals (via SOD/EOD Time-Weighted
Return), true un-split historical exchange prices, T+1 Good Faith Violation checks, persisted
two-tier live drawdown gates (-10% / -15%), and strict pre-open / two-stage order planning.
"""

from __future__ import annotations

import csv
import fcntl
import json
import math
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from tradingagents.dataflows.vendors.yahoo.ohlcv import (
    fetch_raw_daily_prices,
    unadjust_yahoo_splits as unadjust_yahoo_splits,
)

LEDGER_FIELDS = [
    "seq",
    "recorded_at_utc",
    "external_id",
    "date",
    "event",
    "symbol",
    "shares",
    "price",
    "amount",
    "commission",
    "fees",
    "tax",
    "ref_open_price",
    "flow_timing",
    "ex_date",
    "note",
]

VALID_EVENTS = {
    "DEPOSIT",
    "WITHDRAW",
    "BUY",
    "SELL",
    "DIVIDEND",
    "TAX_REFUND",
    "INTEREST",
    "FEE",
    "SPLIT",
}

VALID_FLOW_TIMINGS = {"SOD", "EOD"}
VALID_PLAN_STAGES = {"all", "sell", "buy"}
VALID_PAPER_SIGNALS = {"BUY", "SELL", "REBALANCE", "HOLD"}
RISK_SEVERITY = {"OK": 0, "WARN_FREEZE": 1, "HARD_STOP_LIQUIDATE": 2}

DEFAULT_WARN_DD_PCT = 10.0
DEFAULT_HARD_STOP_DD_PCT = 15.0
DD_EPS = 1e-9


@dataclass(frozen=True)
class LiveLedgerConfig:
    account_name: str = "Swing Live Ledger"
    equity_symbol: str = "QQQM"
    tbill_symbol: str = "SGOV"
    treasury_symbol: str = "VGIT"
    paper_journal_path: str | None = None
    max_position_fraction: float = 0.375
    warn_drawdown_pct: float = DEFAULT_WARN_DD_PCT
    hard_stop_drawdown_pct: float = DEFAULT_HARD_STOP_DD_PCT
    cash_buffer_pct: float = 0.5
    est_commission_per_order_usd: float = 2.0
    allow_fractional_shares: bool = False
    rebalance_min_trade_usd: float = 100.0
    backtest_leg_cost_bps: float = 6.0
    stress_leg_cost_bps: float = 20.0
    cutoff_minutes_before_open: int = 0

    def __post_init__(self) -> None:
        for attr in ("equity_symbol", "tbill_symbol", "treasury_symbol"):
            val = getattr(self, attr)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{attr} must be a non-empty ticker string")
            object.__setattr__(self, attr, val.strip().upper())
        if len({self.equity_symbol, self.tbill_symbol, self.treasury_symbol}) < 3:
            raise ValueError("equity_symbol, tbill_symbol, and treasury_symbol must be distinct")
        if (
            isinstance(self.max_position_fraction, bool)
            or not math.isfinite(self.max_position_fraction)
            or not (0 < self.max_position_fraction <= 1.0)
        ):
            raise ValueError("max_position_fraction must be in (0, 1]")
        for attr in ("warn_drawdown_pct", "hard_stop_drawdown_pct"):
            val = getattr(self, attr)
            if isinstance(val, bool) or not math.isfinite(val) or val <= 0 or val >= 100:
                raise ValueError(f"{attr} must be in (0, 100)")
        if self.hard_stop_drawdown_pct < self.warn_drawdown_pct:
            raise ValueError("hard_stop_drawdown_pct must be >= warn_drawdown_pct")
        if (
            isinstance(self.cash_buffer_pct, bool)
            or not math.isfinite(self.cash_buffer_pct)
            or not (0 <= self.cash_buffer_pct < 20)
        ):
            raise ValueError("cash_buffer_pct must be in [0, 20)")
        if (
            isinstance(self.est_commission_per_order_usd, bool)
            or not math.isfinite(self.est_commission_per_order_usd)
            or self.est_commission_per_order_usd < 0
        ):
            raise ValueError("est_commission_per_order_usd must be >= 0")
        if (
            isinstance(self.rebalance_min_trade_usd, bool)
            or not math.isfinite(self.rebalance_min_trade_usd)
            or self.rebalance_min_trade_usd < 0
        ):
            raise ValueError("rebalance_min_trade_usd must be >= 0")
        if (
            isinstance(self.cutoff_minutes_before_open, bool)
            or not isinstance(self.cutoff_minutes_before_open, int)
            or not (0 <= self.cutoff_minutes_before_open <= 240)
        ):
            raise ValueError("cutoff_minutes_before_open must be an integer in [0, 240]")


def _validate_date(date_str: str) -> str:
    ts = pd.to_datetime(date_str, format="%Y-%m-%d", errors="raise")
    return ts.strftime("%Y-%m-%d")


def _finite_nonneg(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and >= 0")
    return float(value)


def _finite_pos(value: float, name: str) -> float:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and > 0")
    return float(value)


def _opt_float(value) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    s = str(value).strip()
    if s == "":
        return None
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(f"Expected finite number, got {value!r}")
    return v


@contextmanager
def _ledger_lock(ledger_dir: Path):
    """Process-safe exclusive lock serializing ledger validation and append writes."""
    lock_path = Path(ledger_dir) / ".ledger.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _default_risk_state() -> dict:
    return {
        "status": "OK",
        "latched_at_utc": None,
        "trigger_date": None,
        "trigger_drawdown_pct": None,
        "reason": "",
        "unlocked_after_date": None,
        "restart_unit_nav": None,
        "unlock_history": [],
    }


def load_risk_state(ledger_dir: Path) -> dict:
    path = Path(ledger_dir) / "risk_state.json"
    if not path.exists():
        return _default_risk_state()
    data = json.loads(path.read_text(encoding="utf-8"))
    out = _default_risk_state()
    out.update(data)
    if out["status"] not in RISK_SEVERITY:
        raise ValueError(f"Invalid persisted risk status: {out['status']!r}")
    return out


def _save_risk_state(ledger_dir: Path, state: dict) -> None:
    path = Path(ledger_dir) / "risk_state.json"
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def unlock_risk_gate(
    ledger_dir: Path,
    *,
    reason: str,
    operator: str = "",
    as_of_date: str | None = None,
    now: datetime | None = None,
) -> dict:
    """Explicit manual unlock of a latched WARN_FREEZE or HARD_STOP_LIQUIDATE risk state.

    Rejects future unlock dates (> latest completed NYSE session) and re-anchors the post-unlock
    risk-gate high-water mark to the authorized restart unit_nav so a reviewed restart does not
    immediately deadlock on the next flat day, while preserving lifetime drawdown metrics.
    """
    ledger_dir = Path(ledger_dir)
    _ = load_config(ledger_dir)
    clean_reason = str(reason or "").strip()
    if not clean_reason:
        raise ValueError("unlock_risk_gate requires a non-empty reason")
    latest_completed = _latest_completed_nyse_session(now)

    with _ledger_lock(ledger_dir):
        state = load_risk_state(ledger_dir)
        prev_status = state["status"]
        recon_path = ledger_dir / "reconciliation.json"
        daily_path = ledger_dir / "daily_nav.csv"
        recon_data: dict | None = None
        if recon_path.exists():
            try:
                recon_data = json.loads(recon_path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                recon_data = None
        if recon_data is not None and recon_data.get("valuation_verified") is False:
            raise ValueError(
                "Cannot unlock risk gate while valuation_verified is False; "
                "reconcile unrecorded dividends/splits first"
            )
        default_after = None
        if as_of_date:
            default_after = _validate_date(as_of_date)
            if default_after > latest_completed:
                raise ValueError(
                    f"unlock as_of_date ({default_after}) cannot be in the future "
                    f"(latest completed NYSE session is {latest_completed})"
                )
        elif recon_data is not None:
            recon_as_of = recon_data.get("as_of")
            if recon_as_of and str(recon_as_of) <= latest_completed:
                default_after = str(recon_as_of)
        if not default_after:
            default_after = latest_completed

        restart_unit_nav = None
        if daily_path.exists():
            try:
                ddf = pd.read_csv(daily_path, dtype={"date": str})
                sub = ddf.loc[ddf["date"] <= default_after]
                if not sub.empty and "unit_nav" in sub.columns:
                    restart_unit_nav = float(sub["unit_nav"].iloc[-1])
            except (ValueError, OSError):
                restart_unit_nav = None

        ts_utc = (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")
        history = list(state.get("unlock_history") or [])
        history.append({
            "unlocked_at_utc": ts_utc,
            "previous_status": prev_status,
            "unlocked_after_date": default_after,
            "restart_unit_nav": restart_unit_nav,
            "operator": str(operator or "").strip(),
            "reason": clean_reason,
        })
        new_state = {
            "status": "OK",
            "latched_at_utc": None,
            "trigger_date": None,
            "trigger_drawdown_pct": None,
            "reason": "",
            "unlocked_after_date": default_after,
            "restart_unit_nav": restart_unit_nav,
            "unlock_history": history,
        }
        _save_risk_state(ledger_dir, new_state)
        return new_state


def init_ledger(ledger_dir: Path, config: LiveLedgerConfig, overwrite: bool = False) -> Path:
    """Create a live ledger directory with config.json, risk_state.json, and empty ledger.csv."""
    ledger_dir = Path(ledger_dir)
    ledger_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = ledger_dir / "config.json"
    csv_path = ledger_dir / "ledger.csv"
    if not overwrite and (cfg_path.exists() or csv_path.exists()):
        raise FileExistsError(f"Ledger already exists in {ledger_dir}; pass overwrite=True only to reset")
    cfg_path.write_text(json.dumps(asdict(config), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=LEDGER_FIELDS).writeheader()
    _save_risk_state(ledger_dir, _default_risk_state())
    return ledger_dir


def load_config(ledger_dir: Path) -> LiveLedgerConfig:
    cfg_path = Path(ledger_dir) / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing live ledger config: {cfg_path}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    return LiveLedgerConfig(**raw)


def load_events(ledger_dir: Path) -> pd.DataFrame:
    csv_path = Path(ledger_dir) / "ledger.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing live ledger CSV: {csv_path}")
    str_cols = {
        "date": str, "event": str, "symbol": str, "note": str,
        "recorded_at_utc": str, "external_id": str, "flow_timing": str, "ex_date": str,
    }
    df = pd.read_csv(csv_path, dtype=str_cols)
    for col in LEDGER_FIELDS:
        if col not in df.columns:
            df[col] = ""
    df = df[LEDGER_FIELDS]
    if df.empty:
        return pd.DataFrame(columns=LEDGER_FIELDS)
    df["seq"] = df["seq"].astype(int)
    for col in ("shares", "price", "amount", "commission", "fees", "tax", "ref_open_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["symbol"] = df["symbol"].fillna("").astype(str).str.strip().str.upper()
    df["external_id"] = df["external_id"].fillna("").astype(str).str.strip()
    df["flow_timing"] = df["flow_timing"].fillna("").astype(str).str.strip().str.upper()
    df["ex_date"] = df["ex_date"].fillna("").astype(str).str.strip()
    df["note"] = df["note"].fillna("").astype(str)
    df = df.sort_values(["date", "seq"], kind="mergesort").reset_index(drop=True)
    return df


def _replay_positions_only(events: pd.DataFrame) -> tuple[float, dict[str, float], dict[str, float]]:
    """Fast replay to verify share sufficiency and current holdings/avg-cost."""
    cash = 0.0
    shares: dict[str, float] = {}
    avg_cost: dict[str, float] = {}
    for _, row in events.iterrows():
        ev = str(row["event"]).upper()
        sym = str(row["symbol"]).strip().upper()
        qty = 0.0 if pd.isna(row["shares"]) else float(row["shares"])
        px = 0.0 if pd.isna(row["price"]) else float(row["price"])
        amt = 0.0 if pd.isna(row["amount"]) else float(row["amount"])
        comm = 0.0 if pd.isna(row["commission"]) else float(row["commission"])
        fee = 0.0 if pd.isna(row["fees"]) else float(row["fees"])
        tax = 0.0 if pd.isna(row["tax"]) else float(row["tax"])

        if ev == "DEPOSIT":
            cash += amt - comm - fee - tax
        elif ev == "WITHDRAW":
            cash -= amt + comm + fee + tax
        elif ev == "BUY":
            prev_q = shares.get(sym, 0.0)
            prev_c = avg_cost.get(sym, 0.0)
            total_cost = qty * px + comm + fee + tax
            new_q = prev_q + qty
            avg_cost[sym] = (prev_q * prev_c + total_cost) / new_q
            shares[sym] = new_q
            cash -= total_cost
        elif ev == "SELL":
            prev_q = shares.get(sym, 0.0)
            if qty > prev_q + 1e-9:
                raise ValueError(f"Cannot sell {qty} shares of {sym} on {row['date']}: only {prev_q:.6f} held")
            rem = max(0.0, prev_q - qty)
            if rem <= 1e-12:
                shares.pop(sym, None)
                avg_cost.pop(sym, None)
            else:
                shares[sym] = rem
            cash += qty * px - comm - fee - tax
        elif ev == "DIVIDEND":
            cash += amt - tax - fee - comm
        elif ev == "TAX_REFUND":
            cash += amt - fee - comm
        elif ev == "INTEREST":
            cash += amt - tax - fee - comm
        elif ev == "FEE":
            cash -= amt + comm + fee + tax
        elif ev == "SPLIT":
            if sym in shares:
                shares[sym] *= qty
                avg_cost[sym] /= qty
        else:
            raise ValueError(f"Unsupported event type: {ev}")
    return cash, shares, avg_cost


def append_event(
    ledger_dir: Path,
    *,
    date: str,
    event: str,
    symbol: str = "",
    shares: float | None = None,
    price: float | None = None,
    amount: float | None = None,
    commission: float = 0.0,
    fees: float = 0.0,
    tax: float = 0.0,
    ref_open_price: float | None = None,
    external_id: str = "",
    flow_timing: str = "",
    ex_date: str = "",
    note: str = "",
    now: datetime | None = None,
) -> dict:
    """Validate (under exclusive file lock) and append one immutable event row to ledger.csv."""
    ledger_dir = Path(ledger_dir)
    _ = load_config(ledger_dir)
    ev = str(event).strip().upper()
    if ev not in VALID_EVENTS:
        raise ValueError(f"event must be one of {sorted(VALID_EVENTS)}, got {event!r}")
    date_norm = _validate_date(date)
    sym = str(symbol or "").strip().upper()
    ext_id = str(external_id or "").strip()
    comm = _finite_nonneg(commission, "commission")
    fee = _finite_nonneg(fees, "fees")
    tx = _finite_nonneg(tax, "tax")
    ref_px = _finite_pos(ref_open_price, "ref_open_price") if ref_open_price is not None else None

    ft = str(flow_timing or "").strip().upper()
    if ft and ft not in VALID_FLOW_TIMINGS:
        raise ValueError(f"flow_timing must be one of {sorted(VALID_FLOW_TIMINGS)}, got {flow_timing!r}")
    ex_d = _validate_date(ex_date) if str(ex_date or "").strip() else ""

    if ev not in {"DEPOSIT", "WITHDRAW"} and ft:
        raise ValueError(f"flow_timing is only applicable to DEPOSIT/WITHDRAW, not {ev}")
    if ev != "DIVIDEND" and ex_d:
        raise ValueError(f"ex_date is only applicable to DIVIDEND, not {ev}")
    if ev not in {"BUY", "SELL"} and ref_px is not None:
        raise ValueError(f"ref_open_price is only applicable to BUY/SELL, not {ev}")

    qty: float | None = None
    px: float | None = None
    amt: float | None = None

    if ev in {"BUY", "SELL"}:
        if not sym:
            raise ValueError(f"{ev} requires symbol")
        if amount is not None:
            raise ValueError(f"{ev} computes amount from shares * price; do not pass amount directly")
        qty = _finite_pos(shares if shares is not None else float("nan"), "shares")
        px = _finite_pos(price if price is not None else float("nan"), "price")
        amt = qty * px
    elif ev == "SPLIT":
        if not sym:
            raise ValueError("SPLIT requires symbol")
        if price is not None or amount is not None or comm > 0 or fee > 0 or tx > 0:
            raise ValueError("SPLIT accepts only symbol and shares (split ratio)")
        qty = _finite_pos(shares if shares is not None else float("nan"), "shares (split ratio)")
    elif ev in {"DEPOSIT", "WITHDRAW"}:
        if sym or shares is not None or price is not None:
            raise ValueError(f"{ev} does not accept symbol, shares, or price")
        amt = _finite_pos(amount if amount is not None else float("nan"), "amount")
        ft = ft or ("SOD" if ev == "DEPOSIT" else "EOD")
    elif ev == "TAX_REFUND":
        if shares is not None or price is not None or tx > 0:
            raise ValueError("TAX_REFUND does not accept shares, price, or tax")
        amt = _finite_pos(amount if amount is not None else float("nan"), "amount")
    elif ev == "INTEREST":
        if shares is not None or price is not None:
            raise ValueError("INTEREST does not accept shares or price")
        amt = _finite_pos(amount if amount is not None else float("nan"), "amount")
    elif ev == "DIVIDEND":
        if not sym:
            raise ValueError("DIVIDEND requires symbol")
        if shares is not None or price is not None:
            raise ValueError("DIVIDEND does not accept shares or price")
        amt = _finite_pos(amount if amount is not None else float("nan"), "amount (gross dividend)")
        if tx > amt + 1e-9:
            raise ValueError("tax cannot exceed gross dividend amount")
        if ex_d and ex_d > date_norm:
            raise ValueError(f"ex_date ({ex_d}) cannot be after dividend pay date ({date_norm})")
    elif ev == "FEE":
        if shares is not None or price is not None:
            raise ValueError("FEE does not accept shares or price")
        raw_amt = 0.0 if amount is None else _finite_nonneg(amount, "amount")
        if raw_amt + comm + fee + tx <= 0:
            raise ValueError("FEE requires a positive amount or fees")
        amt = raw_amt

    csv_path = ledger_dir / "ledger.csv"
    with _ledger_lock(ledger_dir):
        existing = load_events(ledger_dir)
        if ext_id and not existing.empty and (existing["external_id"] == ext_id).any():
            raise ValueError(f"duplicate external_id: {ext_id!r} already recorded in ledger.csv")

        next_seq = 1 if existing.empty else int(existing["seq"].max()) + 1
        recorded_at = (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")

        row = {
            "seq": next_seq,
            "recorded_at_utc": recorded_at,
            "external_id": ext_id,
            "date": date_norm,
            "event": ev,
            "symbol": sym,
            "shares": "" if qty is None else f"{qty:.8f}".rstrip("0").rstrip("."),
            "price": "" if px is None else f"{px:.6f}".rstrip("0").rstrip("."),
            "amount": "" if amt is None else f"{amt:.4f}".rstrip("0").rstrip("."),
            "commission": f"{comm:.4f}".rstrip("0").rstrip(".") if comm else "0",
            "fees": f"{fee:.4f}".rstrip("0").rstrip(".") if fee else "0",
            "tax": f"{tx:.4f}".rstrip("0").rstrip(".") if tx else "0",
            "ref_open_price": "" if ref_px is None else f"{ref_px:.6f}".rstrip("0").rstrip("."),
            "flow_timing": ft,
            "ex_date": ex_d,
            "note": str(note or "").strip(),
        }

        candidate = pd.concat([existing, pd.DataFrame([{
            **row,
            "seq": next_seq,
            "shares": qty if qty is not None else np.nan,
            "price": px if px is not None else np.nan,
            "amount": amt if amt is not None else np.nan,
            "commission": comm,
            "fees": fee,
            "tax": tx,
            "ref_open_price": ref_px if ref_px is not None else np.nan,
        }])], ignore_index=True).sort_values(["date", "seq"], kind="mergesort")
        _replay_positions_only(candidate)

        existing_header = list(pd.read_csv(csv_path, nrows=0).columns)
        if existing_header != LEDGER_FIELDS:
            upgraded_rows = existing.to_dict(orient="records")
            for u in upgraded_rows:
                for col in ("shares", "price", "amount", "ref_open_price"):
                    val = u.get(col)
                    u[col] = "" if pd.isna(val) else f"{float(val):.8f}".rstrip("0").rstrip(".")
                for col in ("commission", "fees", "tax"):
                    val = u.get(col)
                    u[col] = "0" if pd.isna(val) or float(val) == 0 else f"{float(val):.4f}".rstrip("0").rstrip(".")
            upgraded_rows.append(row)
            with csv_path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=LEDGER_FIELDS)
                writer.writeheader()
                writer.writerows(upgraded_rows)
        else:
            with csv_path.open("a", newline="", encoding="utf-8") as fh:
                csv.DictWriter(fh, fieldnames=LEDGER_FIELDS).writerow(row)
    return row


def _nyse_calendar():
    import exchange_calendars as xcals

    return xcals.get_calendar("XNYS", start="1985-01-01", end="2030-12-31")


def _nyse_sessions_between(start_date: str, end_date: str) -> list[str]:
    sessions = _nyse_calendar().sessions_in_range(start_date, end_date)
    return [s.strftime("%Y-%m-%d") for s in sessions]


def _next_nyse_session(date_str: str) -> str:
    cal = _nyse_calendar()
    nxt = pd.Timestamp(date_str).normalize() + pd.Timedelta(days=1)
    return cal.date_to_session(nxt, direction="next").strftime("%Y-%m-%d")


def _nyse_session_open_ny(session_str: str) -> datetime:
    return _nyse_calendar().session_open(pd.Timestamp(session_str)).tz_convert("America/New_York").to_pydatetime()


def _nyse_session_close_ny(session_str: str) -> datetime:
    return _nyse_calendar().session_close(pd.Timestamp(session_str)).tz_convert("America/New_York").to_pydatetime()


def _latest_completed_nyse_session(now: datetime | None = None) -> str:
    """Return latest NYSE session whose close (+15m publish buffer) has elapsed in New York time."""
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    run_now = (now or datetime.now(UTC)).astimezone(ny)
    cal = _nyse_calendar()
    today_ts = pd.Timestamp(run_now.date())
    if cal.is_session(today_ts):
        close_ny = cal.session_close(today_ts).tz_convert("America/New_York").to_pydatetime()
        if run_now >= close_ny + timedelta(minutes=15):
            return today_ts.strftime("%Y-%m-%d")
    prev = today_ts - pd.Timedelta(days=1)
    return cal.date_to_session(prev, direction="previous").strftime("%Y-%m-%d")


def _classify_sleeve(
    positions: dict[str, float],
    market_values: dict[str, float],
    config: LiveLedgerConfig,
) -> str:
    tb_val = market_values.get(config.tbill_symbol, 0.0) if positions.get(config.tbill_symbol, 0.0) > 1e-9 else 0.0
    tr_val = market_values.get(config.treasury_symbol, 0.0) if positions.get(config.treasury_symbol, 0.0) > 1e-9 else 0.0
    if tb_val > 1.0 and tr_val > 1.0:
        return "mixed"
    if tr_val > 1.0:
        return "treasury"
    if tb_val > 1.0:
        return "tbills"
    return "cash"


def _risk_gate_status(drawdown_pct: float, config: LiveLedgerConfig) -> str:
    if drawdown_pct <= -config.hard_stop_drawdown_pct + DD_EPS:
        return "HARD_STOP_LIQUIDATE"
    if drawdown_pct <= -config.warn_drawdown_pct + DD_EPS:
        return "WARN_FREEZE"
    return "OK"


PriceFetcher = Callable[[str, str, str], pd.DataFrame]


def reconcile_ledger(
    ledger_dir: Path,
    *,
    as_of: str | None = None,
    price_fetcher: PriceFetcher = fetch_raw_daily_prices,
    paper_journal_path: Path | None = None,
    use_linked_paper_journal: bool = True,
    broker_nav: float | None = None,
    broker_cash: float | None = None,
    now: datetime | None = None,
) -> dict:
    """Replay the live ledger daily through completed NYSE sessions, mark positions to strict
    unadjusted closes, audit costs/slippage/taxes/GFV/unrecorded dividends, latch persisted
    two-tier drawdown gates, and reconcile vs paper.
    """
    ledger_dir = Path(ledger_dir)
    config = load_config(ledger_dir)
    events = load_events(ledger_dir)
    if events.empty:
        raise ValueError(f"Ledger {ledger_dir / 'ledger.csv'} has no events yet; record a DEPOSIT first")

    first_date = str(events["date"].iloc[0])
    latest_completed = _latest_completed_nyse_session(now)
    # Formal valuation strictly ends at latest completed NYSE session; explicit future/intraday
    # as_of (> latest_completed) runs read-only and NEVER latches risk_state.json.
    end_date = _validate_date(as_of) if as_of else latest_completed
    is_completed_session = end_date <= latest_completed
    if end_date < first_date:
        raise ValueError(
            f"as_of ({end_date}) is before first ledger date ({first_date}); "
            "wait for the session close or pass an explicit --as-of date"
        )

    events_in_range = events.loc[events["date"] <= end_date].copy()
    session_dates = set(_nyse_sessions_between(first_date, end_date))
    event_dates = set(events_in_range["date"].astype(str))
    val_dates = sorted(session_dates | event_dates)

    traded_symbols = sorted({s for s in events_in_range["symbol"].unique() if s})
    price_maps: dict[str, pd.DataFrame] = {}
    for sym in traded_symbols:
        df_px = price_fetcher(sym, first_date, end_date).copy()
        df_px["Date"] = pd.to_datetime(df_px["Date"]).dt.strftime("%Y-%m-%d")
        price_maps[sym] = df_px.set_index("Date")

    def _lookup_close(sym: str, d_str: str, is_nyse_session: bool) -> float:
        px_df = price_maps.get(sym)
        if px_df is None or px_df.empty:
            raise ValueError(f"No market prices available for {sym}")
        if is_nyse_session:
            if d_str not in px_df.index:
                raise ValueError(f"missing closing price for {sym} on NYSE session {d_str}")
            val = pd.to_numeric(px_df.loc[d_str, "Close"], errors="coerce")
            if isinstance(val, pd.Series):
                val = val.iloc[-1]
            if pd.isna(val) or not math.isfinite(float(val)) or float(val) <= 0:
                raise ValueError(f"invalid closing price for {sym} on NYSE session {d_str}")
            return float(val)
        eligible = pd.to_numeric(px_df.loc[px_df.index <= d_str, "Close"], errors="coerce").dropna()
        eligible = eligible.loc[eligible > 0]
        if eligible.empty:
            raise ValueError(f"No closing price on or before {d_str} for {sym}")
        return float(eligible.iloc[-1])

    def _lookup_open(sym: str, d_str: str) -> float | None:
        px_df = price_maps.get(sym)
        if px_df is None or d_str not in px_df.index:
            return None
        val = pd.to_numeric(px_df.loc[d_str, "Open"], errors="coerce")
        if isinstance(val, pd.Series):
            val = val.iloc[-1]
        if pd.isna(val) or not math.isfinite(float(val)) or float(val) <= 0:
            return None
        return float(val)

    def _lookup_action(sym: str, d_str: str, col: str) -> float:
        px_df = price_maps.get(sym)
        if px_df is None or col not in px_df.columns or d_str not in px_df.index:
            return 0.0
        val = pd.to_numeric(px_df.loc[d_str, col], errors="coerce")
        if isinstance(val, pd.Series):
            val = val.iloc[-1]
        return 0.0 if pd.isna(val) else float(val)

    events_by_date: dict[str, pd.DataFrame] = {
        str(d): grp for d, grp in events_in_range.groupby("date", sort=False)
    }

    # Index recorded DIVIDEND events for ex-date receivable accrual AND strict 1-to-1 matching
    # (requires exact ex_date, unique consumption, and gross amount agreement with shares * div/sh).
    div_accruals: list[tuple[str, str, float]] = []
    recorded_div_entries: list[dict] = []
    for _, row in events.iterrows():
        if str(row["event"]).upper() == "DIVIDEND":
            sym_d = str(row["symbol"]).strip().upper()
            ex_d = str(row.get("ex_date", "") or "").strip()
            pay_d = str(row["date"])
            amt = float(row["amount"])
            recorded_div_entries.append({
                "seq": int(row["seq"]),
                "symbol": sym_d,
                "ex_date": ex_d,
                "pay_date": pay_d,
                "amount": amt,
                "consumed": False,
            })
            if ex_d and ex_d < pay_d:
                tax = 0.0 if pd.isna(row["tax"]) else float(row["tax"])
                fee = 0.0 if pd.isna(row["fees"]) else float(row["fees"])
                comm = 0.0 if pd.isna(row["commission"]) else float(row["commission"])
                div_accruals.append((ex_d, pay_d, amt - tax - fee - comm))

    def _consume_matching_dividend(sym: str, ex_d_str: str, expected_gross: float) -> bool:
        tol = max(0.50, 0.05 * expected_gross)
        for entry in recorded_div_entries:
            if entry["consumed"] or entry["symbol"] != sym:
                continue
            # Require exact ex_date match (or same-day pay_date when ex_date omitted so NAV is never missing accrual!).
            date_match = (entry["ex_date"] == ex_d_str) or (not entry["ex_date"] and entry["pay_date"] == ex_d_str)
            if date_match and abs(entry["amount"] - expected_gross) <= tol:
                entry["consumed"] = True
                return True
        return False

    cash = 0.0
    settled_cash = 0.0
    unsettled_sells: list[tuple[str, float]] = []
    unsettled_buys: dict[str, list[tuple[str, float]]] = {}
    gfv_warnings: list[str] = []
    unrecorded_splits: list[str] = []
    unrecorded_dividends: list[str] = []

    shares: dict[str, float] = {}
    avg_cost: dict[str, float] = {}
    net_contributed = 0.0
    realized_pnl = 0.0
    gross_dividends = 0.0
    dividend_tax_withheld = 0.0
    tax_refunds = 0.0
    interest_gross = 0.0
    interest_tax = 0.0
    total_commissions = 0.0
    total_fees = 0.0
    other_taxes = 0.0
    negative_cash_days = 0
    trade_audits: list[dict] = []

    unit_nav = 1.0
    peak_unit_nav = 1.0
    prev_nav = 0.0
    daily_rows: list[dict] = []

    for d_str in val_dates:
        # Release T+1 settled proceeds and clear settled buy lots at start of session.
        still_unsettled: list[tuple[str, float]] = []
        for s_date, amt_s in unsettled_sells:
            if s_date <= d_str:
                settled_cash += amt_s
            else:
                still_unsettled.append((s_date, amt_s))
        unsettled_sells = still_unsettled
        for sym_u in list(unsettled_buys):
            rem_lots = [(sd, q) for sd, q in unsettled_buys[sym_u] if sd > d_str]
            if rem_lots:
                unsettled_buys[sym_u] = rem_lots
            else:
                unsettled_buys.pop(sym_u, None)

        # Record holdings BEFORE today's trades to detect ex-dividend entitlements held into ex-date.
        sod_held_shares = {s: q for s, q in shares.items() if q > 1e-9}

        sod_cf = 0.0
        eod_cf = 0.0
        recorded_split_syms_today: set[str] = set()
        day_events = events_by_date.get(d_str)
        if day_events is not None:
            for _, row in day_events.iterrows():
                ev = str(row["event"]).upper()
                sym = str(row["symbol"]).strip().upper()
                qty = 0.0 if pd.isna(row["shares"]) else float(row["shares"])
                px = 0.0 if pd.isna(row["price"]) else float(row["price"])
                amt = 0.0 if pd.isna(row["amount"]) else float(row["amount"])
                comm = 0.0 if pd.isna(row["commission"]) else float(row["commission"])
                fee = 0.0 if pd.isna(row["fees"]) else float(row["fees"])
                tax = 0.0 if pd.isna(row["tax"]) else float(row["tax"])
                ref_px = _opt_float(row["ref_open_price"])
                ft = str(row.get("flow_timing", "") or "").strip().upper()

                if ev == "DEPOSIT":
                    timing = ft or "SOD"
                    cash += amt - comm - fee - tax
                    settled_cash += amt - comm - fee - tax
                    if timing == "EOD":
                        eod_cf += amt
                    else:
                        sod_cf += amt
                    net_contributed += amt
                    total_commissions += comm
                    total_fees += fee
                    other_taxes += tax
                elif ev == "WITHDRAW":
                    timing = ft or "EOD"
                    cash -= amt + comm + fee + tax
                    settled_cash -= amt + comm + fee + tax
                    if timing == "SOD":
                        sod_cf -= amt
                    else:
                        eod_cf -= amt
                    net_contributed -= amt
                    total_commissions += comm
                    total_fees += fee
                    other_taxes += tax
                elif ev == "BUY":
                    prev_q = shares.get(sym, 0.0)
                    prev_c = avg_cost.get(sym, 0.0)
                    notional = qty * px
                    total_cost = notional + comm + fee + tax
                    new_q = prev_q + qty
                    avg_cost[sym] = (prev_q * prev_c + total_cost) / new_q
                    shares[sym] = new_q
                    cash -= total_cost
                    if settled_cash >= total_cost - 1e-6:
                        settled_cash -= total_cost
                    else:
                        unsettled_used = total_cost - max(0.0, settled_cash)
                        settled_cash = min(0.0, settled_cash - total_cost)
                        unsettled_ratio = min(1.0, unsettled_used / total_cost) if total_cost > 0 else 0.0
                        latest_settle = max((sd for sd, _ in unsettled_sells), default=_next_nyse_session(d_str))
                        unsettled_buys.setdefault(sym, []).append((latest_settle, qty * unsettled_ratio))
                    total_commissions += comm
                    total_fees += fee
                    other_taxes += tax
                    mkt_open = ref_px if ref_px is not None else _lookup_open(sym, d_str)
                    slip_bps = ((px - mkt_open) / mkt_open * 10_000) if (mkt_open and mkt_open > 0) else None
                    slip_usd = ((px - mkt_open) * qty) if (mkt_open and mkt_open > 0) else None
                    explicit_bps = (comm + fee + tax) / notional * 10_000
                    trade_audits.append({
                        "seq": int(row["seq"]),
                        "date": d_str,
                        "side": "BUY",
                        "symbol": sym,
                        "shares": qty,
                        "fill_price": px,
                        "notional": notional,
                        "ref_open_price": mkt_open,
                        "slippage_bps": slip_bps,
                        "slippage_usd": slip_usd,
                        "explicit_cost_usd": comm + fee + tax,
                        "explicit_cost_bps": explicit_bps,
                        "total_cost_bps": (slip_bps + explicit_bps) if slip_bps is not None else None,
                    })
                elif ev == "SELL":
                    prev_q = shares.get(sym, 0.0)
                    prev_c = avg_cost.get(sym, 0.0)
                    if qty > prev_q + 1e-9:
                        raise ValueError(f"Cannot sell {qty} shares of {sym} on {d_str}: only {prev_q:.6f} held")
                    unsettled_q = sum(q for sd, q in unsettled_buys.get(sym, []) if sd > d_str)
                    settled_q = max(0.0, prev_q - unsettled_q)
                    if qty > settled_q + 1e-9:
                        gfv_warnings.append(f"potential_gfv:{sym}:{d_str}")
                    notional = qty * px
                    net_proceeds = notional - comm - fee - tax
                    realized_pnl += net_proceeds - qty * prev_c
                    rem = max(0.0, prev_q - qty)
                    if rem <= 1e-12:
                        shares.pop(sym, None)
                        avg_cost.pop(sym, None)
                        unsettled_buys.pop(sym, None)
                    else:
                        shares[sym] = rem
                    cash += net_proceeds
                    unsettled_sells.append((_next_nyse_session(d_str), net_proceeds))
                    total_commissions += comm
                    total_fees += fee
                    other_taxes += tax
                    mkt_open = ref_px if ref_px is not None else _lookup_open(sym, d_str)
                    slip_bps = ((mkt_open - px) / mkt_open * 10_000) if (mkt_open and mkt_open > 0) else None
                    slip_usd = ((mkt_open - px) * qty) if (mkt_open and mkt_open > 0) else None
                    explicit_bps = (comm + fee + tax) / notional * 10_000
                    trade_audits.append({
                        "seq": int(row["seq"]),
                        "date": d_str,
                        "side": "SELL",
                        "symbol": sym,
                        "shares": qty,
                        "fill_price": px,
                        "notional": notional,
                        "ref_open_price": mkt_open,
                        "slippage_bps": slip_bps,
                        "slippage_usd": slip_usd,
                        "explicit_cost_usd": comm + fee + tax,
                        "explicit_cost_bps": explicit_bps,
                        "total_cost_bps": (slip_bps + explicit_bps) if slip_bps is not None else None,
                    })
                elif ev == "DIVIDEND":
                    net_d = amt - tax - fee - comm
                    cash += net_d
                    settled_cash += net_d
                    gross_dividends += amt
                    dividend_tax_withheld += tax
                    total_commissions += comm
                    total_fees += fee
                elif ev == "TAX_REFUND":
                    net_r = amt - fee - comm
                    cash += net_r
                    settled_cash += net_r
                    tax_refunds += amt
                    total_commissions += comm
                    total_fees += fee
                elif ev == "INTEREST":
                    net_i = amt - tax - fee - comm
                    cash += net_i
                    settled_cash += net_i
                    interest_gross += amt
                    interest_tax += tax
                    total_commissions += comm
                    total_fees += fee
                elif ev == "FEE":
                    cash -= amt + comm + fee + tax
                    settled_cash -= amt + comm + fee + tax
                    total_fees += amt + fee
                    total_commissions += comm
                    other_taxes += tax
                elif ev == "SPLIT":
                    recorded_split_syms_today.add(sym)
                    if sym in shares:
                        shares[sym] *= qty
                        avg_cost[sym] /= qty

        if cash < -1e-6:
            negative_cash_days += 1

        # Detect unrecorded splits and unrecorded ex-dividends on held symbols.
        for sym, qty in sorted(shares.items()):
            if qty > 1e-9 and sym not in recorded_split_syms_today:
                sp = _lookup_action(sym, d_str, "Stock Splits")
                if sp > 0.0 and abs(sp - 1.0) > 1e-9:
                    unrecorded_splits.append(f"unrecorded_split:{sym}:{d_str}:{sp:g}")
        for sym, sod_qty in sorted(sod_held_shares.items()):
            div_ps = _lookup_action(sym, d_str, "Dividends")
            if div_ps > 0.0:
                expected_gross = sod_qty * div_ps
                if not _consume_matching_dividend(sym, d_str, expected_gross):
                    unrecorded_dividends.append(
                        f"unrecorded_dividend:{sym}:{d_str}:{div_ps:.4f}(est=${expected_gross:.2f})"
                    )

        is_session = d_str in session_dates
        mkt_values: dict[str, float] = {}
        unrealized_pnl = 0.0
        for sym, qty in sorted(shares.items()):
            close_px = _lookup_close(sym, d_str, is_nyse_session=is_session)
            mv = qty * close_px
            mkt_values[sym] = mv
            unrealized_pnl += mv - qty * avg_cost[sym]

        accrued_div_receivable = sum(
            net_d for ex_d, pay_d, net_d in div_accruals if ex_d <= d_str < pay_d
        )
        nav = cash + accrued_div_receivable + sum(mkt_values.values())
        base = prev_nav + sod_cf
        if base <= 1e-9:
            if prev_nav > 1e-9 and sod_cf < 0:
                raise ValueError(
                    f"SOD withdrawal on {d_str} ({-sod_cf:.2f}) exceeds prior NAV ({prev_nav:.2f}); "
                    "record post-trade withdrawals with flow_timing='EOD'"
                )
            daily_ret = 0.0
        else:
            end_ex_eod = nav - eod_cf
            daily_ret = end_ex_eod / base - 1.0
            unit_nav *= 1.0 + daily_ret
        peak_unit_nav = max(peak_unit_nav, unit_nav)
        dd_pct = (unit_nav / peak_unit_nav - 1.0) * 100.0
        eq_mv = mkt_values.get(config.equity_symbol, 0.0)
        eq_weight = (eq_mv / nav) if nav > 1e-9 else 0.0
        sleeve_now = _classify_sleeve(shares, mkt_values, config)

        daily_rows.append({
            "date": d_str,
            "cash": cash,
            "accrued_dividends": accrued_div_receivable,
            "market_value": sum(mkt_values.values()),
            "nav": nav,
            "net_contributed": net_contributed,
            "sod_cash_flow": sod_cf,
            "eod_cash_flow": eod_cf,
            "daily_return_pct": daily_ret * 100.0,
            "unit_nav": unit_nav,
            "twr_return_pct": (unit_nav - 1.0) * 100.0,
            "drawdown_pct": dd_pct,
            "equity_weight_pct": eq_weight * 100.0,
            "active_sleeve": sleeve_now,
            "instant_risk_status": _risk_gate_status(dd_pct, config),
        })
        prev_nav = nav

    daily_df = pd.DataFrame(daily_rows)
    latest = daily_df.iloc[-1]
    max_dd_pct = float(daily_df["drawdown_pct"].min())
    current_dd_pct = float(latest["drawdown_pct"])
    valuation_verified = len(unrecorded_dividends) == 0 and len(unrecorded_splits) == 0

    # Evaluate and LATCH persisted risk state using post-unlock reference peak (only when valuation is verified!).
    with _ledger_lock(ledger_dir):
        persisted = load_risk_state(ledger_dir)
        unlocked_after = persisted.get("unlocked_after_date")
        restart_u = persisted.get("restart_unit_nav")
        eval_df = daily_df.loc[daily_df["date"] > unlocked_after].copy() if unlocked_after else daily_df.copy()
        risk_ref_dd_pct = current_dd_pct
        if not eval_df.empty:
            if unlocked_after and restart_u and float(restart_u) > 0:
                ref_peaks = eval_df["unit_nav"].cummax().clip(lower=float(restart_u))
                ref_dds = (eval_df["unit_nav"] / ref_peaks - 1.0) * 100.0
            else:
                ref_dds = eval_df["drawdown_pct"]
            risk_ref_dd_pct = float(ref_dds.iloc[-1])
            if valuation_verified and is_completed_session:
                worst_idx = int(ref_dds.idxmin())
                worst_dd_since_unlock = float(ref_dds.loc[worst_idx])
                observed_status = _risk_gate_status(worst_dd_since_unlock, config)
                if RISK_SEVERITY[observed_status] > RISK_SEVERITY[persisted["status"]]:
                    trig_date = str(eval_df.loc[worst_idx, "date"])
                    persisted["status"] = observed_status
                    persisted["latched_at_utc"] = (now or datetime.now(UTC)).astimezone(UTC).isoformat(timespec="seconds")
                    persisted["trigger_date"] = trig_date
                    persisted["trigger_drawdown_pct"] = worst_dd_since_unlock
                    persisted["reason"] = (
                        f"drawdown {worst_dd_since_unlock:.2f}% on {trig_date} breached "
                        f"-{config.hard_stop_drawdown_pct if observed_status == 'HARD_STOP_LIQUIDATE' else config.warn_drawdown_pct:.1f}%"
                    )
                    _save_risk_state(ledger_dir, persisted)
        elif unlocked_after:
            risk_ref_dd_pct = 0.0
        latched_risk_status = persisted["status"]

    final_positions: dict[str, dict] = {}
    final_mvs: dict[str, float] = {}
    final_unrealized = 0.0
    end_is_session = end_date in session_dates
    for sym, qty in sorted(shares.items()):
        c_px = _lookup_close(sym, end_date, is_nyse_session=end_is_session)
        mv = qty * c_px
        cost_val = qty * avg_cost[sym]
        unrl = mv - cost_val
        final_mvs[sym] = mv
        final_unrealized += unrl
        final_positions[sym] = {
            "shares": qty,
            "avg_cost": avg_cost[sym],
            "last_close": c_px,
            "market_value": mv,
            "weight_pct": (mv / float(latest["nav"]) * 100.0) if float(latest["nav"]) > 1e-9 else 0.0,
            "unrealized_pnl": unrl,
        }

    total_notional = sum(t["notional"] for t in trade_audits)
    slip_trades = [t for t in trade_audits if t["slippage_usd"] is not None]
    missing_open_trades = len(trade_audits) - len(slip_trades)
    slip_notional = sum(t["notional"] for t in slip_trades)
    total_slip_usd = sum(t["slippage_usd"] for t in slip_trades)
    vw_slip_bps = (total_slip_usd / slip_notional * 10_000) if slip_notional > 1e-9 else None
    trade_explicit_usd = sum(t["explicit_cost_usd"] for t in trade_audits)
    vw_explicit_bps = (trade_explicit_usd / total_notional * 10_000) if total_notional > 1e-9 else None
    if trade_audits and missing_open_trades == 0 and vw_slip_bps is not None and vw_explicit_bps is not None:
        vw_total_exec_bps: float | None = vw_slip_bps + vw_explicit_bps
    else:
        vw_total_exec_bps = None

    final_accrued_div = float(latest["accrued_dividends"])
    net_div_tax = dividend_tax_withheld - tax_refunds
    net_dividends = gross_dividends - net_div_tax
    net_interest = interest_gross - interest_tax
    total_pnl = float(latest["nav"]) - net_contributed
    non_trade_fees_and_tax = (total_commissions + total_fees + other_taxes) - trade_explicit_usd
    pnl_reconstructed = (
        realized_pnl + final_unrealized + net_dividends + final_accrued_div + net_interest - non_trade_fees_and_tax
    )
    accounting_residual = total_pnl - pnl_reconstructed

    pj_path: Path | None = None
    if paper_journal_path is not None:
        pj_path = Path(paper_journal_path)
    elif use_linked_paper_journal and config.paper_journal_path:
        pj_path = Path(config.paper_journal_path)
    paper_cmp: dict | None = None
    if pj_path is not None and pj_path.exists():
        paper_cmp = _reconcile_against_paper(daily_df, trade_audits, pj_path, config, price_maps)

    broker_check: dict | None = None
    if broker_nav is not None or broker_cash is not None:
        broker_check = {
            "ledger_nav": float(latest["nav"]),
            "broker_nav": broker_nav,
            "nav_diff_usd": (float(latest["nav"]) - broker_nav) if broker_nav is not None else None,
            "ledger_cash": cash,
            "broker_cash": broker_cash,
            "cash_diff_usd": (cash - broker_cash) if broker_cash is not None else None,
            "reconciled_within_1_usd": (
                (broker_nav is None or abs(float(latest["nav"]) - broker_nav) <= 1.0)
                and (broker_cash is None or abs(cash - broker_cash) <= 1.0)
            ),
        }

    alerts: list[str] = []
    if latched_risk_status == "HARD_STOP_LIQUIDATE":
        alerts.append(
            f"HARD_STOP_LATCHED: {persisted['reason']} (requires manual unlock-risk after review)"
        )
    elif latched_risk_status == "WARN_FREEZE":
        alerts.append(
            f"WARN_FREEZE_LATCHED: {persisted['reason']} (equity & duration adds frozen until unlock-risk)"
        )
    if not valuation_verified:
        alerts.append("valuation_unverified_pending_corporate_action_reconciliation")
    if negative_cash_days > 0:
        alerts.append(f"negative_cash_days:{negative_cash_days}")
    for gw in sorted(set(gfv_warnings)):
        alerts.append(gw)
    for us in sorted(set(unrecorded_splits)):
        alerts.append(us)
    for ud in sorted(set(unrecorded_dividends)):
        alerts.append(ud)
    if missing_open_trades > 0:
        alerts.append(f"slippage_missing_open:{missing_open_trades}")
    if vw_total_exec_bps is not None and vw_total_exec_bps > config.stress_leg_cost_bps:
        alerts.append(f"high_execution_cost:{vw_total_exec_bps:.1f}bps>{config.stress_leg_cost_bps:.1f}bps")
    if paper_cmp:
        if paper_cmp.get("sleeve_match") is False:
            alerts.append(f"sleeve_mismatch:live={paper_cmp['live_sleeve']},paper={paper_cmp['paper_sleeve']}")
        if paper_cmp.get("unmatched_paper_signals"):
            alerts.append(f"unmatched_paper_signals:{len(paper_cmp['unmatched_paper_signals'])}")
        if paper_cmp.get("unmatched_paper_sleeve_switches"):
            alerts.append(f"unmatched_paper_sleeve_switches:{len(paper_cmp['unmatched_paper_sleeve_switches'])}")
    if broker_check and not broker_check["reconciled_within_1_usd"]:
        alerts.append("broker_balance_mismatch")

    summary = {
        "account_name": config.account_name,
        "as_of": end_date,
        "first_date": first_date,
        "valuation_days": len(daily_df),
        "valuation_verified": valuation_verified,
        "nav": float(latest["nav"]),
        "cash": cash,
        "settled_cash": settled_cash,
        "accrued_dividends": final_accrued_div,
        "market_value": float(latest["market_value"]),
        "net_contributed": net_contributed,
        "total_pnl_usd": total_pnl,
        "twr_return_pct": float(latest["twr_return_pct"]),
        "current_drawdown_pct": current_dd_pct,
        "risk_reference_drawdown_pct": risk_ref_dd_pct,
        "max_drawdown_pct": max_dd_pct,
        "instant_risk_status": _risk_gate_status(risk_ref_dd_pct, config),
        "risk_status": latched_risk_status,
        "risk_state": persisted,
        "warn_drawdown_pct": config.warn_drawdown_pct,
        "hard_stop_drawdown_pct": config.hard_stop_drawdown_pct,
        "equity_symbol": config.equity_symbol,
        "equity_weight_pct": float(latest["equity_weight_pct"]),
        "active_sleeve": str(latest["active_sleeve"]),
        "positions": final_positions,
        "pnl_attribution": {
            "realized_pnl_usd": realized_pnl,
            "unrealized_pnl_usd": final_unrealized,
            "gross_dividends_usd": gross_dividends,
            "dividend_tax_withheld_usd": dividend_tax_withheld,
            "qii_tax_refunds_usd": tax_refunds,
            "net_dividend_tax_usd": net_div_tax,
            "effective_dividend_tax_rate_pct": (net_div_tax / gross_dividends * 100.0) if gross_dividends > 1e-9 else 0.0,
            "net_dividends_usd": net_dividends,
            "accrued_dividends_usd": final_accrued_div,
            "net_interest_usd": net_interest,
            "total_commissions_usd": total_commissions,
            "total_fees_usd": total_fees,
            "non_trade_fees_and_tax_usd": non_trade_fees_and_tax,
            "accounting_residual_usd": accounting_residual,
        },
        "execution_audit": {
            "trade_count": len(trade_audits),
            "slippage_covered_trades": len(slip_trades),
            "slippage_missing_open_trades": missing_open_trades,
            "slippage_coverage_pct": (len(slip_trades) / len(trade_audits) * 100.0) if trade_audits else 100.0,
            "total_traded_notional_usd": total_notional,
            "total_slippage_usd": total_slip_usd,
            "vw_slippage_bps": vw_slip_bps,
            "vw_explicit_cost_bps": vw_explicit_bps,
            "vw_total_execution_bps": vw_total_exec_bps,
            "backtest_leg_cost_bps": config.backtest_leg_cost_bps,
            "stress_leg_cost_bps": config.stress_leg_cost_bps,
            "trades": trade_audits,
        },
        "negative_cash_days": negative_cash_days,
        "gfv_warnings": sorted(set(gfv_warnings)),
        "unrecorded_splits": sorted(set(unrecorded_splits)),
        "unrecorded_dividends": sorted(set(unrecorded_dividends)),
        "paper_reconciliation": paper_cmp,
        "broker_check": broker_check,
        "alerts": alerts,
    }

    summary["is_completed_session"] = is_completed_session
    # Only overwrite official persisted reconciliation files on completed NYSE sessions (not intraday/future as_of).
    if is_completed_session:
        daily_df.to_csv(ledger_dir / "daily_nav.csv", index=False)
        (ledger_dir / "reconciliation.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
        )
    return summary


def _reconcile_against_paper(
    live_daily: pd.DataFrame,
    trade_audits: list[dict],
    paper_journal_path: Path,
    config: LiveLedgerConfig,
    price_maps: dict[str, pd.DataFrame] | None = None,
) -> dict | None:
    pj = pd.read_csv(paper_journal_path)
    if pj.empty:
        return None
    pj["data_through"] = pj["data_through"].astype(str)
    pj["next_session"] = pj["next_session"].astype(str)
    pj["_pre_open"] = pj.get("logged_before_open", pd.Series("", index=pj.index)).astype(str).str.strip().str.lower() == "true"
    pj_daily = pj.drop_duplicates(subset=["data_through"], keep="last")
    merged = pd.merge(
        live_daily[["date", "unit_nav", "equity_weight_pct", "active_sleeve"]],
        pj_daily[["data_through", "equity", "weight", "sleeve_next_session", "next_open_signal", "next_session"]],
        left_on="date",
        right_on="data_through",
        how="inner",
    )
    if merged.empty:
        return {
            "paper_journal_path": str(paper_journal_path),
            "overlap_days": 0,
            "tracking_sample_sufficient": False,
            "note": "no overlapping dates between live ledger and paper journal yet",
        }
    first = merged.iloc[0]
    last = merged.iloc[-1]
    overlap_days = len(merged)
    live_overlap_ret = (float(last["unit_nav"]) / float(first["unit_nav"]) - 1.0) * 100.0
    paper_overlap_ret = (float(last["equity"]) / float(first["equity"]) - 1.0) * 100.0
    tracking_diff_pct = live_overlap_ret - paper_overlap_ret

    paper_weight_pct = float(last["weight"]) * 100.0
    live_weight_pct = float(last["equity_weight_pct"])

    approved_pj = pj.loc[pj["_pre_open"]].drop_duplicates(subset=["next_session"], keep="last").sort_values("next_session")
    approved_up_to_last = approved_pj.loc[approved_pj["next_session"] <= str(last["date"])]
    paper_sleeve = (
        str(approved_up_to_last["sleeve_next_session"].iloc[-1]).strip()
        if not approved_up_to_last.empty
        else "tbills"
    )
    live_sleeve = str(last["active_sleeve"])
    sleeve_match = (live_sleeve == paper_sleeve) if live_weight_pct < 99.0 else True

    live_sides: dict[tuple[str, str], set[str]] = {}
    live_net_shares: dict[tuple[str, str], float] = {}
    for t in trade_audits:
        key = (t["date"], t["symbol"])
        live_sides.setdefault(key, set()).add(t["side"])
        signed = t["shares"] if t["side"] == "BUY" else -t["shares"]
        live_net_shares[key] = live_net_shares.get(key, 0.0) + signed

    live_by_date = live_daily.set_index("date")
    live_start = str(live_daily["date"].iloc[0])
    live_end = str(live_daily["date"].iloc[-1])

    # 1. Net signed share direction AND end-of-day weight-completion equity signal matching.
    unmatched: list[dict] = []
    for _, prow in approved_pj.iterrows():
        sig = str(prow.get("next_open_signal", "")).upper()
        exec_date = str(prow["next_session"])
        if sig not in {"BUY", "SELL", "REBALANCE"} or not (live_start <= exec_date <= live_end):
            continue
        sides = live_sides.get((exec_date, config.equity_symbol), set())
        net_sh = live_net_shares.get((exec_date, config.equity_symbol), 0.0)
        tw = _opt_float(prow.get("next_open_target_weight"))
        pw = _opt_float(prow.get("weight"))
        expected_side: str | None = None
        if sig == "BUY":
            expected_side = "BUY"
        elif sig == "SELL":
            expected_side = "SELL"
        elif sig == "REBALANCE" and tw is not None and pw is not None:
            if tw > pw + 1e-6:
                expected_side = "BUY"
            elif tw < pw - 1e-6:
                expected_side = "SELL"

        if expected_side == "BUY":
            direction_ok = net_sh > 1e-9
        elif expected_side == "SELL":
            direction_ok = net_sh < -1e-9
        else:
            direction_ok = bool(sides) and abs(net_sh) > 1e-9

        if not direction_ok:
            unmatched.append({
                "exec_date": exec_date,
                "paper_signal": sig,
                "reason": "missing_or_wrong_net_direction",
                "expected_side": expected_side or "BUY_OR_SELL",
                "observed_sides": sorted(sides),
                "observed_net_shares": round(net_sh, 6),
            })
            continue

        # Verify EOD weight completion (allow integer-share rounding, catch stubs & partial fills).
        if exec_date in live_by_date.index:
            eod_w_pct = float(live_by_date.loc[exec_date, "equity_weight_pct"])
            eod_nav = float(live_by_date.loc[exec_date, "nav"])
            if sig == "SELL":
                if eod_w_pct > 0.5:
                    unmatched.append({
                        "exec_date": exec_date,
                        "paper_signal": sig,
                        "reason": "incomplete_exit",
                        "expected_weight_pct": 0.0,
                        "observed_eod_weight_pct": round(eod_w_pct, 2),
                    })
            elif tw is not None:
                target_pct = tw * 100.0
                one_share_pct = 0.0
                if price_maps and config.equity_symbol in price_maps and eod_nav > 1e-9:
                    pm = price_maps[config.equity_symbol]
                    if exec_date in pm.index:
                        one_share_pct = float(pm.loc[exec_date, "Close"]) / eod_nav * 100.0
                tol_pct = max(3.5, 1.5 * one_share_pct)
                if abs(eod_w_pct - target_pct) > tol_pct:
                    unmatched.append({
                        "exec_date": exec_date,
                        "paper_signal": sig,
                        "reason": "partial_fill_weight_drift",
                        "expected_weight_pct": round(target_pct, 2),
                        "observed_eod_weight_pct": round(eod_w_pct, 2),
                        "tolerance_pct": round(tol_pct, 2),
                    })

    # 2. Dual-leg + EOD-sleeve + cash-deployment rotation matching (catches 1-share VGIT + uninvested cash!).
    unmatched_switches: list[dict] = []
    prev_slv: str | None = None
    for _, prow in approved_pj.iterrows():
        exec_date = str(prow["next_session"])
        slv = str(prow.get("sleeve_next_session", "")).strip()
        if slv not in {"tbills", "treasury"}:
            continue
        if prev_slv is not None and slv != prev_slv and live_start <= exec_date <= live_end:
            old_sym = config.treasury_symbol if prev_slv == "treasury" else config.tbill_symbol
            new_sym = config.treasury_symbol if slv == "treasury" else config.tbill_symbol
            net_old = live_net_shares.get((exec_date, old_sym), 0.0)
            net_new = live_net_shares.get((exec_date, new_sym), 0.0)
            sold_old = net_old < -1e-9
            bought_new = net_new > 1e-9
            eod_slv = str(live_by_date.loc[exec_date, "active_sleeve"]) if exec_date in live_by_date.index else "unknown"
            eod_nav = float(live_by_date.loc[exec_date, "nav"]) if exec_date in live_by_date.index else 0.0
            eod_cash = float(live_by_date.loc[exec_date, "cash"]) if exec_date in live_by_date.index else 0.0
            eod_cash_pct = (eod_cash / eod_nav * 100.0) if eod_nav > 1e-9 else 0.0
            max_idle_cash_pct = max(5.0, config.cash_buffer_pct + 3.0)
            cash_deployed = eod_cash_pct <= max_idle_cash_pct
            prior_dates = live_daily.loc[live_daily["date"] < exec_date, "active_sleeve"]
            held_old_before = (not prior_dates.empty and str(prior_dates.iloc[-1]) in {prev_slv, "mixed"})
            legs_ok = bought_new and (sold_old or not held_old_before) and (eod_slv == slv) and cash_deployed
            if not legs_ok:
                unmatched_switches.append({
                    "exec_date": exec_date,
                    "from_sleeve": prev_slv,
                    "to_sleeve": slv,
                    "expected_sell": old_sym,
                    "sold_old": sold_old,
                    "expected_buy": new_sym,
                    "bought_new": bought_new,
                    "observed_eod_sleeve": eod_slv,
                    "observed_eod_cash_pct": round(eod_cash_pct, 2),
                    "cash_deployed": cash_deployed,
                })
        prev_slv = slv

    return {
        "paper_journal_path": str(paper_journal_path),
        "overlap_start": str(first["date"]),
        "overlap_end": str(last["date"]),
        "overlap_days": overlap_days,
        "tracking_sample_sufficient": overlap_days >= 2,
        "live_overlap_return_pct": live_overlap_ret,
        "paper_overlap_return_pct": paper_overlap_ret,
        "tracking_diff_pct": tracking_diff_pct,
        "tracking_diff_bps": tracking_diff_pct * 100.0,
        "live_equity_weight_pct": live_weight_pct,
        "paper_equity_weight_pct": paper_weight_pct,
        "weight_drift_pct": live_weight_pct - paper_weight_pct,
        "live_sleeve": live_sleeve,
        "paper_sleeve": paper_sleeve,
        "sleeve_match": sleeve_match,
        "unmatched_paper_signals": unmatched,
        "unmatched_paper_sleeve_switches": unmatched_switches,
    }


def _round_shares(raw_shares: float, allow_fractional: bool) -> float:
    if raw_shares <= 0:
        return 0.0
    if allow_fractional:
        return round(raw_shares, 4)
    return float(math.floor(raw_shares))


def _allocate_buy_orders(
    buy_legs: list[tuple[str, float, str, float | None]],
    *,
    ref_prices: dict[str, float],
    total_available_cash: float,
    cash_floor: float,
    est_commission_per_order: float,
    allow_fractional: bool,
    step_start: int,
) -> tuple[list[dict], float, float]:
    """Size and assign non-overlapping worst-case max_limit_price across all BUY legs.

    Each leg is ``(symbol, shares, reason, max_leg_budget_usd)``. Guarantees mathematically that:
    1. Even if EVERY buy leg fills simultaneously at its ``max_limit_price``, total spend +
       estimated commissions + ``cash_floor`` <= ``total_available_cash``.
    2. No individual leg can exceed its approved notional cap ``max_leg_budget_usd`` (e.g., equity
       buy can never breach ``nav * target_eq_weight - current_eq_mv`` even if cash sleeve is frozen).
    """
    active: list[tuple[str, float, str, float | None]] = []
    for sym, qty, reason, cap_usd in buy_legs:
        if qty <= 1e-9:
            continue
        if cap_usd is not None:
            capped_q = min(qty, _round_shares(max(0.0, cap_usd) / ref_prices[sym], allow_fractional))
            if capped_q <= 1e-9:
                continue
            qty = capped_q
        active.append((sym, qty, reason, cap_usd))
    if not active:
        return [], 0.0, 0.0

    # Trim active legs if estimated spend + fees + cash_floor exceeds available cash.
    while active:
        fee_reserve = len(active) * est_commission_per_order
        spendable = max(0.0, total_available_cash - cash_floor - fee_reserve)
        est_total = sum(qty * ref_prices[sym] for sym, qty, _, _ in active)
        if est_total <= spendable + 1e-6:
            break
        scale = spendable / est_total if est_total > 0 else 0.0
        trimmed = []
        for sym, qty, reason, cap_usd in active:
            new_qty = _round_shares(qty * scale, allow_fractional)
            if new_qty > 1e-9:
                trimmed.append((sym, new_qty, reason, cap_usd))
        if trimmed == active:
            sym_l, qty_l, rsn_l, cap_l = active[-1]
            new_l = qty_l - (0.0001 if allow_fractional else 1.0)
            active = [*active[:-1], *([(sym_l, new_l, rsn_l, cap_l)] if new_l > 1e-9 else [])]
        else:
            active = trimmed

    if not active:
        return [], 0.0, 0.0

    fee_reserve = len(active) * est_commission_per_order
    spendable = max(0.0, total_available_cash - cash_floor - fee_reserve)
    est_total = sum(qty * ref_prices[sym] for sym, qty, _, _ in active)

    orders: list[dict] = []
    worst_case_total = 0.0
    step_no = step_start
    for sym, qty, reason, cap_usd in active:
        est_notional = qty * ref_prices[sym]
        # Disjoint proportional budget, strictly bounded by per-leg approved cap_usd!
        leg_budget = spendable * (est_notional / est_total) if est_total > 0 else 0.0
        if cap_usd is not None:
            leg_budget = min(leg_budget, max(0.0, cap_usd))
        max_px = math.floor((leg_budget / qty) * 10_000) / 10_000
        worst_case_total += qty * max_px
        orders.append({
            "step": step_no,
            "side": "BUY",
            "symbol": sym,
            "shares": qty,
            "ref_price": ref_prices[sym],
            "max_limit_price": max_px,
            "est_notional_usd": est_notional,
            "worst_case_notional_usd": round(qty * max_px, 4),
            "reason": reason,
        })
        step_no += 1
    return orders, round(worst_case_total, 4), fee_reserve


def plan_next_orders(
    ledger_dir: Path,
    *,
    paper_journal_path: Path | None = None,
    price_overrides: dict[str, float] | None = None,
    price_fetcher: PriceFetcher = fetch_raw_daily_prices,
    as_of: str | None = None,
    now: datetime | None = None,
    stage: str = "all",
    available_cash_override: float | None = None,
    pending_buy_usd: float = 0.0,
    allow_same_session_intraday: bool = False,
) -> dict:
    """Compute concrete next-open or Stage-2 intraday share orders from live holdings and latest
    approved paper signal.

    Guarantees:
    - Checks persisted HARD_STOP_LIQUIDATE BEFORE touching historical market feeds or paper_journal.csv.
    - Formal planning valuation ALWAYS uses the latest completed NYSE session (rejecting stale/future as_of).
    - Requires valid signal whitelist, non-negative capped weight, and ``data_through_close <= logged_at <= now < cutoff``.
    - Never emits binding BUY limit orders that depend on unexecuted SELL proceeds: when SELLs are required,
      emits executable SELL orders only and puts estimated follow-on buys in ``pending_stage2_preview``.
    - Enforces disjoint per-leg notional caps AND worst-case cash/fee/buffer constraints on all BUY legs.
    """
    from zoneinfo import ZoneInfo

    stage_norm = str(stage or "all").strip().lower()
    if stage_norm not in VALID_PLAN_STAGES:
        raise ValueError(f"stage must be one of {sorted(VALID_PLAN_STAGES)}, got {stage!r}")
    pending_res = _finite_nonneg(pending_buy_usd, "pending_buy_usd")

    ledger_dir = Path(ledger_dir)
    config = load_config(ledger_dir)
    events = load_events(ledger_dir)
    if events.empty:
        raise ValueError(f"Ledger {ledger_dir / 'ledger.csv'} has no events yet; record a DEPOSIT first")

    ny = ZoneInfo("America/New_York")
    run_now_ny = (now or datetime.now(UTC)).astimezone(ny)
    today_ny_str = run_now_ny.date().strftime("%Y-%m-%d")
    latest_completed = _latest_completed_nyse_session(now)
    if as_of is not None:
        req_as_of = _validate_date(as_of)
        if req_as_of != latest_completed:
            raise ValueError(
                f"plan_next_orders requires formal valuation at latest completed NYSE session "
                f"({latest_completed}), got stale/future as_of={req_as_of}"
            )
    recon_as_of = latest_completed
    first_date = str(events["date"].iloc[0])

    # Replay live positions & cash through today first (available even if historical feed fails during HARD_STOP!).
    live_cutoff_date = max(recon_as_of, today_ny_str)
    live_events = events.loc[events["date"] <= live_cutoff_date].copy()
    cash, held_shares, _ = _replay_positions_only(live_events)
    base_avail_cash = (
        _finite_nonneg(available_cash_override, "available_cash_override")
        if available_cash_override is not None
        else cash
    )
    avail_cash = max(0.0, base_avail_cash - pending_res)
    overrides = {k.strip().upper(): float(v) for k, v in (price_overrides or {}).items()}

    # Step 1: Check ALREADY-LATCHED HARD_STOP_LIQUIDATE BEFORE running reconcile_ledger!
    # A broken historical feed or missing unheld-symbol price can NEVER block emergency liquidation.
    persisted_state = load_risk_state(ledger_dir)
    recon_positions: dict[str, dict] = {}
    if persisted_state["status"] == "HARD_STOP_LIQUIDATE":
        risk_status = "HARD_STOP_LIQUIDATE"
        risk_state = persisted_state
        current_dd_pct = float(persisted_state.get("trigger_drawdown_pct") or 0.0)
        valuation_verified = True
        unrecorded_divs: list[str] = []
    elif first_date <= recon_as_of:
        recon = reconcile_ledger(
            ledger_dir,
            as_of=recon_as_of,
            price_fetcher=price_fetcher,
            paper_journal_path=None,
            use_linked_paper_journal=False,
            now=now,
        )
        risk_status = recon["risk_status"]
        risk_state = recon["risk_state"]
        current_dd_pct = float(recon["current_drawdown_pct"])
        valuation_verified = bool(recon["valuation_verified"])
        unrecorded_divs = list(recon["unrecorded_dividends"])
        recon_positions = recon["positions"]
    else:
        risk_state = persisted_state
        risk_status = risk_state["status"]
        current_dd_pct = 0.0
        valuation_verified = True
        unrecorded_divs = []

    def _resolve_ref_prices(px_end: str, symbols: tuple[str, ...]) -> dict[str, float]:
        out_px: dict[str, float] = {}
        px_start = (pd.Timestamp(px_end) - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
        for sym in symbols:
            if sym in overrides:
                out_px[sym] = _finite_pos(overrides[sym], f"price_override[{sym}]")
            elif sym in recon_positions:
                out_px[sym] = float(recon_positions[sym]["last_close"])
            else:
                df_px = price_fetcher(sym, px_start, px_end)
                out_px[sym] = float(df_px["Close"].iloc[-1])
        return out_px

    # Independent HARD_STOP_LIQUIDATE path: only resolves quotes for ACTUALLY HELD symbols (+ tbill when buying!).
    if risk_status == "HARD_STOP_LIQUIDATE":
        held_syms = [s for s, q in held_shares.items() if q > 1e-9]
        needed_list = list(held_syms)
        if stage_norm == "buy" or (stage_norm == "all" and not any(s in {config.equity_symbol, config.treasury_symbol} for s in held_syms)):
            needed_list.append(config.tbill_symbol)
        needed_syms = tuple(dict.fromkeys(needed_list))
        ref_prices = _resolve_ref_prices(recon_as_of, needed_syms) if needed_syms else {}
        live_mvs = {s: held_shares.get(s, 0.0) * ref_prices[s] for s in ref_prices}
        nav = cash + sum(live_mvs.values())
        current_eq_shares = held_shares.get(config.equity_symbol, 0.0)
        current_eq_mv = live_mvs.get(config.equity_symbol, 0.0)
        current_eq_weight = (current_eq_mv / nav) if nav > 1e-9 else 0.0
        current_sleeve = _classify_sleeve(held_shares, live_mvs, config)
        cash_floor = nav * (config.cash_buffer_pct / 100.0)

        orders: list[dict] = []
        pending_stage2_preview: list[dict] = []
        step_no = 1
        eq_sell_shares = current_eq_shares if current_eq_shares > 1e-9 else 0.0
        vgit_shares = held_shares.get(config.treasury_symbol, 0.0)
        any_sell = (eq_sell_shares > 1e-9) or (vgit_shares > 1e-9)
        if stage_norm in {"all", "sell"}:
            if eq_sell_shares > 1e-9:
                orders.append({
                    "step": step_no,
                    "side": "SELL",
                    "symbol": config.equity_symbol,
                    "shares": eq_sell_shares,
                    "ref_price": ref_prices[config.equity_symbol],
                    "est_notional_usd": eq_sell_shares * ref_prices[config.equity_symbol],
                    "reason": "hard_stop_emergency_liquidation",
                })
                step_no += 1
            if vgit_shares > 1e-9:
                orders.append({
                    "step": step_no,
                    "side": "SELL",
                    "symbol": config.treasury_symbol,
                    "shares": vgit_shares,
                    "ref_price": ref_prices[config.treasury_symbol],
                    "est_notional_usd": vgit_shares * ref_prices[config.treasury_symbol],
                    "reason": "hard_stop_exit_duration_to_tbills",
                })
                step_no += 1

        worst_case_buy = 0.0
        fee_reserve = 0.0
        if stage_norm == "buy" or (stage_norm == "all" and not any_sell):
            sgov_px = ref_prices[config.tbill_symbol]
            raw_park = max(0.0, avail_cash - cash_floor - config.est_commission_per_order_usd)
            sgov_buy = _round_shares(raw_park / sgov_px, config.allow_fractional_shares)
            if sgov_buy * sgov_px > config.rebalance_min_trade_usd:
                b_orders, worst_case_buy, fee_reserve = _allocate_buy_orders(
                    [(config.tbill_symbol, sgov_buy, "hard_stop_park_in_tbills", None)],
                    ref_prices=ref_prices,
                    total_available_cash=avail_cash,
                    cash_floor=cash_floor,
                    est_commission_per_order=config.est_commission_per_order_usd,
                    allow_fractional=config.allow_fractional_shares,
                    step_start=step_no,
                )
                orders.extend(b_orders)
        elif stage_norm == "all" and any_sell:
            est_post = avail_cash + sum(o["est_notional_usd"] for o in orders)
            pending_stage2_preview.append({
                "side": "BUY",
                "symbol": config.tbill_symbol,
                "est_cash_after_sell_usd": round(est_post, 2),
                "executable_now": False,
                "reason": "hard_stop_park_in_tbills_after_sell_fill",
            })

        return {
            "account_name": config.account_name,
            "stage": stage_norm,
            "paper_data_through": None,
            "next_session": None,
            "logged_before_open": None,
            "signal_valid": True,
            "paper_signal": "HARD_STOP_OVERRIDE",
            "paper_target_weight_pct": 0.0,
            "paper_sleeve": "tbills",
            "live_nav": nav,
            "live_cash": cash,
            "available_cash_used": avail_cash,
            "pending_buy_reserved_usd": pending_res,
            "reserved_cash_buffer_usd": round(cash_floor, 4),
            "reserved_fees_usd": fee_reserve,
            "worst_case_total_buy_usd": worst_case_buy,
            "live_current_drawdown_pct": current_dd_pct,
            "risk_status": risk_status,
            "current_equity_weight_pct": current_eq_weight * 100.0,
            "target_equity_weight_pct": 0.0,
            "current_sleeve": current_sleeve,
            "target_sleeve": "tbills",
            "target_sleeve_symbol": config.tbill_symbol,
            "ref_prices": ref_prices,
            "blocks": [
                f"HARD_STOP_LIQUIDATE: latched ({risk_state['reason']}); "
                "independent emergency de-risking active until manual unlock-risk"
            ],
            "incomplete_stage1_sells": [],
            "pending_stage2_preview": pending_stage2_preview,
            "action_required": len(orders) > 0,
            "orders": orders,
        }

    # Standard signal-driven planning requires a valid, adjacent, unexpired, pre-cutoff paper journal row.
    pj_path = Path(paper_journal_path) if paper_journal_path else (
        Path(config.paper_journal_path) if config.paper_journal_path else None
    )
    if pj_path is None or not pj_path.exists():
        raise FileNotFoundError(f"Paper journal not found: {pj_path}")
    pj = pd.read_csv(pj_path)
    if pj.empty:
        raise ValueError(f"Paper journal is empty: {pj_path}")
    sig_row = pj.iloc[-1]

    data_through = str(sig_row["data_through"]).strip()
    next_session = str(sig_row["next_session"]).strip()
    logged_before_open_flag = str(sig_row.get("logged_before_open", "")).strip().lower() == "true"
    raw_logged_at = str(sig_row.get("logged_at_utc", "")).strip()
    paper_signal = str(sig_row.get("next_open_signal", "")).strip().upper()
    tw_val = sig_row.get("next_open_target_weight")
    try:
        paper_target_weight = None if pd.isna(tw_val) or str(tw_val).strip() == "" else float(tw_val)
    except ValueError:
        paper_target_weight = float("nan")
    paper_sleeve = str(sig_row.get("sleeve_next_session", "")).strip()
    paper_alert = "" if pd.isna(sig_row.get("alert", "")) else str(sig_row.get("alert", "")).strip()
    paper_sleeve_warn = "" if pd.isna(sig_row.get("sleeve_data_warning", "")) else str(sig_row.get("sleeve_data_warning", "")).strip()
    paper_stop = str(sig_row.get("stop", "")).strip().lower() == "true"

    ref_prices = _resolve_ref_prices(
        max(recon_as_of, data_through),
        (config.equity_symbol, config.tbill_symbol, config.treasury_symbol),
    )
    live_mvs = {s: held_shares.get(s, 0.0) * ref_prices[s] for s in ref_prices}
    nav = cash + sum(live_mvs.values())
    current_eq_shares = held_shares.get(config.equity_symbol, 0.0)
    current_eq_mv = current_eq_shares * ref_prices[config.equity_symbol]
    current_eq_weight = (current_eq_mv / nav) if nav > 1e-9 else 0.0
    current_sleeve = _classify_sleeve(held_shares, live_mvs, config)
    cash_floor = nav * (config.cash_buffer_pct / 100.0)

    # Full approval chain validation (applies to ALL stages: all, sell, buy!).
    signal_close_ny = _nyse_session_close_ny(data_through)
    opens_ny = _nyse_session_open_ny(next_session)
    closes_ny = _nyse_session_close_ny(next_session)
    cutoff_ny = opens_ny - timedelta(minutes=config.cutoff_minutes_before_open)
    expected_next_session = _next_nyse_session(data_through)

    logged_at_ny: datetime | None = None
    if raw_logged_at:
        try:
            parsed_ts = datetime.fromisoformat(raw_logged_at)
            if parsed_ts.tzinfo is None:
                parsed_ts = parsed_ts.replace(tzinfo=UTC)
            logged_at_ny = parsed_ts.astimezone(ny)
        except ValueError:
            logged_at_ny = None

    same_session_sell_syms = set(
        live_events.loc[
            (live_events["date"] == next_session) & (live_events["event"] == "SELL"),
            "symbol",
        ].astype(str)
    )

    blocks: list[str] = []
    hard_block_all = False
    if paper_signal not in VALID_PAPER_SIGNALS:
        hard_block_all = True
        blocks.append(f"invalid_or_blocked_signal: {paper_signal!r} not in {sorted(VALID_PAPER_SIGNALS)}")
    if paper_sleeve not in {"tbills", "treasury"}:
        hard_block_all = True
        blocks.append(f"invalid_paper_sleeve: {paper_sleeve!r}")
    if paper_target_weight is not None:
        if not math.isfinite(paper_target_weight) or paper_target_weight < 0.0:
            hard_block_all = True
            blocks.append(f"invalid_negative_or_nan_target_weight: {paper_target_weight}")
        elif paper_target_weight > config.max_position_fraction + 1e-6:
            hard_block_all = True
            blocks.append(
                f"target_weight_exceeds_strategy_cap: signal={paper_target_weight:.4f} > cap={config.max_position_fraction:.4f}"
            )
    elif paper_signal in {"BUY", "REBALANCE"}:
        hard_block_all = True
        blocks.append(f"missing_target_weight_for_{paper_signal}")

    if expected_next_session != next_session:
        hard_block_all = True
        blocks.append(
            f"non_adjacent_next_session: data_through={data_through} expects {expected_next_session}, got {next_session}"
        )
    if not logged_before_open_flag:
        hard_block_all = True
        blocks.append("late_after_open: paper signal was not logged before NYSE open — emitting ZERO orders")
    elif logged_at_ny is None:
        hard_block_all = True
        blocks.append("missing_or_invalid_logged_at_utc: cannot independently verify pre-cutoff approval")
    else:
        if logged_at_ny < signal_close_ny:
            hard_block_all = True
            blocks.append(
                f"logged_before_signal_close: logged_at={logged_at_ny.strftime('%Y-%m-%d %H:%M:%S %Z')} < "
                f"close={signal_close_ny.strftime('%Y-%m-%d %H:%M %Z')} — emitting ZERO orders"
            )
        if logged_at_ny > run_now_ny:
            hard_block_all = True
            blocks.append(
                f"future_logged_at_timestamp: logged_at={logged_at_ny.strftime('%Y-%m-%d %H:%M:%S %Z')} > "
                f"now={run_now_ny.strftime('%Y-%m-%d %H:%M:%S %Z')} — emitting ZERO orders"
            )
        if logged_at_ny >= opens_ny or logged_at_ny >= cutoff_ny:
            hard_block_all = True
            blocks.append(
                f"logged_after_cutoff: logged_at={logged_at_ny.strftime('%Y-%m-%d %H:%M:%S %Z')} >= "
                f"cutoff={cutoff_ny.strftime('%Y-%m-%d %H:%M %Z')} — emitting ZERO orders"
            )
        if run_now_ny >= closes_ny:
            hard_block_all = True
            blocks.append(
                f"expired_signal: target session {next_session} already closed at {closes_ny.strftime('%Y-%m-%d %H:%M %Z')} — emitting ZERO orders"
            )
        elif run_now_ny >= cutoff_ny and stage_norm != "buy" and not allow_same_session_intraday:
            hard_block_all = True
            blocks.append(
                f"past_open_cutoff: current time {run_now_ny.strftime('%Y-%m-%d %H:%M %Z')} >= cutoff "
                f"{cutoff_ny.strftime('%Y-%m-%d %H:%M %Z')} for {next_session} — emitting ZERO orders"
            )

    def _blocked_plan() -> dict:
        return {
            "account_name": config.account_name,
            "stage": stage_norm,
            "paper_data_through": data_through,
            "next_session": next_session,
            "logged_before_open": logged_before_open_flag,
            "signal_valid": False,
            "paper_signal": paper_signal,
            "paper_target_weight_pct": (
                None if (paper_target_weight is None or not math.isfinite(paper_target_weight))
                else paper_target_weight * 100.0
            ),
            "paper_sleeve": paper_sleeve,
            "live_nav": nav,
            "live_cash": cash,
            "available_cash_used": avail_cash,
            "pending_buy_reserved_usd": pending_res,
            "reserved_cash_buffer_usd": round(cash_floor, 4),
            "reserved_fees_usd": 0.0,
            "worst_case_total_buy_usd": 0.0,
            "live_current_drawdown_pct": current_dd_pct,
            "risk_status": risk_status,
            "current_equity_weight_pct": current_eq_weight * 100.0,
            "target_equity_weight_pct": current_eq_weight * 100.0,
            "current_sleeve": current_sleeve,
            "target_sleeve": current_sleeve,
            "target_sleeve_symbol": config.treasury_symbol if current_sleeve == "treasury" else config.tbill_symbol,
            "ref_prices": ref_prices,
            "blocks": blocks,
            "incomplete_stage1_sells": [],
            "pending_stage2_preview": [],
            "action_required": False,
            "orders": [],
        }

    if hard_block_all:
        return _blocked_plan()

    # Determine target equity weight and freeze rules.
    if paper_signal == "SELL":
        target_eq_weight = 0.0
    elif paper_signal in {"BUY", "REBALANCE"} and paper_target_weight is not None:
        target_eq_weight = paper_target_weight
    else:
        target_eq_weight = current_eq_weight

    sleeve_frozen = False
    no_duration_buy = False
    target_sleeve = paper_sleeve

    if not valuation_verified:
        no_duration_buy = True
        if target_eq_weight > current_eq_weight + 1e-9:
            target_eq_weight = current_eq_weight
        blocks.append(
            f"valuation_unverified: reconcile {', '.join(unrecorded_divs[:3])} before adding equity/duration risk"
        )

    if risk_status == "WARN_FREEZE" or paper_stop:
        no_duration_buy = True
        if target_eq_weight > current_eq_weight + 1e-9:
            target_eq_weight = current_eq_weight
            blocks.append(
                f"WARN_FREEZE: blocking equity add ({current_dd_pct:.2f}%); SELL/de-risking still permitted"
            )
        if target_sleeve == "treasury" and current_sleeve != "treasury":
            sleeve_frozen = True
            target_sleeve = current_sleeve
            blocks.append(
                f"WARN_FREEZE: blocking rotation into {config.treasury_symbol} while drawdown gate is latched"
            )

    if (
        "missing_month_end" in paper_alert
        or "missing_month_end" in paper_sleeve_warn
        or "stale_bond_data" in paper_sleeve_warn
    ):
        sleeve_frozen = True
        target_sleeve = current_sleeve
        blocks.append(f"sleeve_switch_paused: {paper_sleeve_warn or paper_alert} — freezing cash sleeve (no bond trades)")

    target_sleeve_sym = config.treasury_symbol if target_sleeve == "treasury" else config.tbill_symbol
    other_sleeve_sym = config.tbill_symbol if target_sleeve == "treasury" else config.treasury_symbol

    # Intraday Stage-2 BUY requires BOTH broker-confirmed --available-cash AND a RELEVANT same-session funding SELL!
    if stage_norm == "buy" and run_now_ny >= cutoff_ny and not allow_same_session_intraday:
        expected_funding_syms: set[str] = set()
        if target_eq_weight > current_eq_weight + 1e-6:
            expected_funding_syms.update({config.tbill_symbol, config.treasury_symbol})
        if target_eq_weight < current_eq_weight - 1e-6 or paper_signal == "SELL":
            expected_funding_syms.add(config.equity_symbol)
        if not sleeve_frozen:
            expected_funding_syms.add(other_sleeve_sym)
        has_relevant_sell = bool(same_session_sell_syms & expected_funding_syms)
        if not has_relevant_sell:
            blocks.append(
                f"stage_buy_requires_relevant_sell: no funding SELL from {sorted(expected_funding_syms)} "
                f"recorded on {next_session} (observed sells={sorted(same_session_sell_syms)})"
            )
            return _blocked_plan()
        if available_cash_override is None:
            blocks.append(
                "stage_buy_requires_broker_available_cash: pass --available-cash <broker_usd> for intraday Stage 2 buys"
            )
            return _blocked_plan()

    investable_nav = nav * (1.0 - config.cash_buffer_pct / 100.0)

    # Step A: Equity leg delta.
    desired_eq_mv = nav * target_eq_weight if target_eq_weight > 0 else 0.0
    eq_delta_usd = desired_eq_mv - current_eq_mv
    eq_px = ref_prices[config.equity_symbol]
    eq_sell_shares = 0.0
    eq_buy_shares = 0.0
    if target_eq_weight == 0.0 and current_eq_shares > 1e-9:
        eq_sell_shares = current_eq_shares
    elif eq_delta_usd < -config.rebalance_min_trade_usd and current_eq_shares > 1e-9:
        eq_sell_shares = min(current_eq_shares, _round_shares(abs(eq_delta_usd) / eq_px, config.allow_fractional_shares))
    elif eq_delta_usd > config.rebalance_min_trade_usd:
        max_buy_usd = max(0.0, investable_nav - current_eq_mv)
        if stage_norm == "buy" or sleeve_frozen:
            max_buy_usd = min(max_buy_usd, max(0.0, avail_cash - cash_floor - config.est_commission_per_order_usd))
        buy_usd = min(eq_delta_usd, max_buy_usd)
        eq_buy_shares = _round_shares(buy_usd / eq_px, config.allow_fractional_shares)

    # Step B: Non-target sleeve liquidation (blocked if sleeve_frozen!).
    other_shares = held_shares.get(other_sleeve_sym, 0.0)
    other_sell_shares = 0.0 if sleeve_frozen else (other_shares if other_shares > 1e-9 else 0.0)
    incomplete_stage1_sells: list[dict] = []
    if stage_norm == "buy" and not sleeve_frozen and other_shares > 1e-9:
        incomplete_stage1_sells.append({"symbol": other_sleeve_sym, "remaining_shares": other_shares})
    if stage_norm == "buy" and eq_sell_shares > 1e-9:
        incomplete_stage1_sells.append({"symbol": config.equity_symbol, "remaining_shares": eq_sell_shares})

    # Step C: Target sleeve adjustment (respects sleeve_frozen AND no_duration_buy!).
    eq_sell_proceeds = eq_sell_shares * eq_px
    other_sell_proceeds = other_sell_shares * ref_prices[other_sleeve_sym]
    post_eq_mv = (current_eq_shares - eq_sell_shares + eq_buy_shares) * eq_px
    desired_sleeve_mv = max(0.0, investable_nav - post_eq_mv)
    cur_sleeve_shares = held_shares.get(target_sleeve_sym, 0.0)
    cur_sleeve_mv = cur_sleeve_shares * ref_prices[target_sleeve_sym]
    sleeve_delta_usd = desired_sleeve_mv - cur_sleeve_mv
    sleeve_px = ref_prices[target_sleeve_sym]
    sleeve_sell_shares = 0.0
    sleeve_buy_shares = 0.0

    funding_needed = max(
        0.0,
        eq_buy_shares * eq_px + cash_floor + config.est_commission_per_order_usd
        - avail_cash - other_sell_proceeds - eq_sell_proceeds,
    )
    if not sleeve_frozen and stage_norm != "buy" and funding_needed > 1e-6 and cur_sleeve_shares > 1e-9:
        raw_need_shares = funding_needed / sleeve_px
        min_sell = round(raw_need_shares, 4) if config.allow_fractional_shares else float(math.ceil(raw_need_shares))
        sleeve_sell_shares = min(cur_sleeve_shares, min_sell)
        avail_for_eq = max(
            0.0,
            avail_cash + eq_sell_proceeds + other_sell_proceeds + sleeve_sell_shares * sleeve_px
            - cash_floor - config.est_commission_per_order_usd,
        )
        if eq_buy_shares * eq_px > avail_for_eq + 1e-6:
            eq_buy_shares = _round_shares(avail_for_eq / eq_px, config.allow_fractional_shares)
    elif not sleeve_frozen and stage_norm != "buy" and sleeve_delta_usd < -config.rebalance_min_trade_usd and cur_sleeve_shares > 1e-9:
        sleeve_sell_shares = min(
            cur_sleeve_shares,
            _round_shares(abs(sleeve_delta_usd) / sleeve_px, config.allow_fractional_shares),
        )
    elif not sleeve_frozen and stage_norm != "sell" and sleeve_delta_usd > config.rebalance_min_trade_usd:
        if no_duration_buy and target_sleeve_sym == config.treasury_symbol:
            blocks.append(
                f"WARN_FREEZE: blocking net purchase of {config.treasury_symbol} duration (holding proceeds in USD cash)"
            )
        elif stage_norm == "buy" and target_sleeve_sym in same_session_sell_syms:
            # Never buy back the same cash-sleeve ETF just sold on this session to fund equity!
            pass
        else:
            min_sleeve_buy_usd = (
                max(config.rebalance_min_trade_usd, eq_px)
                if (eq_buy_shares > 1e-9 and cur_sleeve_shares > 1e-9)
                else config.rebalance_min_trade_usd
            )
            if sleeve_delta_usd > min_sleeve_buy_usd:
                est_cash_after_sells_and_eq = avail_cash - eq_buy_shares * eq_px
                if stage_norm == "all":
                    est_cash_after_sells_and_eq += eq_sell_proceeds + other_sell_proceeds
                avail_for_sleeve = max(
                    0.0,
                    est_cash_after_sells_and_eq - cash_floor - config.est_commission_per_order_usd,
                )
                sleeve_buy_shares = _round_shares(
                    min(sleeve_delta_usd, avail_for_sleeve) / sleeve_px,
                    config.allow_fractional_shares,
                )

    orders: list[dict] = []
    pending_stage2_preview: list[dict] = []
    step_no = 1
    sell_legs = [
        (config.equity_symbol, eq_sell_shares, "equity_exit_or_trim"),
        (other_sleeve_sym, other_sell_shares, f"sleeve_rotate_out_to_{target_sleeve_sym}"),
        (target_sleeve_sym, sleeve_sell_shares, "fund_equity_buy"),
    ]
    any_sell_needed = any(qty > 1e-9 for _, qty, _ in sell_legs)

    if stage_norm in {"all", "sell"}:
        for sym, qty, reason in sell_legs:
            if qty > 1e-9:
                orders.append({
                    "step": step_no,
                    "side": "SELL",
                    "symbol": sym,
                    "shares": qty,
                    "ref_price": ref_prices[sym],
                    "est_notional_usd": qty * ref_prices[sym],
                    "reason": reason,
                })
                step_no += 1

    # Approved per-leg notional caps (equity buy can NEVER exceed approved target_eq_weight * NAV!).
    eq_buy_cap_usd = max(0.0, desired_eq_mv - current_eq_mv) if eq_buy_shares > 1e-9 else None
    sleeve_buy_cap_usd = max(0.0, desired_sleeve_mv - cur_sleeve_mv) if sleeve_buy_shares > 1e-9 else None

    worst_case_buy = 0.0
    fee_reserve = 0.0
    if stage_norm == "buy" or (stage_norm == "all" and not any_sell_needed):
        # Binding BUY orders ONLY from ALREADY-AVAILABLE confirmed cash (never hypothetical gross sell proceeds!).
        buy_orders, worst_case_buy, fee_reserve = _allocate_buy_orders(
            [
                (config.equity_symbol, eq_buy_shares, "equity_entry_or_add", eq_buy_cap_usd),
                (target_sleeve_sym, sleeve_buy_shares, "park_idle_cash_in_sleeve", sleeve_buy_cap_usd),
            ],
            ref_prices=ref_prices,
            total_available_cash=avail_cash,
            cash_floor=cash_floor,
            est_commission_per_order=config.est_commission_per_order_usd,
            allow_fractional=config.allow_fractional_shares,
            step_start=step_no,
        )
        orders.extend(buy_orders)
    elif stage_norm == "all" and any_sell_needed:
        # When SELLs are needed to fund BUYs, withhold executable BUY limits until Stage 1 sells fill!
        for sym, qty, reason in (
            (config.equity_symbol, eq_buy_shares, "equity_entry_or_add"),
            (target_sleeve_sym, sleeve_buy_shares, "park_idle_cash_in_sleeve"),
        ):
            if qty > 1e-9:
                pending_stage2_preview.append({
                    "side": "BUY",
                    "symbol": sym,
                    "est_shares": qty,
                    "ref_price": ref_prices[sym],
                    "est_notional_usd": round(qty * ref_prices[sym], 2),
                    "executable_now": False,
                    "reason": f"{reason}_after_stage1_sell_fill",
                })
        if pending_stage2_preview:
            blocks.append(
                "two_stage_required: execute Stage 1 SELL order(s), record real fill(s), "
                "then run `plan --stage buy --available-cash <broker_usd>` for binding BUY limits"
            )

    return {
        "account_name": config.account_name,
        "stage": stage_norm,
        "paper_data_through": data_through,
        "next_session": next_session,
        "logged_before_open": logged_before_open_flag,
        "signal_valid": True,
        "paper_signal": paper_signal,
        "paper_target_weight_pct": None if paper_target_weight is None else paper_target_weight * 100.0,
        "paper_sleeve": paper_sleeve,
        "live_nav": nav,
        "live_cash": cash,
        "available_cash_used": avail_cash,
        "pending_buy_reserved_usd": pending_res,
        "reserved_cash_buffer_usd": round(cash_floor, 4),
        "reserved_fees_usd": fee_reserve,
        "worst_case_total_buy_usd": worst_case_buy,
        "live_current_drawdown_pct": current_dd_pct,
        "risk_status": risk_status,
        "current_equity_weight_pct": current_eq_weight * 100.0,
        "target_equity_weight_pct": target_eq_weight * 100.0,
        "current_sleeve": current_sleeve,
        "target_sleeve": target_sleeve,
        "target_sleeve_symbol": target_sleeve_sym,
        "ref_prices": ref_prices,
        "blocks": blocks,
        "incomplete_stage1_sells": incomplete_stage1_sells,
        "pending_stage2_preview": pending_stage2_preview,
        "action_required": len(orders) > 0,
        "orders": orders,
    }
