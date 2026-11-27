"""Metric comparisons with explicit periods, definitions and evidence bridges."""

from __future__ import annotations

from datetime import date
from math import isclose, isfinite
from typing import Literal

from pydantic import BaseModel, ConfigDict


class MetricObservation(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    name: str
    value: float
    source: str
    period_type: Literal["FY", "MRQ", "TTM", "YTD", "NTM", "NEXT_Q", "NEXT_FY", "UNKNOWN"]
    definition: str
    unit: str = "USD"
    period_start: date | None = None
    period_end: date | None = None
    published_at: date | None = None
    accounting: Literal["GAAP", "NON_GAAP", "UNKNOWN"] = "UNKNOWN"
    fiscal_basis: str = "unknown"


def reconcile_metrics(left: MetricObservation, right: MetricObservation,
                      adjustments: list[float] | None = None, *, material: bool = True) -> dict:
    """Only a documented numeric bridge clears a same-period definition conflict.

    ``adjustments`` are sourced components added to left to reach right, in the
    same unit. Missing evidence is never silently assigned a zero adjustment.
    """
    differences = []
    for field in ("period_type", "period_start", "period_end", "accounting", "fiscal_basis",
                  "definition", "unit"):
        a, b = getattr(left, field), getattr(right, field)
        if a != b:
            differences.append(field)
    same_metric = left.name.strip().casefold() == right.name.strip().casefold()
    comparable = (not differences and same_metric and left.period_type != "UNKNOWN"
                  and left.definition.strip().lower() not in {"", "unknown"})
    bridge = (adjustments is not None and left.unit == right.unit
              and left.period_type == right.period_type
              and left.period_start == right.period_start and left.period_end == right.period_end
              and all(isfinite(v) for v in adjustments)
              and isclose(left.value + sum(adjustments), right.value, rel_tol=0.001, abs_tol=0.00001))
    period_difference = (left.period_type != right.period_type
                         and "UNKNOWN" not in (left.period_type, right.period_type))
    name = f"{left.name} {left.definition} {right.definition}".lower()
    if period_difference:
        category = "PERIOD"
    elif left.fiscal_basis != right.fiscal_basis:
        category = "FISCAL_CALENDAR"
    elif left.accounting != right.accounting:
        category = "GAAP_NON_GAAP"
    elif "capex" in name or "capital expenditure" in name:
        category = "GROSS_NET_CAPEX"
    elif "cash" in name and any(term in name for term in ("security", "securities", "restricted")):
        category = "CASH_SCOPE"
    elif "free cash flow" in name or "fcf" in name:
        category = "VENDOR_DEFINED_FCF"
    elif "vendor" in left.source.lower() or "vendor" in right.source.lower():
        category = "VENDOR_DEFINITION"
    else:
        category = "UNCLASSIFIED"

    same_value = isclose(left.value, right.value, rel_tol=0.001, abs_tol=0.00001)
    if comparable and same_value:
        grade, explanation = "A", "Matching values under the same period and definition."
    elif bridge and same_metric:
        grade, explanation = "A", f"Documented numeric bridge reconciles the difference ({category})."
    elif (period_difference and same_metric and left.unit == right.unit
          and left.definition == right.definition and left.accounting == right.accounting
          and left.fiscal_basis == right.fiscal_basis):
        grade, explanation = "A", "Different stated periods; the figures are not directly comparable."
    else:
        grade = "C" if material else "B"
        explanation = "Unresolved difference; obtain a sourced bridge before calling it reconciled."
    return {"metric": left.name, "grade": grade, "category": category, "differences": differences,
            "explanation": explanation, "risk_eligible": grade == "C",
            "left": left.model_dump(mode="json"), "right": right.model_dump(mode="json")}


def compare_as_of(left: dict, right: dict, as_of_date: str,
                  adjustments: list[float] | None = None, material: bool = True) -> dict:
    cutoff = date.fromisoformat(as_of_date)
    observations = [MetricObservation.model_validate(x) for x in (left, right)]
    if any(x.published_at is None or x.published_at > cutoff for x in observations):
        return {"grade": "UNAVAILABLE", "risk_eligible": False,
                "explanation": "Both observations require publication dates on or before as_of_date."}
    return reconcile_metrics(*observations, adjustments, material=material)


def filter_insider_records(
    records: list[dict], as_of_date: str, ticker: str | None = None, fetch_closes=None
) -> tuple[list[dict], int]:
    """Drop future or malformed transaction dates; detect and flag price anomalies.

    Transactions whose execution price deviates > +/-30% from the prevailing
    close price are tagged as status='PRICE_ANOMALY' and excluded from transaction aggregates.
    """
    cutoff = date.fromisoformat(as_of_date)
    kept = []
    close_map: dict[str, float] = {}

    if ticker:
        try:
            if fetch_closes:
                closes_series = fetch_closes(ticker, as_of_date)
            else:
                from tradingagents.dataflows.vendors.yahoo.ohlcv import load_ohlcv
                ohlcv = load_ohlcv(ticker, as_of_date)
                ohlcv = ohlcv[ohlcv["Date"].astype(str).str[:10] <= str(as_of_date)]
                closes_series = ohlcv.set_index("Date")["Close"] if not ohlcv.empty else None
            if closes_series is not None and not closes_series.empty:
                for d, c in closes_series.items():
                    close_map[str(d)[:10]] = float(c)
        except Exception:
            pass

    def _find_close(txn_date: str) -> float | None:
        if not close_map:
            return None
        if txn_date in close_map:
            return close_map[txn_date]
        prior = [k for k in sorted(close_map.keys()) if k <= txn_date]
        return close_map[prior[-1]] if prior else None

    for row in records:
        value = next((row[k] for k in ("transaction_date", "Start Date", "date") if k in row), None)
        try:
            parsed = date.fromisoformat(str(value)[:10])
        except (ValueError, TypeError):
            continue
        if parsed <= cutoff:
            # Check price anomaly
            price = None
            for pk in ("Price", "transaction_price", "price", "Transaction Price"):
                if pk in row and row[pk] not in (None, "", "null", "None"):
                    try:
                        p = float(str(row[pk]).replace(",", "").replace("$", ""))
                        if p > 0:
                            price = p
                            break
                    except ValueError:
                        pass
            if price is None:
                val = next((row[k] for k in ("Value", "amount", "value", "Amount") if k in row), None)
                shares = next((row[k] for k in ("Shares", "shares", "Shares Transacted") if k in row), None)
                if val is not None and shares is not None:
                    try:
                        v = float(str(val).replace(",", "").replace("$", ""))
                        s = float(str(shares).replace(",", ""))
                        if s > 0 and v > 0:
                            price = v / s
                    except (ValueError, ZeroDivisionError):
                        pass

            if price is not None and ticker:
                close = _find_close(parsed.isoformat())
                if close and close > 0:
                    deviation = abs(price - close) / close
                    if deviation > 0.30:
                        row["status"] = "PRICE_ANOMALY"
                        row["price_anomaly"] = True
                        row["anomaly_detail"] = (
                            f"Price ${price:.2f} deviates {deviation:.1%} from close ${close:.2f} "
                            "(option exercise or off-market grant; exclude from transaction aggregates)"
                        )

            kept.append(row)
    return kept, len(records) - len(kept)


RECONCILIATION_INSTRUCTION = """
Metric audit contract (apply before conclusions): every key metric must state
value | source | period type FY/MRQ/TTM/YTD/NTM/NEXT_Q/NEXT_FY/UNKNOWN | definition.
Source priority: official 8-K/10-Q/10-K disclosure > SEC XBRL facts > vendor fields.
Do not invent a period when a vendor does not state it. Test ALL explanations:
quarter vs FY/TTM and YTD cash flow; gross capex vs net capex after subsidies
(government grants/subsidies must be subtracted: Gross Capex − Less: Subsidies = Net Capex;
use 'Less:' to subtract subsidies, never write 'Add' or add subsidies to gross capex);
cash equivalents vs cash + securities + restricted cash; GAAP vs non-GAAP;
fiscal vs calendar year; vendor-defined free cash flow. Show sourced numeric
bridges for capex/subsidies, securities purchases and accounting adjustments.
A = reconciled (including clearly different periods), B = unresolved but immaterial,
C = unresolved and valuation-material. Put A/B in an appendix; only C may be used
as a data-conflict risk in subsequent debates. Missing evidence reduces confidence,
not expected returns by itself.
Before flagging any 'market cap / stock price scale mismatch' as a Class C conflict,
perform two arithmetic consistency checks:
(1) P/E * EPS ≈ Price (tolerance <= 10%)
(2) Market Cap / Price ≈ Shares Outstanding (tolerance <= 10%)
If both arithmetic checks pass (<= 10% discrepancy), the market cap and stock price
scales are mathematically verified and consistent; do NOT flag as a Class C conflict or data defect.
Insider transaction execution prices (which may reflect discounted option grants) must
NEVER participate in the market cap scale consistency check.
Use reconcile_fundamental_metrics for comparisons with known publication dates.
Forward EPS must state its forecast period (e.g. 0q, +1q, 0y, +1y consensus); compare
it with next-quarter company EPS guidance x 4 as a rough seasonality-sensitive
cross-check, never as a substitute annual forecast. If guidance is absent, say so.
Insider transactions with execution prices deviating > +/-30% from prevailing close
prices (such as option exercises at deep discount) must be flagged as PRICE_ANOMALY
and excluded from transaction averages and net purchase/sale totals. Report how many
future, invalid, or PRICE_ANOMALY insider records the data tool removed or flagged,
and cite 1-3 sample PRICE_ANOMALY records in the audit section.
"""
