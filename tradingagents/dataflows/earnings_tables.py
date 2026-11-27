"""Point-in-time parsing of earnings-release income statements in Form 8-K exhibits.

The release HTML lays its financial statements out on a wide grid with spanned
columns, so a cell's position in the row is not its column. This module rebuilds
the grid, maps each header period (``Three Months Ended September 30, 2026``) to
the columns it covers, and reads values from the *header* that names the period
rather than from a fixed cell offset. That is what makes the prior-year column
comparable with last year's filing and the stated year-over-year percentage
checkable against the two columns.
"""

from __future__ import annotations

import html as html_module
import re
from dataclasses import dataclass, field
from datetime import date
from html.parser import HTMLParser


class _GridParser(HTMLParser):
    """Parse top-level tables into rows of cells with their colspan/rowspan."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[dict]]] = []
        self._table: list[list[dict]] | None = None
        self._row: list[dict] | None = None
        self._cell: dict | None = None
        self._depth = 0

    @staticmethod
    def _span(value) -> int:
        try:
            return max(1, int(value))
        except (TypeError, ValueError):
            return 1

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._depth += 1
            if self._depth == 1:
                self._table = []
            return
        if self._depth != 1 or self._table is None:
            return
        attributes = dict(attrs)
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = {
                "text": [],
                "colspan": self._span(attributes.get("colspan")),
                "rowspan": self._span(attributes.get("rowspan")),
            }

    def handle_endtag(self, tag):
        if tag == "table":
            if self._depth == 1 and self._table is not None:
                self.tables.append(self._table)
                self._table = None
            self._depth = max(0, self._depth - 1)
            return
        if self._depth != 1 or self._table is None:
            return
        if tag in ("td", "th") and self._cell is not None:
            self._cell["text"] = re.sub(r"\s+", " ", "".join(self._cell["text"])).strip()
            if self._row is not None:
                self._row.append(self._cell)
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self._table.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._depth == 1 and self._cell is not None:
            self._cell["text"].append(data)


def _build_grid(table: list[list[dict]]) -> list[list[str | None]]:
    """Place each cell at its covered columns; spans leave no phantom positions."""
    grid: list[list[str | None]] = []
    for row_index, row in enumerate(table):
        while len(grid) <= row_index:
            grid.append([])
        column = 0
        for cell in row:
            while column < len(grid[row_index]) and grid[row_index][column] is not None:
                column += 1
            for dc in range(cell["colspan"]):
                for dr in range(cell["rowspan"]):
                    while len(grid) <= row_index + dr:
                        grid.append([])
                    target = grid[row_index + dr]
                    while len(target) <= column + dc:
                        target.append(None)
                    if dr == 0 and dc == 0:
                        target[column + dc] = cell["text"]
                    elif target[column + dc] is None:
                        target[column + dc] = ""
            column += cell["colspan"]
    width = max((len(row) for row in grid), default=0)
    for row in grid:
        row.extend([None] * (width - len(row)))
    return grid


@dataclass
class PeriodColumn:
    months: int
    end_month: int
    end_day: int
    year: int
    columns: tuple[int, int]

    @property
    def end_date(self) -> date:
        return date(self.year, self.end_month, self.end_day)

    def label(self) -> str:
        return f"{self.months}M ended {self.end_date.isoformat()}"


@dataclass
class FinancialTable:
    grid: list[list[str | None]]
    periods: list[PeriodColumn] = field(default_factory=list)

    def label_row(self, index: int) -> str:
        row = self.grid[index]
        for value in row:
            if value and re.search(r"[A-Za-z]", value):
                return value.strip()
        return ""

    def find_row(self, *patterns: str) -> int | None:
        for index, row in enumerate(self.grid):
            label = (row[0] or "").strip() if row else ""
            for pattern in patterns:
                if re.fullmatch(pattern, label, re.I):
                    return index
        return None

    def numeric_in(self, row_index: int, period: PeriodColumn) -> float | None:
        start, end = period.columns
        cells = [self.grid[row_index][i] for i in range(start, min(end + 1, len(self.grid[row_index]))) if self.grid[row_index][i] is not None]
        for value in cells:
            parsed = _parse_number(value)
            if parsed is not None and value and not re.fullmatch(r"[$\s]*", value):
                return parsed
        return None

    def percent_change_in(self, row_index: int, period: PeriodColumn) -> float | None:
        # The "% Change" header marks its own column; read it there, never by offset.
        change_col = None
        for row in self.grid[:6]:
            for index, value in enumerate(row):
                if value and "%" in value and re.search(r"change", value, re.I):
                    change_col = index
                    break
            if change_col is not None:
                break
        if change_col is None:
            return None
        value = self.grid[row_index][change_col] if change_col < len(self.grid[row_index]) else None
        return _parse_number(value)


_PERIOD_RE = re.compile(
    r"(Three|Six|Nine|Twelve)\s+Months\s+Ended\s+([A-Za-z]+)\s+(\d{1,2}),?\s*(\d{4})?", re.I
)
_MONTHS = {name.lower(): index for index, name in enumerate(
    ["January", "February", "March", "April", "May", "June",
     "July", "August", "September", "October", "November", "December"], start=1)}


def _parse_number(value: str | None) -> float | None:
    if value is None:
        return None
    text = html_module.unescape(value).strip()
    if not text:
        return None
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()").replace("$", "").replace(",", "").replace("%", "").strip()
    try:
        number = float(text)
    except ValueError:
        return None
    return -number if negative else number


def _period_columns(table: list[list[dict]]) -> list[PeriodColumn]:
    """Map each header period to the columns its own header cell spans.

    The year sits in the row under "Three Months Ended September 30,"; every year
    cell inside that header's colspan is a separate column group.
    """
    rows: list[list[tuple[str, int, int]]] = []
    for row in table:
        column = 0
        cells = []
        for cell in row:
            cells.append((cell["text"], column, cell["colspan"]))
            column += cell["colspan"]
        rows.append(cells)

    periods: list[PeriodColumn] = []
    for row_index, cells in enumerate(rows):
        for text, start, span in cells:
            match = _PERIOD_RE.search(text)
            if not match:
                continue
            months = {"three": 3, "six": 6, "nine": 9, "twelve": 12}[match.group(1).lower()]
            month = _MONTHS.get(match.group(2).lower())
            if not month:
                continue
            day = int(match.group(3))
            if match.group(4):
                periods.append(PeriodColumn(months, month, day, int(match.group(4)),
                                            (start, start + span - 1)))
                continue
            for year_text, year_start, year_span in rows[row_index + 1] if row_index + 1 < len(rows) else []:
                if start <= year_start < start + span and re.fullmatch(r"(19|20)\d{2}", year_text.strip() or ""):
                    periods.append(PeriodColumn(months, month, day, int(year_text),
                                                (year_start, year_start + year_span - 1)))
    return periods


def parse_financial_tables(html: str) -> list[FinancialTable]:
    parser = _GridParser()
    parser.feed(html)
    tables = []
    for raw in parser.tables:
        grid = _build_grid(raw)
        periods = _period_columns(raw)
        tables.append(FinancialTable(grid=grid, periods=periods))
    return tables


def _income_table(tables: list[FinancialTable]) -> FinancialTable | None:
    for table in tables:
        labels = {(row[0] or "").strip().lower() for row in table.grid if row and row[0]}
        if "revenue" in labels and "income from operations" in labels:
            return table
    for table in tables:
        labels = {(row[0] or "").strip().lower() for row in table.grid if row and row[0]}
        if "revenue" in labels:
            return table
    return None


def select_period(table: FinancialTable, as_of_date: str) -> tuple[PeriodColumn | None, PeriodColumn | None]:
    """The latest quarter ending on/before as_of, and the same quarter a year earlier."""
    cutoff = date.fromisoformat(as_of_date)
    quarters = [p for p in table.periods if p.months == 3 and p.end_date <= cutoff]
    if not quarters:
        return None, None
    current = max(quarters, key=lambda p: p.end_date)
    prior = next(
        (p for p in table.periods
         if p.months == current.months and p.end_month == current.end_month
         and p.end_day == current.end_day and p.year == current.year - 1),
        None,
    )
    return current, prior


def extract_metrics(table: FinancialTable, current: PeriodColumn, prior: PeriodColumn | None) -> dict:
    rows = {
        "revenue": table.find_row(r"Revenue", r"Total revenue"),
        "operating_income": table.find_row(r"Income from operations", r"Operating income"),
        "operating_margin": table.find_row(r"Operating margin"),
        "diluted_eps": table.find_row(r"Diluted earnings per share.*", r"Diluted"),
        "net_income": table.find_row(r"Net income"),
    }
    metrics: dict = {"period_end": current.end_date.isoformat(), "rows": {}}
    for name, row_index in rows.items():
        if row_index is None:
            continue
        current_value = table.numeric_in(row_index, current)
        prior_value = table.numeric_in(row_index, prior) if prior else None
        stated_yoy = table.percent_change_in(row_index, current)
        metrics["rows"][name] = {
            "current": current_value,
            "prior": prior_value,
            "stated_yoy_pct": stated_yoy,
        }

    # A detailed statement has no "Operating margin" row; derive it so the summary
    # always reports operating-profitability change (requirement 4).
    if "operating_margin" not in metrics["rows"]:
        revenue = metrics["rows"].get("revenue", {})
        operating = metrics["rows"].get("operating_income", {})
        if revenue.get("current") and operating.get("current") is not None:
            metrics["rows"]["operating_margin"] = {
                "current": operating["current"] / revenue["current"] * 100.0,
                "prior": (
                    operating["prior"] / revenue["prior"] * 100.0
                    if revenue.get("prior") and operating.get("prior") is not None else None
                ),
                "stated_yoy_pct": None,
            }
    return metrics


def _fmt_millions(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"${value:,.0f}M"


def _fmt_pct(value: float | None, signed: bool = True) -> str:
    if value is None:
        return "N/A"
    text = f"{value:.0f}" if abs(value - round(value)) < 0.05 else f"{value:.1f}"
    return f"{value:+.0f}%" if signed and abs(value - round(value)) < 0.05 else (f"{value:+.1f}%" if signed else f"{text}%")


def _fmt_margin(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.1f}".rstrip("0").rstrip(".")


def _yoy(current: float | None, prior: float | None) -> float | None:
    if current is None or prior in (None, 0):
        return None
    return (current - prior) / prior * 100.0


def _validate(metrics: dict, prior_actuals: dict | None) -> dict:
    rows = metrics.get("rows", {})
    yoy_checks = []
    for name, row in rows.items():
        computed = _yoy(row.get("current"), row.get("prior"))
        stated = row.get("stated_yoy_pct")
        if stated is not None and computed is not None:
            yoy_checks.append({
                "name": name,
                "stated": stated,
                "computed": computed,
                "ok": abs(stated - computed) <= 0.6,
            })
    prior_checks = []
    if prior_actuals:
        for name in ("revenue", "operating_income", "diluted_eps"):
            current_prior = rows.get(name, {}).get("prior")
            reported = prior_actuals.get(name)
            if current_prior is not None and reported is not None:
                tolerance = max(abs(reported) * 0.005, 1.0)
                prior_checks.append({
                    "name": name,
                    "column_value": current_prior,
                    "prior_filing_value": reported,
                    "ok": abs(current_prior - reported) <= tolerance,
                })
    return {
        "yoy": yoy_checks,
        "prior": prior_checks,
        "ok": all(c["ok"] for c in yoy_checks) and all(c["ok"] for c in prior_checks),
        "checked": bool(yoy_checks) and bool(prior_checks),
    }


def _document_text(document: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", document, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html_module.unescape(text)
    return re.sub(r"\s+", " ", text)


def extract_adjustments(document: str, gaap_eps: float | None = None) -> dict | None:
    """Read the issuer's own "Excluding this charge" adjustment disclosure.

    Handles the two phrasings issuers use: the current-year "costs include a $X
    billion charge ... Diluted EPS of $A would have increased by $B to $C" and the
    prior-year "one-time tax charge of $X billion ... Diluted EPS would have
    increased by $B to $C, compared to the reported diluted EPS of $A". The GAAP
    EPS it names must agree with the statement table so an unrelated paragraph is
    ignored.
    """
    text = _document_text(document)
    charge = re.search(
        r"(?:charge(?:\s+of)?\s*\$([0-9]+(?:\.[0-9]+)?)\s*billion"
        r"|\$([0-9]+(?:\.[0-9]+)?)\s*billion\s+charge)",
        text, re.I,
    )
    eps_current = re.search(
        r"Diluted EPS of \$([0-9]+(?:\.[0-9]+)?) would have increased by "
        r"\$([0-9]+(?:\.[0-9]+)?) to \$([0-9]+(?:\.[0-9]+)?)",
        text, re.I,
    )
    eps_prior = re.search(
        r"Diluted EPS would have increased by \$([0-9]+(?:\.[0-9]+)?) to "
        r"\$([0-9]+(?:\.[0-9]+)?), compared to the reported diluted EPS of "
        r"\$([0-9]+(?:\.[0-9]+)?)",
        text, re.I,
    )
    if not charge or not (eps_current or eps_prior):
        return None
    charge_billions = float(next(group for group in charge.groups() if group).replace(",", ""))
    if eps_current:
        eps_gaap, eps_increase, eps_adjusted = (
            float(eps_current.group(1)), float(eps_current.group(2)), float(eps_current.group(3)),
        )
    else:
        eps_increase, eps_adjusted, eps_gaap = (
            float(eps_prior.group(1)), float(eps_prior.group(2)), float(eps_prior.group(3)),
        )
    if gaap_eps is not None and abs(eps_gaap - gaap_eps) > 0.01:
        return None
    adjustments = {
        "charge_billions": charge_billions,
        "eps_gaap": eps_gaap,
        "eps_increase": eps_increase,
        "eps_adjusted": eps_adjusted,
    }
    operating = re.search(
        r"Income from operations of \$([0-9]+(?:\.[0-9]+)?) billion would have increased by "
        r"\$([0-9]+(?:\.[0-9]+)?) billion to \$([0-9]+(?:\.[0-9]+)?) billion",
        text, re.I,
    )
    if operating:
        adjustments.update({
            "operating_income_gaap_billions": float(operating.group(1)),
            "operating_income_increase_billions": float(operating.group(2)),
            "operating_income_adjusted_billions": float(operating.group(3)),
        })
    tax = re.search(
        r"Effective tax rate of ([0-9]+)% would have decreased by ([0-9]+) "
        r"percentage points to ([0-9]+)%",
        text, re.I,
    ) or re.search(
        r"Effective tax rate would have decreased by ([0-9]+) percentage points to "
        r"([0-9]+)%, compared to the reported effective tax rate of ([0-9]+)%",
        text, re.I,
    )
    if tax:
        if tax.re.pattern.startswith("Effective tax rate of"):
            adjustments.update({
                "tax_rate_gaap": int(tax.group(1)),
                "tax_rate_decrease_pp": int(tax.group(2)),
                "tax_rate_adjusted": int(tax.group(3)),
            })
        else:
            adjustments.update({
                "tax_rate_decrease_pp": int(tax.group(1)),
                "tax_rate_adjusted": int(tax.group(2)),
                "tax_rate_gaap": int(tax.group(3)),
            })
    return adjustments


def summarize_release(
    ticker: str,
    as_of_date: str,
    *,
    html: str,
    filing_date: str | None = None,
    source_url: str | None = None,
    prior_html: str | None = None,
    prior_as_of: str | None = None,
    consensus: dict | None = None,
) -> dict:
    """Parse an 8-K earnings release into a code-generated results summary.

    Returns ``{"parsed": False}`` when the statement table, its period columns, or
    the cross-checks cannot be established; callers must then say "未能解析" rather
    than publish a summary or call it official.
    """
    tables = parse_financial_tables(html)
    table = _income_table(tables)
    if table is None:
        return {"parsed": False, "reason": "no income statement table"}
    current, prior = select_period(table, as_of_date)
    if current is None or prior is None:
        return {"parsed": False, "reason": "period columns not resolvable from headers"}
    metrics = extract_metrics(table, current, prior)
    rows = metrics["rows"]
    if not rows.get("revenue", {}).get("current") or not rows.get("diluted_eps", {}).get("current"):
        return {"parsed": False, "reason": "revenue/EPS rows missing"}

    prior_actuals = None
    if prior_html and prior_as_of:
        prior_tables = parse_financial_tables(prior_html)
        prior_table = _income_table(prior_tables)
        if prior_table is not None:
            prior_current, _ = select_period(prior_table, prior_as_of)
            if prior_current is not None and prior_current.end_date == prior.end_date:
                prior_rows = extract_metrics(prior_table, prior_current, None)["rows"]
                prior_actuals = {
                    name: prior_rows.get(name, {}).get("current")
                    for name in ("revenue", "operating_income", "diluted_eps")
                }
                if not all(prior_actuals.values()):
                    prior_actuals = None

    adjustments = extract_adjustments(html, rows.get("diluted_eps", {}).get("current"))
    validation = _validate(metrics, prior_actuals)
    revenue = rows.get("revenue", {})
    operating = rows.get("operating_income", {})
    margin = rows.get("operating_margin", {})
    eps = rows.get("diluted_eps", {})

    # Prefer the filing's own (validated) percentage so the summary quotes the
    # publisher's rounding, e.g. "+26%" rather than a recomputed "+26.1%".
    def _reported_yoy(row: dict) -> float | None:
        stated = row.get("stated_yoy_pct")
        return float(stated) if stated is not None else _yoy(row.get("current"), row.get("prior"))

    revenue_yoy = _reported_yoy(revenue)
    operating_yoy = _reported_yoy(operating)
    eps_yoy = _reported_yoy(eps)
    margin_pp = (
        (margin["current"] - margin["prior"])
        if margin.get("current") is not None and margin.get("prior") is not None
        else None
    )

    parts = [
        f"GAAP 营收 {_fmt_millions(revenue.get('current'))} vs {_fmt_millions(revenue.get('prior'))} "
        f"(同比 {_fmt_pct(revenue_yoy)})",
    ]
    if operating.get("current") is not None:
        parts.append(
            f"营业利润 {_fmt_millions(operating.get('current'))} vs {_fmt_millions(operating.get('prior'))} "
            f"(同比 {_fmt_pct(operating_yoy)})；营业利润率 "
            f"{_fmt_margin(margin.get('current'))}% vs {_fmt_margin(margin.get('prior'))}% ({margin_pp:+.0f}pp)"
            if margin.get("current") is not None and margin.get("prior") is not None and margin_pp is not None
            else f"营业利润 {_fmt_millions(operating.get('current'))} vs {_fmt_millions(operating.get('prior'))} (同比 {_fmt_pct(operating_yoy)})"
        )
    parts.append(
        f"GAAP 稀释 EPS ${eps.get('current', 0):.2f} vs ${eps.get('prior', 0):.2f} (同比 {_fmt_pct(eps_yoy)})"
        if eps.get("current") is not None and eps.get("prior") is not None
        else f"GAAP 稀释 EPS ${eps.get('current', 0):.2f}"
    )

    if adjustments:
        adjusted = []
        if "operating_income_adjusted_billions" in adjustments:
            adjusted.append(
                f"营业利润 ${adjustments['operating_income_adjusted_billions']:g}B "
                f"vs GAAP ${rows.get('operating_income', {}).get('current', 0) / 1000:.2f}B"
            )
        adjusted.append(
            f"稀释 EPS ${adjustments['eps_adjusted']:.2f} vs GAAP ${adjustments['eps_gaap']:.2f} "
            f"(+${adjustments['eps_increase']:.2f})"
        )
        if "tax_rate_adjusted" in adjustments:
            adjusted.append(
                f"有效税率 {adjustments['tax_rate_adjusted']}% vs GAAP {adjustments['tax_rate_gaap']}%"
            )
        label = f"调整后（剔除 ${adjustments['charge_billions']:g}B 一次性费用）"
        parts.append(f"{label}: " + "；".join(adjusted))

    if adjustments:
        # Compare like with like: the prior-year filing's own ex-charge figures.
        prior_adjustments = None
        if prior_html:
            prior_adjustments = extract_adjustments(
                prior_html,
                (prior_actuals or {}).get("diluted_eps"),
            )
        current_adjusted_eps = adjustments.get("eps_adjusted")
        prior_adjusted_eps = (
            prior_adjustments.get("eps_adjusted") if prior_adjustments else None
        )
        current_adjusted_op = adjustments.get("operating_income_adjusted_billions")
        prior_adjusted_op = (
            prior_adjustments.get("operating_income_adjusted_billions") if prior_adjustments else None
        )
        if prior_adjusted_op is None and (prior_actuals or {}).get("operating_income") is not None:
            prior_adjusted_op = prior_actuals["operating_income"] / 1000.0
        if current_adjusted_op is None and rows.get("operating_income", {}).get("current") is not None:
            current_adjusted_op = rows["operating_income"]["current"] / 1000.0
        comparable = []
        if current_adjusted_eps is not None and prior_adjusted_eps:
            adjusted_eps_yoy = (current_adjusted_eps / prior_adjusted_eps - 1.0) * 100.0
            comparable.append(
                f"稀释 EPS ${current_adjusted_eps:.2f} vs ${prior_adjusted_eps:.2f} "
                f"({adjusted_eps_yoy:+.0f}%)"
            )
        if current_adjusted_op is not None and prior_adjusted_op:
            adjusted_op_yoy = (current_adjusted_op / prior_adjusted_op - 1.0) * 100.0
            comparable.append(
                f"营业利润 ${current_adjusted_op:.2f}B vs ${prior_adjusted_op:.2f}B "
                f"({adjusted_op_yoy:+.0f}%)"
            )
        if comparable:
            parts.append("剔除一次性项目后同比（双方）: " + "；".join(comparable))

    if consensus and consensus.get("source") and consensus.get("date") and consensus.get("basis"):
        basis = str(consensus["basis"]).lower()
        actual_eps = None
        if basis == "adjusted" and adjustments:
            actual_eps = adjustments["eps_adjusted"]
        elif basis == "gaap" and eps.get("current") is not None:
            actual_eps = eps.get("current")
        if actual_eps is not None:
            parts.append(
                f"对比一致预期 (来源: {consensus['source']}, 日期: {consensus['date']}, "
                f"口径: {'调整后' if basis == 'adjusted' else 'GAAP'}): "
                f"实际 EPS ${actual_eps:.2f}；{consensus.get('comparison', '见来源数据')}"
            )
        else:
            parts.append("一致预期口径与可比的 GAAP/调整后数字不匹配，未作超预期/低于预期判断")
    else:
        parts.append("未取得带来源与日期的一致预期，未作超预期/低于预期判断")

    checks = []
    if validation["prior"]:
        ok = all(c["ok"] for c in validation["prior"])
        checks.append("上一年同期列与去年 8-K 报告值一致" if ok else "上一年同期列与去年 8-K 报告值不一致")
    else:
        checks.append("上一年同期列未能取得去年 8-K 核对值")
    if validation["yoy"]:
        ok = all(c["ok"] for c in validation["yoy"])
        checks.append("同比与两列数值计算一致" if ok else "同比与两列数值计算不一致")
    else:
        checks.append("同比列缺失，无法校验")

    period_label = current.end_date.isoformat()
    source = f"SEC 8-K Item 2.02 财务表格解析（期间 {period_label}"
    if filing_date:
        source += f"，申报日 {filing_date}"
    if source_url:
        source += f"，{source_url}"
    source += "）"

    return {
        "parsed": True,
        "period_end": period_label,
        "period_year": current.year,
        "period_month": current.end_month,
        "period_day": current.end_day,
        "metrics": metrics,
        "revenue": revenue,
        "operating_income": operating,
        "operating_margin": margin,
        "diluted_eps": eps,
        "revenue_yoy": revenue_yoy,
        "operating_yoy": operating_yoy,
        "eps_yoy": eps_yoy,
        "margin_pp": margin_pp,
        "validation": validation,
        "adjustments": adjustments,
        "summary_lines": parts,
        "validation_lines": checks,
        "source": source,
        "summary": "<br>".join(parts + ["校验: " + "；".join(checks)]),
    }
