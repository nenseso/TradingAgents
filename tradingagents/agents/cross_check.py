"""Compare figures between the news and fundamentals reports.

Both sides are analyst-written prose, so a figure is only comparable when it
describes the same metric on the same basis for the same period in the same
currency. Everything else is reported as not comparable; the renderer never
turns "nothing was compared" into "the reports agree".
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from itertools import combinations

from tradingagents.dataflows.money_units import (
    CNY,
    UNKNOWN,
    USD,
    format_money,
    parse_money_mentions,
)

_TITLE_ZH = "新闻 vs 基本面报告（基本面报告基于 SEC 披露）"
_TITLE_EN = "News vs Fundamentals Report (fundamentals report based on SEC disclosure)"

_COMPARABLE_METRICS = frozenset({"revenue", "eps", "gross_margin", "operating_margin"})

_REVENUE_REL_TOLERANCE = 0.01
_EPS_ABS_TOLERANCE = 0.01
_MARGIN_ABS_TOLERANCE = 0.1

_BASIS_LABELS_ZH = {
    "actual": "实际值",
    "guidance": "指引",
    "consensus": "一致预期",
    "per_unit": "每单位收入",
    "market_size": "市场规模或支出",
    "unknown": "口径未知",
}

_BASIS_LABELS_EN = {
    "actual": "actual",
    "guidance": "guidance",
    "consensus": "consensus",
    "per_unit": "per unit",
    "market_size": "market size or spending",
    "unknown": "basis unknown",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=。)\s*|\n+|(?<=\.)\s+")
# A value belongs to the label in its own clause, so a "；" or "|" ends the label's reach.
_CLAUSE_SEP_RE = re.compile(r"[，、；;|：:]")

GAAP = "GAAP"
NON_GAAP = "NON_GAAP"
_NON_GAAP_RE = re.compile(r"非\s*GAAP|non[-\s]?GAAP|adjusted|调整后", re.I)
_GAAP_RE = re.compile(r"(?<![A-Za-z])GAAP(?![A-Za-z])", re.I)

_METRIC_PATTERNS = (
    ("gross_margin", re.compile(r"gross\s+margin|毛利率", re.I)),
    ("operating_margin", re.compile(r"operating\s+margin|营业利润率|经营利润率|营业利益率", re.I)),
    ("eps", re.compile(r"(?<![A-Za-z])EPS(?![A-Za-z])|earnings\s+per\s+share|每股收益|每股盈利", re.I)),
    ("revenue", re.compile(r"\brevenues?\b|\bsales\b|总收入|营收|收入|销售额|营业额", re.I)),
    # Labels of figures we never compare; they stop a nearby "营收" from claiming the number.
    (
        "other",
        re.compile(
            r"营业利润(?!率)|经营利润(?!率)|净利润(?!率)|毛利(?!率)|营业费用|运营费用|"
            r"自由现金流|经营现金流|资本开支|回购|股利|operating\s+income|net\s+income|"
            r"gross\s+profit|operating\s+expenses?|\bopex\b|free\s+cash\s+flow|\bEBITDA\b",
            re.I,
        ),
    ),
)

_PERCENT_RE = re.compile(r"(?<![\d.])([+-]?\d+(?:\.\d+)?)\s*%")

_EPS_VALUE_RE = re.compile(
    r"(?:(?P<symbol>(?:US)?\$)\s*(?P<amount1>[+-]?\d+(?:\.\d+)?)"
    r"|(?<![A-Za-z0-9])(?P<amount2>[+-]?\d+(?:\.\d+)?)\s*"
    r"(?P<currency>美元|人民币|元|(?i:USD|CNY|RMB)))"
)
_EPS_REJECT_TAIL_RE = re.compile(
    r"\s*(?:%|bps?|万亿|亿|万|(?i:thousand|million|billion|trillion)|mn|bn|[KMBT])(?![A-Za-z])"
)

_PER_UNIT_RE = re.compile(
    r"每吉瓦|\bper\s+gigawatt\b|\bper\s+GW\b|/\s*GW\b|\bper\s+share\b|\bper\s+unit\b|每股",
    re.I,
)
_GUIDANCE_RE = re.compile(r"指引|guidance|outlook|预计|\bexpect(?:s|ed)?\b|forecast", re.I)
_CONSENSUS_RE = re.compile(
    r"一致预期|consensus|analyst\s+estimates?|street\s+estimates?|市场预期", re.I
)
_MARKET_SIZE_RE = re.compile(
    r"市场规模|\bTAM\b|支出|spending|资本开支|capex|capital\s+expenditure|opportunity", re.I
)
_HYPOTHETICAL_RE = re.compile(
    r"或将|有望|could\s+reach|may\s+reach|might\s+reach|目标(?:营收|收入|毛利率)|projected|projection",
    re.I,
)
_RESULT_PHRASES_RE = re.compile(
    r"超预期|不及预期|高于预期|低于预期|超出预期|逊于预期|"
    r"超出市场预期|高于市场预期|低于市场预期|不及市场预期|逊于市场预期|"
    r"beat\s+expectations|missed?\s+expectations",
    re.I,
)

_CN_DIGITS = {"一": "1", "二": "2", "三": "3", "四": "4"}


@dataclass(frozen=True)
class MetricClaim:
    """One metric statement extracted from a sentence."""

    metric: str
    basis: str
    period: str | None
    value: float
    unit: str
    snippet: str
    accounting: str = UNKNOWN


@dataclass
class CrossCheckResult:
    consistent: list[tuple[MetricClaim, MetricClaim]] = field(default_factory=list)
    conflicts: list[tuple[MetricClaim, MetricClaim]] = field(default_factory=list)
    not_comparable: list[MetricClaim] = field(default_factory=list)
    # Subset of not_comparable: the fundamentals side gave several different values.
    ambiguous: list[MetricClaim] = field(default_factory=list)
    compared_pairs: int = 0


def _split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT_RE.split(text or "") if part.strip()]


def _span_gap(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    if a_end <= b_start:
        return b_start - a_end
    if b_end <= a_start:
        return a_start - b_end
    return 0


def _metric_spans(sentence: str) -> list[tuple[int, int, str]]:
    spans = []
    for metric, pattern in _METRIC_PATTERNS:
        spans.extend((match.start(), match.end(), metric) for match in pattern.finditer(sentence))
    spans.sort()
    return spans


def _clauses(sentence: str) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    position = 0
    for match in _CLAUSE_SEP_RE.finditer(sentence):
        bounds.append((position, match.start()))
        position = match.end()
    bounds.append((position, len(sentence)))
    return bounds


def _nearest_metric(
    spans: list[tuple[int, int, str]],
    clauses: list[tuple[int, int]],
    start: int,
    end: int,
) -> tuple[int, int, str] | None:
    """The label nearest a value inside its own clause, else in the clause before it."""
    index = next((i for i, (first, last) in enumerate(clauses) if first <= start <= last), 0)

    def labels_in(bounds: tuple[int, int]) -> list[tuple[int, int, str]]:
        return [span for span in spans if bounds[0] <= span[0] and span[1] <= bounds[1]]

    scope = labels_in(clauses[index])
    if not scope and index:
        scope = labels_in(clauses[index - 1])
    if not scope:
        return None
    return min(scope, key=lambda span: (_span_gap(span[0], span[1], start, end), span[0]))


def _fiscal_year(year: str) -> str:
    return f"{int(year) % 100:02d}"


def _cn_digit(value: str) -> str:
    return _CN_DIGITS.get(value, value)


_PERIOD_PATTERNS = (
    (
        re.compile(r"\bQ([1-4])\s*(?:FY|fiscal(?:\s+year)?)\s*'?(\d{2,4})\b", re.I),
        lambda match: f"Q{match.group(1)} FY{_fiscal_year(match.group(2))}",
    ),
    (
        re.compile(r"\b(?:FY|fiscal(?:\s+year)?)\s*'?(\d{2,4})\s*Q([1-4])\b", re.I),
        lambda match: f"Q{match.group(2)} FY{_fiscal_year(match.group(1))}",
    ),
    (
        re.compile(r"(\d{4})\s*财年\s*第?([1-4一二三四])\s*季度"),
        lambda match: f"Q{_cn_digit(match.group(2))} FY{_fiscal_year(match.group(1))}",
    ),
    (
        re.compile(r"第?([1-4一二三四])\s*季度[^。；;\n]{0,12}?(\d{4})\s*财年"),
        lambda match: f"Q{_cn_digit(match.group(1))} FY{_fiscal_year(match.group(2))}",
    ),
    (
        re.compile(
            r"\bTTM\b|trailing\s+twelve\s+months|trailing\s+12\s+months|"
            r"过去十二个月|滚动十二个月|近十二个月",
            re.I,
        ),
        lambda match: "TTM",
    ),
    (
        re.compile(r"\bQ([1-4])\s+(\d{4})\b"),
        lambda match: f"Q{match.group(1)} {match.group(2)}",
    ),
    (re.compile(r"\bFY\s*'?(\d{2,4})\b", re.I), lambda match: f"FY{_fiscal_year(match.group(1))}"),
    (re.compile(r"(\d{4})\s*财年"), lambda match: f"FY{_fiscal_year(match.group(1))}"),
    (
        re.compile(r"\bfiscal(?:\s+year)?\s+(\d{2,4})\b", re.I),
        lambda match: f"FY{_fiscal_year(match.group(1))}",
    ),
)


def _find_periods(sentence: str) -> list[tuple[int, int, str]]:
    found: list[tuple[int, int, str]] = []
    for pattern, normalise in _PERIOD_PATTERNS:
        for match in pattern.finditer(sentence):
            found.append((match.start(), match.end(), normalise(match)))
    found.sort(key=lambda span: (span[0], -(span[1] - span[0])))
    kept: list[tuple[int, int, str]] = []
    for span in found:
        if any(span[0] < other[1] and other[0] < span[1] for other in kept):
            continue
        kept.append(span)
    kept.sort(key=lambda span: span[0])
    return kept


def _nearest_period(
    periods: list[tuple[int, int, str]], start: int, end: int
) -> str | None:
    if not periods:
        return None
    return min(periods, key=lambda span: (_span_gap(span[0], span[1], start, end), span[0]))[2]


def _detect_basis(
    sentence: str, metric: str, value_start: int, value_end: int, metric_start: int
) -> str:
    window_start = max(0, metric_start - 30)
    window_end = min(len(sentence), value_end + 15)
    context = sentence[window_start:window_end]
    value_span = (value_start - window_start, value_end - window_start)

    probes: list[tuple[str, re.Pattern, int]] = []
    if metric != "eps":
        probes.append(("per_unit", _PER_UNIT_RE, 0))
    probes.extend(
        (
            ("consensus", _CONSENSUS_RE, 1),
            ("guidance", _GUIDANCE_RE, 2),
            ("market_size", _MARKET_SIZE_RE, 3),
            ("unknown", _HYPOTHETICAL_RE, 4),
        )
    )

    best: tuple[tuple[int, int], str] | None = None
    for name, pattern, priority in probes:
        haystack = context
        if name == "consensus":
            haystack = _RESULT_PHRASES_RE.sub(lambda match: " " * len(match.group(0)), context)
        for match in pattern.finditer(haystack):
            key = (_span_gap(match.start(), match.end(), *value_span), priority)
            if best is None or key < best[0]:
                best = (key, name)
    return best[1] if best else "actual"


def _nearest_percent(percents: list[re.Match], start: int, end: int) -> re.Match | None:
    best: tuple[tuple[int, int], re.Match] | None = None
    for match in percents:
        gap = _span_gap(match.start(), match.end(), start, end)
        if gap > 40:
            continue
        key = (gap, abs(match.start() - start))
        if best is None or key < best[0]:
            best = (key, match)
    return best[1] if best else None


def _eps_value(sentence: str, keyword_end: int) -> tuple[float, str, int, int] | None:
    window_start = keyword_end
    window = sentence[window_start:window_start + 40]
    match = _EPS_VALUE_RE.search(window)
    if not match:
        return None
    if _EPS_REJECT_TAIL_RE.match(window[match.end():]):
        return None
    if match.group("amount1") is not None:
        amount = float(match.group("amount1"))
        unit = "usd_per_share"
    else:
        amount = float(match.group("amount2"))
        marker = match.group("currency")
        unit = "usd_per_share" if marker == "美元" or marker.upper() == "USD" else CNY
    return amount, unit, window_start + match.start(), window_start + match.end()


def _build_claim(
    metric: str,
    value: float,
    unit: str,
    sentence: str,
    value_start: int,
    value_end: int,
    metric_start: int,
    periods: list[tuple[int, int, str]],
    accounting: str = UNKNOWN,
) -> MetricClaim:
    return MetricClaim(
        metric=metric,
        basis=_detect_basis(sentence, metric, value_start, value_end, metric_start),
        period=_nearest_period(periods, value_start, value_end),
        value=value,
        unit=unit,
        snippet=sentence.strip()[:160],
        accounting=accounting,
    )


def _accounting(text: str) -> str:
    """GAAP, NON_GAAP, or UNKNOWN when neither (or both) is written."""
    non_gaap = bool(_NON_GAAP_RE.search(text))
    gaap = bool(_GAAP_RE.search(_NON_GAAP_RE.sub(" ", text)))
    if non_gaap == gaap:
        return UNKNOWN
    return NON_GAAP if non_gaap else GAAP


def _extract_sentence_claims(sentence: str) -> list[MetricClaim]:
    periods = _find_periods(sentence)
    metrics = _metric_spans(sentence)
    clauses = _clauses(sentence)
    claims: list[MetricClaim] = []

    for mention in parse_money_mentions(sentence):
        label = _nearest_metric(metrics, clauses, mention.start, mention.end)
        metric, metric_start = (label[2], label[0]) if label else ("other", mention.start)
        if metric != "revenue":
            metric = "other"
        claims.append(
            _build_claim(
                metric,
                mention.value,
                mention.currency,
                sentence,
                mention.start,
                mention.end,
                metric_start,
                periods,
            )
        )

    percents = list(_PERCENT_RE.finditer(sentence))
    for start, end, metric in metrics:
        if metric not in {"gross_margin", "operating_margin"}:
            continue
        percent = _nearest_percent(percents, start, end)
        if percent is None or _nearest_metric(
            metrics, clauses, percent.start(), percent.end()
        ) != (start, end, metric):
            continue
        claims.append(
            _build_claim(
                metric,
                float(percent.group(1)),
                "pct",
                sentence,
                percent.start(),
                percent.end(),
                start,
                periods,
            )
        )

    for start, end, metric in metrics:
        if metric != "eps":
            continue
        parsed = _eps_value(sentence, end)
        if parsed is None:
            continue
        value, unit, value_start, value_end = parsed
        if _nearest_metric(metrics, clauses, value_start, value_end) != (start, end, metric):
            continue
        first, last = next(c for c in clauses if c[0] <= start <= c[1])
        accounting = _accounting(sentence[first:last])
        if accounting == UNKNOWN:
            accounting = _accounting(sentence)
        claims.append(
            _build_claim(
                metric, value, unit, sentence, value_start, value_end, start, periods, accounting
            )
        )

    unique: list[MetricClaim] = []
    seen: set[tuple] = set()
    for claim in claims:
        key = (
            claim.metric,
            claim.basis,
            claim.period,
            round(claim.value, 8),
            claim.unit,
            claim.accounting,
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(claim)
    return unique


def extract_metric_claims(text: str) -> list[MetricClaim]:
    """Extract metric statements sentence by sentence."""
    claims: list[MetricClaim] = []
    for sentence in _split_sentences(text):
        claims.extend(_extract_sentence_claims(sentence))
    return claims


def _is_comparable(claim: MetricClaim) -> bool:
    if claim.period is None or claim.basis not in {"actual", "guidance"}:
        return False
    if claim.metric not in _COMPARABLE_METRICS:
        return False
    if claim.metric in {"gross_margin", "operating_margin"}:
        return claim.unit == "pct"
    if claim.metric == "eps":
        return claim.unit in {"usd_per_share", CNY}
    return claim.unit in {USD, CNY}


def _same_key(left: MetricClaim, right: MetricClaim) -> bool:
    return (
        left.metric == right.metric
        and left.basis == right.basis
        and left.period == right.period
        and left.unit == right.unit
        and (left.accounting == right.accounting or UNKNOWN in (left.accounting, right.accounting))
    )


def _within_tolerance(news: MetricClaim, fundamentals: MetricClaim) -> bool:
    if news.metric == "revenue":
        return math.isclose(news.value, fundamentals.value, rel_tol=_REVENUE_REL_TOLERANCE)
    if news.metric == "eps":
        return abs(news.value - fundamentals.value) <= _EPS_ABS_TOLERANCE + 1e-9
    return abs(news.value - fundamentals.value) <= _MARGIN_ABS_TOLERANCE + 1e-9


def _relative_gap(left: MetricClaim, right: MetricClaim) -> float:
    return abs(left.value - right.value) / max(abs(left.value), abs(right.value), 1e-9)


def cross_check_reports(news_report: str, fundamentals_report: str) -> CrossCheckResult:
    """Compare only claims sharing metric, basis, period and currency."""
    news_claims = extract_metric_claims(news_report)
    fundamental_claims = extract_metric_claims(fundamentals_report)
    result = CrossCheckResult()

    for news in news_claims:
        if not _is_comparable(news):
            result.not_comparable.append(news)
            continue
        candidates = [
            candidate
            for candidate in fundamental_claims
            if _is_comparable(candidate) and _same_key(news, candidate)
        ]
        if not candidates:
            result.not_comparable.append(news)
            continue
        # Several different values for one key: picking the nearest would bias towards "consistent".
        if any(not _within_tolerance(a, b) for a, b in combinations(candidates, 2)):
            result.not_comparable.append(news)
            result.ambiguous.append(news)
            continue
        close = [candidate for candidate in candidates if _within_tolerance(news, candidate)]
        if close:
            result.consistent.append((news, min(close, key=lambda item: _relative_gap(news, item))))
        else:
            result.conflicts.append(
                (news, min(candidates, key=lambda item: _relative_gap(news, item)))
            )

    result.compared_pairs = len(result.consistent) + len(result.conflicts)
    return result


def _format_claim_value(claim: MetricClaim) -> str:
    if claim.unit == "pct":
        return f"{claim.value:g}%"
    if claim.unit == "usd_per_share":
        return f"${claim.value:,.2f}"
    if claim.metric == "eps" and claim.unit == CNY:
        return f"CNY {claim.value:,.2f}"
    if claim.unit == UNKNOWN:
        return f"{claim.value:,.0f}"
    return format_money(claim.value, claim.unit)


def _describe_zh(claim: MetricClaim, side: str) -> str:
    suffix = "（币种未知）" if claim.unit == UNKNOWN else ""
    return f"{side}「{claim.snippet}」= {_format_claim_value(claim)}{suffix}"


def _describe_en(claim: MetricClaim, side: str) -> str:
    suffix = " (currency unknown)" if claim.unit == UNKNOWN else ""
    return f'{side} "{claim.snippet}" = {_format_claim_value(claim)}{suffix}'


def _render_chinese(result: CrossCheckResult) -> str:
    if result.compared_pairs == 0:
        summary = "未找到可比数据，本次未做核验。"
    else:
        summary = (
            f"比对 {result.compared_pairs} 组可比数据："
            f"{len(result.consistent)} 组一致，{len(result.conflicts)} 组矛盾；"
            f"{len(result.not_comparable)} 条新闻数字没有可比的基本面数据（未核验）。"
        )
    lines = [f"{_TITLE_ZH}｜{summary}"]
    for news, fundamentals in result.consistent:
        lines.append(
            f"- [与基本面报告一致] {_describe_zh(news, '新闻')}；"
            f"{_describe_zh(fundamentals, '基本面')}"
        )
    for news, fundamentals in result.conflicts:
        lines.append(
            f"- [与基本面报告矛盾] {_describe_zh(news, '新闻')}；"
            f"{_describe_zh(fundamentals, '基本面')}"
        )
    for claim in result.not_comparable:
        period = f"期间 {claim.period}" if claim.period else "期间未知"
        basis = _BASIS_LABELS_ZH.get(claim.basis, claim.basis)
        reason = "；基本面报告中同一口径有多个不同数值" if claim in result.ambiguous else ""
        lines.append(
            f"- [无可比数据] {_describe_zh(claim, '新闻')}（{basis}，{period}{reason}）"
        )
    return "\n".join(lines)


def _render_english(result: CrossCheckResult) -> str:
    if result.compared_pairs == 0:
        summary = "No comparable figures were found, so no cross-check was performed."
    else:
        summary = (
            f"Compared {result.compared_pairs} comparable pairs: "
            f"{len(result.consistent)} consistent, {len(result.conflicts)} conflicting; "
            f"{len(result.not_comparable)} news figures had no comparable fundamental "
            f"figure (not verified)."
        )
    lines = [f"{_TITLE_EN} — {summary}"]
    for news, fundamentals in result.consistent:
        lines.append(
            f"- [consistent with the fundamentals report] {_describe_en(news, 'News')}; "
            f"{_describe_en(fundamentals, 'Fundamentals')}"
        )
    for news, fundamentals in result.conflicts:
        lines.append(
            f"- [conflicts with the fundamentals report] {_describe_en(news, 'News')}; "
            f"{_describe_en(fundamentals, 'Fundamentals')}"
        )
    for claim in result.not_comparable:
        period = f"period {claim.period}" if claim.period else "period unknown"
        basis = _BASIS_LABELS_EN.get(claim.basis, claim.basis)
        reason = (
            "; the fundamentals report has several different values for the same basis"
            if claim in result.ambiguous
            else ""
        )
        lines.append(
            f"- [not comparable] {_describe_en(claim, 'News')} ({basis}, {period}{reason})"
        )
    return "\n".join(lines)


def render_cross_check(result: CrossCheckResult, output_language: str = "zh-CN") -> str:
    """Render the comparison, keeping agreement, conflict and silence distinct."""
    language = (output_language or "").strip().lower()
    if language.startswith("en"):
        return _render_english(result)
    return _render_chinese(result)
