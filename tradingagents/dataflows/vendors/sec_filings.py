"""Point-in-time SEC earnings-release exhibits from Form 8-K filings."""

from __future__ import annotations

import html
import re
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.errors import NoMarketDataError
from tradingagents.dataflows.files import replace_file
from tradingagents.dataflows.vendors import sec_edgar

_ARCHIVES = "https://www.sec.gov/Archives/edgar/data"
_ITEM_202 = re.compile(r"(?:^|[,;\s])2\.02(?:$|[,;\s])")
_PRIORITY = re.compile(
    r"highlights?|outlook|guidance|cash flow|balance sheet|reconciliation|"
    r"non[- ]gaap|gaap|liquidity|capital expenditure",
    re.IGNORECASE,
)


def _filing_rows(data: dict) -> list[dict]:
    """Flatten the SEC submissions recent arrays into filing records."""
    recent = data.get("filings", {}).get("recent", data)
    keys = ("accessionNumber", "filingDate", "form", "items", "primaryDocument")
    count = len(recent.get("accessionNumber", []))
    rows = [{key: recent.get(key, [""] * count)[i] for key in keys} for i in range(count)]
    return rows


class _FilingHTML(HTMLParser):
    """Convert filing HTML into paragraph blocks and Markdown tables."""

    _block_tags = {"p", "div", "h1", "h2", "h3", "h4", "li", "br"}
    _skip_tags = {"script", "style", "ix:header"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.blocks: list[str] = []
        self.text: list[str] = []
        self.table_rows: list[list[str]] = []
        self.row: list[str] | None = None
        self.cell: list[str] | None = None
        self.table_depth = 0
        self.skip_depth = 0

    @staticmethod
    def _clean(value: str) -> str:
        return re.sub(r"\s+", " ", html.unescape(value)).strip()

    def _flush_text(self) -> None:
        value = self._clean("".join(self.text))
        self.text.clear()
        if value:
            self.blocks.append(value)

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag in self._skip_tags:
            self.skip_depth += 1
        if self.skip_depth:
            return
        if tag == "table":
            self._flush_text()
            self.table_depth += 1
        elif self.table_depth and tag == "tr":
            self.row = []
        elif self.table_depth and tag in {"td", "th"}:
            self.cell = []
        elif tag in self._block_tags:
            self._flush_text()

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._skip_tags and self.skip_depth:
            self.skip_depth -= 1
            return
        if self.skip_depth:
            return
        if self.table_depth and tag in {"td", "th"} and self.cell is not None:
            self.row.append(self._clean("".join(self.cell)))
            self.cell = None
        elif self.table_depth and tag == "tr" and self.row is not None:
            if any(self.row):
                self.table_rows.append(self.row)
            self.row = None
        elif tag == "table" and self.table_depth:
            self.table_depth -= 1
            if self.table_depth == 0:
                self._flush_text()
                self._flush_table()
        elif tag in self._block_tags:
            self._flush_text()

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        if self.table_depth:
            if self.cell is not None:
                self.cell.append(data)
        else:
            self.text.append(data)

    def close(self) -> None:
        super().close()
        self._flush_text()
        self._flush_table()

    def _flush_table(self) -> None:
        if not self.table_rows:
            return
        rows = [[cell.replace("|", "\\|") for cell in row] for row in self.table_rows]
        width = max(map(len, rows))
        rows = [row + [""] * (width - len(row)) for row in rows]
        markdown = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
        markdown.extend("| " + " | ".join(row) + " |" for row in rows[1:])
        self.blocks.append("\n".join(markdown))
        self.table_rows.clear()


def _to_blocks(document: str) -> list[str]:
    parser = _FilingHTML()
    parser.feed(document)
    parser.close()
    return parser.blocks


def _bounded_text(blocks: list[str], max_chars: int) -> str:
    """Select whole priority paragraphs/tables and restore their original order."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    priority = set()
    for i, block in enumerate(blocks):
        if _PRIORITY.search(block):
            priority.update(range(i, min(i + 4, len(blocks))))
    order = sorted(priority) + [i for i in range(len(blocks)) if i not in priority]
    kept = {}
    remaining = max_chars
    for i in order:
        separator = 2 if kept else 0
        if len(blocks[i]) + separator <= remaining:
            kept[i] = blocks[i]
            remaining -= len(blocks[i]) + separator
    if not kept and blocks:
        kept[order[0]] = blocks[order[0]][:max_chars]
    return "\n\n".join(kept[i] for i in sorted(kept))


def _cached_json(url: str, name: str, max_age_seconds: float | None = None) -> dict:
    return sec_edgar._cached_json(url, name, max_age_seconds=max_age_seconds)


def _fetch_text(url: str, name: str) -> str:
    cache = Path(get_config()["data_cache_dir"]) / "sec_edgar" / name
    if cache.exists() and sec_edgar.time.time() - cache.stat().st_mtime < sec_edgar._CACHE_TTL_SECONDS:
        return cache.read_text(encoding="utf-8")
    try:
        sec_edgar._pace_request()
        response = sec_edgar.requests.get(
            url, headers={"User-Agent": sec_edgar._user_agent()}, timeout=30
        )
        response.raise_for_status()
    except sec_edgar.requests.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        raise sec_edgar.VendorUnavailableError(
            f"SEC filing request failed ({status or type(exc).__name__})"
        ) from exc
    text = response.text
    cache.parent.mkdir(parents=True, exist_ok=True)
    replace_file(cache, lambda temp: Path(temp).write_text(text, encoding="utf-8"))
    return text


def _find_latest_release(ticker: str, as_of_date: str) -> tuple[str, str, str]:
    cik = sec_edgar.cik_for(ticker)
    if cik is None:
        raise NoMarketDataError(ticker, ticker, "not a US SEC filer")

    live = as_of_date >= date.today().isoformat()
    submissions = _cached_json(
        f"https://data.sec.gov/submissions/CIK{cik}.json",
        f"submissions_{cik}.json",
        max_age_seconds=3600 if live else None,
    )
    rows = _filing_rows(submissions)
    # Older analyses may predate the recent submissions window.
    if not any(row["filingDate"] <= as_of_date and row["form"] == "8-K"
               and _ITEM_202.search(row["items"] or "") for row in rows):
        for shard in submissions.get("filings", {}).get("files", []):
            if shard.get("filingFrom", "9999") > as_of_date:
                continue
            name = shard.get("name", "")
            if not re.fullmatch(r"CIK[0-9-]+submissions-[0-9]+\.json", name):
                continue
            rows.extend(_filing_rows(_cached_json(
                f"https://data.sec.gov/submissions/{name}", name)))
    rows = [row for row in rows if row["filingDate"] <= as_of_date]
    rows = [row for row in rows if row["form"] == "8-K" and _ITEM_202.search(row["items"] or "")]
    rows.sort(key=lambda row: (row["filingDate"], row["accessionNumber"]), reverse=True)
    for row in rows:
        accession = row["accessionNumber"].replace("-", "")
        base = f"{_ARCHIVES}/{int(cik)}/{accession}"
        index = _cached_json(f"{base}/index.json", f"index_{accession}.json")
        items = index.get("directory", {}).get("item", [])
        exhibit = next((item["name"] for item in items if _is_exhibit_991(item)), None)
        if not exhibit:
            # The directory JSON often carries no exhibit types. The filing
            # index HTML does, even when an exhibit has an arbitrary filename.
            index_html = _fetch_text(f"{base}/{row['accessionNumber']}-index.html",
                                     f"filing_index_{accession}.html")
            exhibit = _exhibit_link(index_html, base + "/")
        if not exhibit:
            continue
        return urljoin(base + "/", exhibit), row["filingDate"], row["accessionNumber"]
    raise NoMarketDataError(ticker, ticker, f"no Item 2.02 8-K with Exhibit 99.1 filed by {as_of_date}")


def _is_exhibit_991(item: dict) -> bool:
    """SEC directory indexes identify exhibits by type/description, not filename."""
    name = item.get("name", "")
    if not name.lower().endswith((".htm", ".html", ".txt")):
        return False
    filing_type = item.get("type", "").upper().replace(" ", "")
    description = item.get("description", "")
    return (
        filing_type in {"EX-99.1", "EX99.1"}
        or bool(re.search(r"\b(?:exhibit\s*)?99[._ -]0?1\b", description, re.I))
        or bool(re.match(r"(?:ex)?99(?:[._-]?0?1)\.(?:htm|html|txt)$", name, re.I))
    )



class _ExhibitIndex(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.text = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.text, self.links = [], []
        elif tag == "a":
            self.links.append(dict(attrs).get("href", ""))

    def handle_data(self, data):
        self.text.append(data)

    def handle_endtag(self, tag):
        if tag == "tr":
            self.rows.append((" ".join(self.text), self.links))


def _exhibit_link(document: str, base: str) -> str | None:
    parser = _ExhibitIndex()
    parser.feed(document)
    for text, links in parser.rows:
        if re.search(r"\bEX-99\.1\b", text, re.I):
            for href in links:
                url = urljoin(base, href)
                parsed = urlsplit(url)
                if parsed.hostname == "www.sec.gov" and parsed.path.startswith(urlsplit(base).path):
                    return url
    return None

def get_earnings_release_document(ticker: str, as_of_date: str) -> dict:
    """The latest Item 2.02 release document as filed: raw HTML plus provenance.

    Kept separate from the rendered text so table structure (and therefore the
    period columns) survives for the financial-table parser.
    """
    filing_url, filing_date, accession = _find_latest_release(ticker, as_of_date)
    cache_accession = filing_url.split("/")[-2]
    name = f"exhibit_{cache_accession}_" + re.sub(
        r"[^A-Za-z0-9_.-]", "_", filing_url.rsplit("/", 1)[-1]
    )
    source = _fetch_text(filing_url, name)
    return {
        "html": source,
        "filing_date": filing_date,
        "url": filing_url,
        "accession": accession,
    }


def get_latest_earnings_release(
    ticker: str, as_of_date: str, max_chars: int | None = None
) -> str:
    """Return the latest earnings-release Exhibit 99.1 filed by ``as_of_date``."""
    date.fromisoformat(as_of_date)
    if not get_config().get("sec_earnings_release_enabled", True):
        return "SEC earnings release disabled by configuration."
    filing_url, filing_date, accession = _find_latest_release(ticker, as_of_date)
    if max_chars is None:
        max_chars = int(get_config().get("sec_earnings_release_max_chars", 30_000))
    cache_accession = filing_url.split("/")[-2]
    name = f"exhibit_{cache_accession}_" + re.sub(
        r"[^A-Za-z0-9_.-]", "_", filing_url.rsplit("/", 1)[-1]
    )
    source = _fetch_text(filing_url, name)
    text = _bounded_text(_to_blocks(source), max_chars)
    if not text:
        raise NoMarketDataError(ticker, ticker, "the earnings-release exhibit contained no readable text")
    from tradingagents.dataflows.earnings_remarks import get_earnings_remarks
    from tradingagents.dataflows.vendors.yahoo.fundamentals import get_segment_actual_vs_consensus
    supplement = get_earnings_remarks(ticker, as_of_date, source, filing_url, filing_date)
    segment_comp = get_segment_actual_vs_consensus(ticker, as_of_date)
    if segment_comp:
        supplement += f"\n\n{segment_comp}"
    return (
        f"# SEC earnings release for {ticker.upper()}\n"
        f"- Filed: {filing_date}\n- Accession: {accession}\n- Source: {filing_url}\n"
        f"- Point-in-time rule: filing date is on or before {as_of_date}\n\n{text}{supplement}"
    )


def get_recent_current_reports(ticker: str, as_of_date: str, days: int) -> str:
    """Read material current reports behind the calendar's SEC filing metadata."""
    from tradingagents.dataflows.event_calendar import _recent_8k_items

    candidates = [
        row for row in _recent_8k_items(ticker, as_of_date, days)
        if "8.01" in re.split(r"[,;\s]+", row.get("items") or "")
    ]
    cik = sec_edgar.cik_for(ticker) if candidates else None
    if not cik:
        return ""
    sections = []
    for row in sorted(candidates, key=lambda item: item["filingDate"], reverse=True)[:3]:
        accession = (row.get("accessionNumber") or "").replace("-", "")
        name = row.get("primaryDocument") or ""
        if not re.fullmatch(r"\d{18}", accession) or not re.fullmatch(r"[\w.-]+\.html?", name):
            continue
        url = f"{_ARCHIVES}/{int(cik)}/{accession}/{name}"
        try:
            blocks = _to_blocks(_fetch_text(url, f"filing_primary_{accession}.html"))
        except (OSError, sec_edgar.VendorUnavailableError):
            continue
        item_start = next((i for i, block in enumerate(blocks) if re.search(r"\bItem\s*8\.01\b", block)), None)
        if item_start is not None:
            paragraphs = []
            for block in blocks[item_start:item_start + 16]:
                if re.search(r"\bItem\s*9\.01\b", block):
                    break
                paragraphs.append(block)
            sections.append(f"Filed {row['filingDate']}; Source: {url}\n" + "\n".join(paragraphs)[:2800])
    return "\n\n".join(sections)
