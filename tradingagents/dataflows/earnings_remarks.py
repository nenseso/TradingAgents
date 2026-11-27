"""Discover issuer earnings remarks linked from a filing or issuer IR page."""

from __future__ import annotations

import hashlib
import html
import io
import ipaddress
import json
import re
import socket
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests

from tradingagents.dataflows.config import get_config
from tradingagents.dataflows.files import replace_file

_REMARKS = re.compile(
    r"prepared.{0,15}remarks|earnings.{0,20}(transcript|call|release)|earnings-call|management.{0,10}commentary|financial-results|quarterly-results|ex-99\.2|exhibit\s*99\.2", re.I
)
_FOCUS = re.compile(
    r"\bmargin|capital expend|capex|return of capital|capital return|buyback|repurchase|dividend|outlook|guidance|fy27|fiscal 2027|long-term",
    re.I,
)


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.href = None
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.href = dict(attrs).get("href")
            self.text = []

    def handle_data(self, data):
        if self.href:
            self.text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.href:
            self.links.append((self.href, " ".join(self.text)))
            self.href = None


def remark_links(document: str, base: str) -> list[str]:
    parser = _Links()
    parser.feed(document)
    return list(
        dict.fromkeys(
            urljoin(base, href) for href, text in parser.links if _REMARKS.search(text + " " + href)
        )
    )


def _published(document: str) -> str | None:
    patterns = [
        r'"datePublished"\s*:\s*"(\d{4}-\d{2}-\d{2})',
        r'(?:property|name)=["\'](?:article:published_time|datePublished)["\'][^>]*content=["\'](\d{4}-\d{2}-\d{2})',
        r'<time[^>]+datetime=["\'](\d{4}-\d{2}-\d{2})',
    ]
    for pattern in patterns:
        match = re.search(pattern, document, re.I)
        if match:
            return date.fromisoformat(match[1]).isoformat()
    # Printed publication dates are common in issuer PDFs, unlike PDF creation dates.
    text = re.sub(r"<[^>]*>", " ", document)
    match = re.search(
        r"(?:Released?|Published|FOR IMMEDIATE RELEASE)\s*[:—-]?\s*([A-Z][a-z]+ \d{1,2}, \d{4})",
        text,
        re.I,
    )
    if match:
        try:
            return datetime.strptime(match[1], "%B %d, %Y").date().isoformat()
        except ValueError:
            pass
    # The issuer's event page puts the call date beside the transcript.
    event = re.search(r'class=["\'][^"\']*\bevergreen-event-date-time-text\b[^"\']*["\'][^>]*>\s*([A-Z][a-z]+ \d{1,2}, \d{4})', document)
    if event and _REMARKS.search(document) and re.search(r"\bOperator\s*:|this transcript is provided", document, re.I):
        return datetime.strptime(event[1], "%B %d, %Y").date().isoformat()
    header = text[:2000]
    if _REMARKS.search(header):
        match = re.search(r"([A-Z][a-z]+ \d{1,2}, \d{4})", header)
        if match:
            try:
                return datetime.strptime(match[1], "%B %d, %Y").date().isoformat()
            except ValueError:
                pass
    return None


def _fetch_document(url: str, as_of_date: str) -> tuple[str, str | None]:
    from tradingagents.dataflows.vendors.sec_edgar import _pace_request, _user_agent

    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("only public HTTPS issuer documents are supported")
    addresses = socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM)
    if not addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in addresses):
        raise ValueError("nonpublic document host")
    cfg = get_config()
    folder = Path(cfg["data_cache_dir"]) / "earnings_remarks"
    key = hashlib.sha256(url.encode()).hexdigest()
    cache = folder / f"{key}.json"
    if cache.exists():
        stored = json.loads(cache.read_text(encoding="utf-8"))
        if stored.get("published_at") and stored["published_at"] <= as_of_date:
            return stored["text"], stored["published_at"]
    if parsed.hostname in {"sec.gov", "www.sec.gov"}:
        _pace_request()
    with requests.get(
        url, headers={"User-Agent": _user_agent()}, timeout=20, stream=True, allow_redirects=True
    ) as response:
        response.raise_for_status()
        final_host = urlsplit(response.url).hostname
        if final_host:
            final_addresses = socket.getaddrinfo(final_host, 443, type=socket.SOCK_STREAM)
            if not final_addresses or any(not ipaddress.ip_address(item[4][0]).is_global for item in final_addresses):
                raise ValueError("nonpublic redirected document host")
        content = bytearray()
        for chunk in response.iter_content(32768):
            content.extend(chunk)
            if len(content) > 5_000_000:
                raise ValueError("remarks document exceeds 5MB budget")
    published = None
    if bytes(content[:4]) == b"%PDF":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages[:50])
        published = _published(text)
        # A creation timestamp is not a publication date. Without a dated filing
        # link this document cannot be asserted available to a historical run.
    else:
        text = content.decode("utf-8", errors="replace")
        published = _published(text)
    folder.mkdir(parents=True, exist_ok=True)
    replace_file(
        cache,
        lambda temp: Path(temp).write_text(
            json.dumps({"text": text, "published_at": published}), encoding="utf-8"
        ),
    )
    return text, published


def get_earnings_remarks(
    ticker: str, as_of_date: str, filing_html: str, filing_url: str, filing_date: str
) -> str:
    from tradingagents.dataflows.vendors.sec_filings import _bounded_text, _to_blocks

    cfg = get_config()
    if not cfg.get("earnings_remarks_enabled", True):
        return ""
    links = []
    notes = []
    filing_base = filing_url.rsplit("/", 1)[0] + "/"
    direct_url = (cfg.get("issuer_remarks_urls") or {}).get(ticker.upper())
    direct_document = None
    if direct_url:
        try:
            document, published = _fetch_document(direct_url, as_of_date)
            if direct_url.startswith(filing_base):
                published = filing_date
            if published and filing_date <= published <= as_of_date:
                direct_document = (document, published)
                links.append(direct_url)
            else:
                notes.append(f"Configured remarks do not match the {filing_date} release; source {direct_url}")
        except Exception as exc:
            notes.append(f"Configured remarks unavailable ({type(exc).__name__}); source {direct_url}")
    links.extend(remark_links(filing_html, filing_url))
    if not links:
        try:
            from tradingagents.dataflows.vendors.sec_filings import _ExhibitIndex, _fetch_text

            accession = filing_base.rstrip("/").rsplit("/", 1)[-1]
            if not re.fullmatch(r"\d{18}", accession):
                raise ValueError("not an SEC accession directory")
            dashed = f"{accession[:10]}-{accession[10:12]}-{accession[12:]}"
            index = _fetch_text(
                filing_base + dashed + "-index.html", f"filing_index_{accession}.html"
            )
            parser = _ExhibitIndex()
            parser.feed(index)
            primary = None
            for text, hrefs in parser.rows:
                for href in hrefs:
                    href = href.removeprefix("/ix?doc=")
                    candidate = urljoin(filing_base, href)
                    if not candidate.startswith(filing_base):
                        continue
                    if _REMARKS.search(text):
                        links.append(candidate)
                    elif primary is None and re.search(r"\b8-K\b", text):
                        primary = candidate
            if not links and primary:
                primary_html = _fetch_text(primary, f"filing_primary_{accession}.html")
                links.extend(remark_links(primary_html, primary))
        except Exception as exc:
            notes.append(f"Additional 8-K remarks links unavailable ({type(exc).__name__}).")
    ir_page = (cfg.get("issuer_ir_pages") or {}).get(ticker.upper())
    if not ir_page:
        parser = _Links()
        parser.feed(filing_html)
        ir_page = next(
            (
                urljoin(filing_url, href)
                for href, _ in parser.links
                if urlsplit(urljoin(filing_url, href)).hostname
                and re.search(
                    r"(?:^|\.)(?:investors?|ir)\.",
                    urlsplit(urljoin(filing_url, href)).hostname,
                    re.I,
                )
            ),
            None,
        )
    if not ir_page:
        host = re.search(
            r"\b((?:investors?|ir)\.[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b", filing_html, re.I
        )
        if host:
            ir_page = "https://" + host[1]
    if not ir_page:
        match = re.search(r'https?://([\w.-]+/investors?)(?=[/\s.<"\'])', html.unescape(filing_html), re.I)
        if match:
            ir_page = "https://" + match[1] + "/"
    if not links and ir_page:
        try:
            document, _ = _fetch_document(ir_page, as_of_date)
            # The IR page is used only to discover links, never as historical evidence.
            discovered = remark_links(document, ir_page)
            if not discovered:
                parser = _Links()
                parser.feed(document)
                subpages = [
                    urljoin(ir_page, href) for href, text in parser.links
                    if re.search(r"events|presentations|financial-results|quarterly-results|news-releases", href + " " + text, re.I)
                ]
                for subpage in subpages[:3]:
                    try:
                        subdoc, _ = _fetch_document(subpage, as_of_date)
                        discovered.extend(remark_links(subdoc, subpage))
                        if discovered:
                            break
                    except Exception:
                        pass
            links.extend(discovered)
        except Exception as exc:
            notes.append(f"IR links unavailable ({type(exc).__name__}).")
    lines = ["\n## Management prepared remarks / earnings-call transcript"]
    used_chars = 0
    for link in links[:3]:
        try:
            document, published = direct_document if link == direct_url and direct_document else _fetch_document(link, as_of_date)
            if link.startswith(filing_base):
                published = filing_date
            if not published or not filing_date <= published <= as_of_date:
                notes.append(
                    f"Remarks withheld: no publication date on/before {as_of_date} matching the {filing_date} release; source {link}"
                )
                continue
            blocks = (
                _to_blocks(document)
                if re.search(r"<html|<div|<p[ >]", document, re.I)
                else document.split("\n\n")
            )
            selected = set()
            for index, block in enumerate(blocks):
                if _FOCUS.search(block):
                    selected.update(range(max(0, index - 1), min(index + 3, len(blocks))))
            limit = int(cfg.get("earnings_remarks_max_chars", 25000)) - used_chars
            if limit <= 0:
                break
            candidate_indices = sorted(selected) if selected else list(range(len(blocks)))
            candidate_text_len = sum(len(blocks[i]) for i in candidate_indices)
            if candidate_text_len > limit:
                _CRIT = re.compile(r"floor|guidance|outlook|capex|capital expend|fiscal 2027|fy27|pacing", re.I)
                ranked = sorted(
                    candidate_indices,
                    key=lambda idx: len(_CRIT.findall(blocks[idx])) * 5 + len(_FOCUS.findall(blocks[idx])),
                    reverse=True,
                )
                chosen = []
                cur_len = 0
                for idx in ranked:
                    b_len = len(blocks[idx])
                    if cur_len + b_len <= limit:
                        chosen.append(idx)
                        cur_len += b_len
                chosen.sort()
                ordered_blocks = [blocks[i] for i in chosen]
            else:
                ordered_blocks = [blocks[i] for i in candidate_indices]
            text = _bounded_text(ordered_blocks or blocks, limit)
            used_chars += len(text)
            lines.append(f"Published: {published}; Source: {link}\n{text}")
        except Exception as exc:
            notes.append(f"Remarks unavailable ({type(exc).__name__}); source {link}")
    if len(lines) == 1:
        lines.append(
            "No readable, date-verifiable prepared remarks found; do not infer management guidance."
        )
    return "\n".join([*lines, *notes])
