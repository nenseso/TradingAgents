#!/usr/bin/env python3
"""Diagnostic script to test HTTP request header presets against your configured HTTPS endpoint."""

from __future__ import annotations

import ipaddress
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

from dotenv import load_dotenv

_DNS_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all HTTP redirects so Authorization headers can never be forwarded elsewhere."""

    def _refuse(self, req, fp, code, msg, headers):
        raise urllib.error.HTTPError(
            req.full_url, code, f"Redirect refused (HTTP {code})", headers, fp
        )

    http_error_301 = http_error_302 = http_error_303 = http_error_307 = http_error_308 = _refuse

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return self._refuse(req, fp, code, msg, headers)


def _build_opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(_NoRedirectHandler())


def _is_valid_hostname(host: str) -> bool:
    if not host or len(host) > 253:
        return False
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    if host.startswith(".") or host.endswith(".") or ".." in host:
        return False
    return all(bool(_DNS_LABEL_RE.match(label)) for label in host.split("."))


def _validate_https_url(raw_url: str) -> tuple[str, str] | None:
    if not raw_url or not raw_url.isascii():
        return None
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 0x7F or ch == "\\" for ch in raw_url):
        return None
    try:
        parsed = urllib.parse.urlparse(raw_url)
        port = parsed.port
    except ValueError:
        return None
    if parsed.scheme != "https" or not parsed.netloc or not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if "@" in parsed.netloc or "%" in parsed.netloc:
        return None
    if parsed.params or parsed.query or parsed.fragment:
        return None
    if port is not None and port <= 0:
        return None
    host = parsed.hostname
    if not _is_valid_hostname(host):
        return None
    canonical_host = f"[{host}]" if ":" in host else host
    canonical_netloc = f"{canonical_host}:{port}" if port is not None else canonical_host
    if parsed.netloc.lower() != canonical_netloc:
        return None
    path = parsed.path
    if path.endswith("/chat/completions"):
        chat_url = f"https://{canonical_netloc}{path}"
    else:
        chat_url = f"https://{canonical_netloc}{path.rstrip('/')}/chat/completions"
    return chat_url, canonical_netloc


def _status_hint(code: int) -> str:
    if 300 <= code < 400:
        return "redirect refused"
    hints = {
        401: "unauthorized",
        403: "forbidden",
        404: "not found",
        429: "rate limited",
        503: "service unavailable",
        524: "upstream timeout",
    }
    return hints.get(code, "error")


def main() -> int:
    load_dotenv()

    key = (os.getenv("OPENAI_API_KEY") or os.getenv("OPENAI_COMPATIBLE_API_KEY") or "").strip()
    url = (os.getenv("TRADINGAGENTS_LLM_BACKEND_URL") or "").strip()
    model = (os.getenv("TRADINGAGENTS_DEEP_THINK_LLM") or "gpt-4o-mini").strip()

    if not url:
        print(
            "Error: TRADINGAGENTS_LLM_BACKEND_URL is not set. "
            "Set an explicit HTTPS endpoint (for example, https://api.openai.com/v1).",
            file=sys.stderr,
        )
        return 2
    validated = _validate_https_url(url)
    if not validated:
        print(
            "Error: TRADINGAGENTS_LLM_BACKEND_URL must be an https:// URL without embedded credentials.",
            file=sys.stderr,
        )
        return 2
    chat_url, parsed_host = validated
    if not key:
        print(
            "Error: OPENAI_API_KEY (or OPENAI_COMPATIBLE_API_KEY) is not set.",
            file=sys.stderr,
        )
        return 2

    print("=" * 70)
    print(f"Target host:  {parsed_host}")
    print(f"Target model: {model}")
    print("Auth token:   configured (HTTPS only, redirects disabled)")
    print("=" * 70)

    header_presets = [
        (
            "Preset 1: Python OpenAI SDK / LangChain default headers",
            {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": "OpenAI/Python 1.60.0",
                "X-Stainless-Lang": "python",
                "X-Stainless-OS": "MacOS",
                "X-Stainless-Arch": "arm64",
                "X-Stainless-Runtime": "CPython",
            },
        ),
        (
            "Preset 2: Minimal curl headers",
            {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": "curl/7.88.1",
            },
        ),
        (
            "Preset 3: CLI/IDE agent headers",
            {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": "codex/1.0.0",
            },
        ),
        (
            "Preset 4: Browser-like headers",
            {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
                ),
            },
        ),
    ]

    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 5,
    }).encode("utf-8")

    opener = _build_opener()
    for name, headers in header_presets:
        print(f"\nTesting [{name}]...")
        req = urllib.request.Request(chat_url, data=payload, headers=headers)
        try:
            with opener.open(req, timeout=15) as resp:
                resp.read()
                print(f"   HTTP {resp.status} (OK)")
        except urllib.error.HTTPError as e:
            print(f"   HTTP {e.code} ({_status_hint(e.code)})")
        except TimeoutError:
            print("   Connection error (TimeoutError)")
        except Exception as e:
            print(f"   Connection error ({type(e).__name__})")

    print("\n" + "=" * 70)
    print("Diagnostic guide:")
    print("1. All 503: headers passed auth; upstream capacity/routing is unavailable.")
    print("2. One preset 200 and others 403: endpoint filters specific User-Agent headers.")
    print("3. 401: invalid, expired, or exhausted API key.")
    print("4. 3xx: redirect refused to protect the Authorization header.")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
