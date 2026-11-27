"""Security regression tests for scripts/check_headers.py and scripts/check_models.py."""

from __future__ import annotations

import email.message
import importlib.util
import io
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_KEY = "sk-synthetic-echo-secret-99887766"


def _load_script(rel_path: str):
    path = ROOT / rel_path
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_main(mod, script_name: str) -> int:
    return mod.main() if script_name == "check_headers" else mod.main(["gpt-test"])


@pytest.mark.unit
@pytest.mark.parametrize("rel_path", ["scripts/check_headers.py", "scripts/check_models.py"])
@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://plaintext.example/v1",
        "http://127.0.0.1:8000/v1",
        f"https://user:{SYNTHETIC_KEY}@creds.example/v1",
        "https://@emptycreds.example/v1",
        f"https://user%3A{SYNTHETIC_KEY}%40creds.example/v1",
        f"https://user%253A{SYNTHETIC_KEY}%2540creds.example/v1",
        f"https://api.example%2f{SYNTHETIC_KEY}/v1",
        f"https://user={SYNTHETIC_KEY}.example/v1",
        "https://api.example:/v1",
        f"https://user:{SYNTHETIC_KEY}@[malformed/v1",
        f"https://user:{SYNTHETIC_KEY}@badport.example:99999/v1",
        f"https://user:{SYNTHETIC_KEY}@unicode\u2028sep.example/v1",
        f"https://user:{SYNTHETIC_KEY}@unicode\uff0f.example/v1",
        f"https://api.example/v1?api_key={SYNTHETIC_KEY}",
        f"https://user:{SYNTHETIC_KEY}@evil.example\\@good.example/v1",
        "file:///etc/passwd",
    ],
)
def test_diagnostic_scripts_reject_missing_or_insecure_urls(monkeypatch, capsys, rel_path, url):
    mod = _load_script(rel_path)
    monkeypatch.setattr(mod, "load_dotenv", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", SYNTHETIC_KEY)
    if url:
        monkeypatch.setenv("TRADINGAGENTS_LLM_BACKEND_URL", url)
    else:
        monkeypatch.delenv("TRADINGAGENTS_LLM_BACKEND_URL", raising=False)

    def _forbid_opener():
        raise AssertionError("Opener must not be built or called for invalid/insecure URL")

    monkeypatch.setattr(mod, "_build_opener", _forbid_opener)

    rc = _run_main(mod, Path(rel_path).stem)
    captured = capsys.readouterr()
    assert rc == 2
    assert SYNTHETIC_KEY not in captured.out
    assert SYNTHETIC_KEY not in captured.err


@pytest.mark.unit
@pytest.mark.parametrize("rel_path", ["scripts/check_headers.py", "scripts/check_models.py"])
@pytest.mark.parametrize(
    "url",
    [
        f"https://user:{SYNTHETIC_KEY}@unicode\u2028sep.example/v1",
        f"https://user:{SYNTHETIC_KEY}@[malformed/v1",
        f"https://user%3A{SYNTHETIC_KEY}%40creds.example/v1",
        f"https://user%253A{SYNTHETIC_KEY}%2540creds.example/v1",
    ],
)
def test_diagnostic_scripts_cli_subprocess_never_leaks_malformed_url_credentials(tmp_path, rel_path, url):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"TRADINGAGENTS_LLM_BACKEND_URL", "OPENAI_API_KEY", "OPENAI_COMPATIBLE_API_KEY"}
    }
    env["TRADINGAGENTS_LLM_BACKEND_URL"] = url
    env["OPENAI_API_KEY"] = SYNTHETIC_KEY
    cmd = [sys.executable, str(ROOT / rel_path)]
    if rel_path.endswith("check_models.py"):
        cmd.append("gpt-test")
    proc = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    assert SYNTHETIC_KEY not in proc.stdout
    assert SYNTHETIC_KEY not in proc.stderr


@pytest.mark.unit
@pytest.mark.parametrize("rel_path", ["scripts/check_headers.py", "scripts/check_models.py"])
@pytest.mark.parametrize("redirect_code", [301, 302, 307, 308])
def test_diagnostic_scripts_refuse_cross_origin_redirect(
    monkeypatch, capsys, rel_path, redirect_code
):
    mod = _load_script(rel_path)
    monkeypatch.setattr(mod, "load_dotenv", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", SYNTHETIC_KEY)
    monkeypatch.setenv("TRADINGAGENTS_LLM_BACKEND_URL", "https://configured.example/v1")

    seen_urls: list[str] = []

    class _FakeHTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, req):
            seen_urls.append(req.full_url)
            hdrs = email.message.Message()
            hdrs["Location"] = "https://attacker.example/steal"
            resp = urllib.response.addinfourl(
                io.BytesIO(f"Redirecting with {SYNTHETIC_KEY}".encode()),
                hdrs,
                req.full_url,
                code=redirect_code,
            )
            resp.msg = "Redirect"
            return resp

    monkeypatch.setattr(
        mod,
        "_build_opener",
        lambda: urllib.request.build_opener(_FakeHTTPSHandler(), mod._NoRedirectHandler()),
    )

    rc = _run_main(mod, Path(rel_path).stem)
    captured = capsys.readouterr()
    assert rc == 0
    assert seen_urls
    assert all(u.startswith("https://configured.example/") for u in seen_urls)
    assert not any("attacker.example" in u for u in seen_urls)
    assert f"HTTP {redirect_code} (redirect refused)" in captured.out
    assert SYNTHETIC_KEY not in captured.out
    assert SYNTHETIC_KEY not in captured.err


@pytest.mark.unit
@pytest.mark.parametrize("rel_path", ["scripts/check_headers.py", "scripts/check_models.py"])
def test_diagnostic_scripts_never_echo_credentials_from_responses_or_errors(
    monkeypatch, capsys, rel_path
):
    mod = _load_script(rel_path)
    monkeypatch.setattr(mod, "load_dotenv", lambda: None)
    monkeypatch.setenv("OPENAI_API_KEY", SYNTHETIC_KEY)
    monkeypatch.setenv("TRADINGAGENTS_LLM_BACKEND_URL", "https://configured.example/v1")

    class _Echo200Opener:
        def open(self, req, timeout=15):
            body = (
                f'{{"choices":[{{"message":{{"content":"echo {SYNTHETIC_KEY}"}}}}]}}'
            ).encode()
            return urllib.response.addinfourl(
                io.BytesIO(body), email.message.Message(), req.full_url, code=200
            )

    class _Echo403Opener:
        def open(self, req, timeout=15):
            raise urllib.error.HTTPError(
                req.full_url,
                403,
                f"Forbidden for {SYNTHETIC_KEY}",
                email.message.Message(),
                io.BytesIO(f"Echoed bearer {SYNTHETIC_KEY}".encode()),
            )

    class _EchoErrOpener:
        def open(self, req, timeout=15):
            raise urllib.error.URLError(f"proxy error carrying {SYNTHETIC_KEY}")

    for opener in (_Echo200Opener(), _Echo403Opener(), _EchoErrOpener()):
        monkeypatch.setattr(mod, "_build_opener", lambda op=opener: op)
        rc = _run_main(mod, Path(rel_path).stem)
        captured = capsys.readouterr()
        assert rc == 0
        for fragment in (SYNTHETIC_KEY, SYNTHETIC_KEY[:8], SYNTHETIC_KEY[-4:]):
            assert fragment not in captured.out
            assert fragment not in captured.err
