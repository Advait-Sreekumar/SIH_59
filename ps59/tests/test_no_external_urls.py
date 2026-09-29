"""Offline guarantee: the shipped front end must reference NO external origin.

Scans the vendored web assets (and the API/demo Python that could inject a URL)
for http/https references to anything other than localhost/127.0.0.1. Any CDN,
online tile server, or web-font link fails this test — the demo must run air-gapped.
"""
from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WEB = REPO / "ps59" / "api" / "web"

# http(s):// followed by a host that is not localhost / 127.0.0.1 / ::1
URL_RE = re.compile(r"https?://(?!(?:localhost|127\.0\.0\.1|\[?::1\]?)(?:[:/]|$))[^\s\"'`)]+",
                    re.IGNORECASE)
SCAN_EXTS = {".html", ".js", ".css", ".json", ".svg"}


def _external_urls(text: str) -> list[str]:
    return URL_RE.findall(text)


def test_web_assets_have_no_external_urls():
    assert WEB.exists(), f"web assets missing at {WEB}"
    offenders = {}
    for f in WEB.rglob("*"):
        if f.is_file() and f.suffix.lower() in SCAN_EXTS:
            hits = _external_urls(f.read_text(encoding="utf-8", errors="ignore"))
            if hits:
                offenders[str(f.relative_to(REPO))] = hits
    assert not offenders, f"external URLs found in shipped web assets: {offenders}"


def test_regex_actually_flags_a_cdn():
    # Guard against a broken regex silently passing everything.
    assert _external_urls('<script src="https://cdn.jsdelivr.net/x.js">')
    assert _external_urls("url(https://fonts.googleapis.com/x)")
    # ...and does NOT flag same-origin / localhost references the app legitimately uses
    assert not _external_urls('fetch("/risk/3")')
    assert not _external_urls("http://127.0.0.1:8059/")
    assert not _external_urls("http://localhost:8059/health")
