"""Task 6 offline proof — service worker, OFFLINE badge, zero external hosts.

Requires:  pip install playwright && python -m playwright install chromium
(skipped automatically when Playwright is absent).

Starts a real uvicorn server on 127.0.0.1 (ephemeral port) in a thread and
drives headless Chromium through two honest modes, recording EVERY request:

1. STRICT OFFLINE (context.set_offline(True), like DevTools "Offline"):
   reload — the shell and the entire bundle-backed data layer must boot from
   the service-worker cache, and the OFFLINE badge must show. (The planner
   POST cannot be tested here: Chromium's offline emulation cuts loopback
   too, so /plan fails with ERR_INTERNET_DISCONNECTED — the UI reports that
   honestly. That is a browser-emulation limitation, not app behaviour.)

2. INTERNET CUT, LOOPBACK ALIVE (every non-localhost request is aborted at
   the browser level): a custom route must still compute. Combined with the
   strict-offline mode this proves the app needs zero internet: UI + data
   come from the on-device cache, and the only live traffic is the local
   planner server on this machine.

Final assertion: not one recorded request left 127.0.0.1/localhost.
"""
from __future__ import annotations

import threading
import time
from urllib.parse import urlparse

import pytest

from ps59.api.app import create_app
from ps59.demo.build_bundle import BUNDLE, build

_LOCAL = ("127.0.0.1", "localhost")


@pytest.fixture(scope="module")
def server():
    uvicorn = pytest.importorskip("uvicorn")
    if not (BUNDLE / "manifest.json").exists():
        build()
    config = uvicorn.Config(create_app(), host="127.0.0.1", port=0,
                            log_level="error", access_log=False)
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.time() + 60
    while not srv.started and time.time() < deadline:
        time.sleep(0.05)
    if not srv.started:
        raise RuntimeError("uvicorn test server did not start")
    port = srv.servers[0].sockets[0].getsockname()[1]
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True


def _boot(page, base):
    page.goto(base + "/", wait_until="load")
    page.wait_for_function("window.__PS59_BOOTED === true", timeout=60_000)


def test_offline_service_worker_badge_and_no_external_hosts(server):
    pw = pytest.importorskip("playwright.sync_api")
    seen: list[str] = []
    blocked_external: list[str] = []
    with pw.sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            ctx = browser.new_context()
            page = ctx.new_page()
            page.on("request", lambda r: seen.append(r.url))
            _boot(page, server)
            # SW installed, activated, warmed and controlling this page —
            # only then is its cache guaranteed complete for an offline reload.
            page.wait_for_function("navigator.serviceWorker.controller !== null",
                                   timeout=60_000)

            # --- 1. strict offline: shell + data from the SW cache ----------
            ctx.set_offline(True)
            assert page.evaluate("navigator.onLine") is False
            page.reload(wait_until="load")
            _boot(page, server)
            assert page.locator("#badge-offline").is_visible()

            # --- 2. internet cut, loopback alive: custom route computes -----
            ctx.set_offline(False)
            assert page.evaluate("navigator.onLine") is True

            def _cut_internet(route):
                if urlparse(route.request.url).hostname in _LOCAL:
                    route.continue_()
                else:
                    blocked_external.append(route.request.url)
                    route.abort()

            ctx.route("**/*", _cut_internet)
            # Deliberately NOT an exact preset match — those take the cached
            # fast path and never POST /plan; these are open-drake water, so
            # the live planner is feasible for either vessel class.
            page.fill("#start-lat", "-61.25")
            page.fill("#start-lon", "-50.5")
            page.fill("#goal-lat", "-63.25")
            page.fill("#goal-lon", "-64.5")
            page.click("#plan-voyage")
            page.wait_for_function(
                "window.__PS59_LAST_PLAN && window.__PS59_LAST_PLAN.feasible === true",
                timeout=90_000)
        finally:
            browser.close()
    assert not blocked_external, f"external requests attempted: {blocked_external[:5]}"
    external = sorted({u for u in seen if urlparse(u).hostname not in _LOCAL})
    assert not external, f"external hosts contacted: {external[:5]}"
