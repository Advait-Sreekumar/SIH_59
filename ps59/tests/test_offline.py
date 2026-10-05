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
    # The landing gate blocks the app until the user acts — dismiss it.
    if page.locator("#landing").count():
        page.click("#landing-start")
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

            # Playback must run entirely from the SW-cached per-lead frames:
            # risk + iceberg forecasts for every served lead are pre-warmed.
            page.check("#lead-loop")
            page.click("#lead-play")
            page.wait_for_function(
                "document.getElementById('lead-label').textContent === '+7 days'",
                timeout=45_000)
            page.click("#lead-play")   # pause
            assert page.locator("#lead-play").text_content() == "Play"
            page.uncheck("#lead-loop")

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


def test_dropdown_end_to_end_pc5_blocked_then_icebreaker(server):
    """Dropdown-selected start + destination must compute: with PC5 the July
    ice blocks McMurdo so the UI must show the specific actionable error and a
    switch-to-icebreaker button; clicking it must produce a drawn route."""
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            _boot(page, server)
            page.wait_for_function(
                "document.querySelectorAll('#location-list option').length > 0",
                timeout=30_000)

            def _pick(target, name):
                page.select_option("#location-target", target)
                page.fill("#location-search", name)
                page.dispatch_event("#location-search", "change")

            _pick("start", "Drake Passage South")
            _pick("goal", "McMurdo Station (US)")
            assert page.evaluate(
                "document.getElementById('goal-lat').value") == "-77.85"
            assert not page.evaluate(
                "document.getElementById('plan-voyage').disabled"), \
                "Compute button must enable after dropdown fill"
            page.click("#plan-voyage")
            page.wait_for_function(
                "window.__PS59_LAST_PLAN && window.__PS59_LAST_PLAN.feasible === false"
                " && window.__PS59_LAST_PLAN.error"
                " && window.__PS59_LAST_PLAN.error.alternative_vessel_class",
                timeout=120_000)
            assert "SIC" in page.evaluate(
                "window.__PS59_LAST_PLAN.error.message")
            switch = page.locator("#accept-suggestions button",
                                  has_text="Switch to")
            assert switch.count() == 1
            switch.click()
            page.wait_for_function(
                "window.__PS59_LAST_PLAN && window.__PS59_LAST_PLAN.feasible === true"
                " && window.__PS59_LAST_PLAN.routes_geo.recommended.coordinates.length > 2",
                timeout=120_000)
        finally:
            browser.close()


def test_playback_caption_steps_loop_and_stop(server):
    """Task PLAY: the forecast lead panel must carry the exact honest caption,
    the real bundle t0 date, step through the SERVED leads (~1 step/s), stop at
    the last frame without loop, and wrap with loop on."""
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            _boot(page, server)

            # Exact caption at the boot lead (3): verbatim required label.
            assert page.locator("#lead-caption").text_content() == (
                "Forecast navigation-risk field and iceberg positions, "
                "lead day 3 (model forecast, not observation).")
            # Real date only because the bundle carries t0 = 2020-07-01.
            assert page.locator("#lead-date").text_content() == \
                "2020-07-04 (model t0 2020-07-01 + 3 d)"

            # Play: steps 3 -> 5 immediately, keeps stepping to 7, then stops
            # (loop off) instead of silently wrapping.
            page.click("#lead-play")
            page.wait_for_function(
                "document.getElementById('lead-label').textContent === '+5 days'",
                timeout=10_000)
            assert page.locator("#lead-play").text_content() == "Pause"
            page.wait_for_function(
                "document.getElementById('lead-play').textContent === 'Play'",
                timeout=10_000)
            assert page.locator("#lead-label").text_content() == "+7 days"
            assert page.locator("#lead-caption").text_content().endswith(
                "lead day 7 (model forecast, not observation).")
            assert "2020-07-08" in page.locator("#lead-date").text_content()

            # Loop on: playback wraps past the last served lead back to day 0.
            page.check("#lead-loop")
            page.click("#lead-play")
            page.wait_for_function(
                "document.getElementById('lead-label').textContent === '+0 days'",
                timeout=10_000)
            assert page.locator("#lead-play").text_content() == "Pause"
            page.click("#lead-play")   # pause
            page.uncheck("#lead-loop")

            # The caption tracks manual slider moves too.
            page.evaluate(
                "document.getElementById('lead-slider').value = '0'; "
                "document.getElementById('lead-slider').dispatchEvent("
                "new Event('input'))")
            page.wait_for_function(
                "document.getElementById('lead-caption').textContent.endsWith("
                "'lead day 0 (model forecast, not observation).')",
                timeout=10_000)
        finally:
            browser.close()


def test_landing_gate_start_skip_and_reduced_motion(server):
    """Task LANDING: a first-run gate with the app's own visual language. The
    gate never auto-advances, the honesty footer stays visible on it, Start
    fades into the booted app, Skip enters instantly, and
    prefers-reduced-motion freezes the backdrop rotation."""
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.goto(server + "/", wait_until="load")

            # Gate is up before the app; the honesty footer sits above it.
            assert page.locator("#landing").is_visible()
            assert page.locator("#landing-start").is_visible()
            assert page.locator("#landing-skip").is_visible()
            assert "PS59 Antarctic Navigation Decision Support" in \
                page.locator("#landing-content h1").text_content()
            assert page.locator("#footer").is_visible()
            assert page.locator("#footer-text").is_visible()

            # The real-coastline backdrop is rotating (angle strictly advances).
            page.wait_for_function("window.__PS59_LANDING_ROT() > 0",
                                   timeout=15_000)
            rot = page.evaluate("window.__PS59_LANDING_ROT()")
            page.wait_for_function(f"window.__PS59_LANDING_ROT() > {rot}",
                                   timeout=15_000)

            # Start: gate leaves the DOM, app boots behind it.
            page.click("#landing-start")
            page.wait_for_function("window.__PS59_BOOTED === true",
                                   timeout=60_000)
            page.wait_for_function("!document.getElementById('landing')",
                                   timeout=5_000)

            # Reload -> gate again; Skip enters instantly (no fade wait).
            page.reload(wait_until="load")
            assert page.locator("#landing").is_visible()
            page.click("#landing-skip")
            page.wait_for_function("!document.getElementById('landing')",
                                   timeout=2_000)
            assert page.locator("#footer").is_visible()

            # prefers-reduced-motion: backdrop frozen (rotation stays 0),
            # Start still enters the app.
            ctx2 = browser.new_context(reduced_motion="reduce")
            page2 = ctx2.new_page()
            page2.goto(server + "/", wait_until="load")
            page2.wait_for_function("window.__PS59_LANDING_ROT() !== undefined",
                                    timeout=15_000)
            page2.wait_for_timeout(800)
            assert page2.evaluate("window.__PS59_LANDING_ROT()") == 0
            page2.click("#landing-start")
            page2.wait_for_function("window.__PS59_BOOTED === true",
                                    timeout=60_000)
            ctx2.close()
        finally:
            browser.close()


def test_layout_canvas_height_and_footer_position(server):
    """Guard against the header-removal regression: canvas must be visible and
    the footer must be at the bottom of the viewport, not floating mid-screen."""
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            _boot(page, server)

            canvas_h = page.evaluate(
                "document.getElementById('map').getBoundingClientRect().height")
            assert canvas_h > 400, (
                f"Map canvas height {canvas_h}px is too small — layout likely squashed")

            footer_bottom = page.evaluate(
                "document.getElementById('footer').getBoundingClientRect().bottom")
            assert abs(footer_bottom - 720) < 4, (
                f"Footer bottom {footer_bottom}px is not at viewport bottom (720px)")

            # No panel should have zero height (sidebar or metrics panel collapsed)
            for panel_id in ("sidebar", "metrics-panel"):
                h = page.evaluate(
                    f"document.getElementById('{panel_id}').getBoundingClientRect().height")
                assert h > 200, (
                    f"#{panel_id} height {h}px — panel likely collapsed")

            # Compute button must be disabled on empty boot
            disabled = page.evaluate(
                "document.getElementById('plan-voyage').disabled")
            assert disabled, "Compute button should be disabled until coords are set"
        finally:
            browser.close()


def test_map_zoom_click_matches_transform_at_3x(server):
    """Zoom feature: +/− buttons zoom, the wheel zooms toward the cursor (the
    lat/lon under a fixed canvas point must not move), drag pans, and — the
    core honesty check — a map click at 3x zoom fills the coordinate fields
    with exactly what the public PROJ transform + view state predict."""
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as p:
        browser = p.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            _boot(page, server)

            # Zoom buttons work and clamp at the 1x..8x range.
            page.click("#zoom-in")
            page.click("#zoom-in")
            assert page.evaluate("window.__PS59_VIEW().zoom") == pytest.approx(2.25)
            page.evaluate("window.__PS59_SET_ZOOM(3)")
            assert page.evaluate("window.__PS59_VIEW().zoom") == 3

            def _latlon_under(view, px, py):
                # Independent arithmetic: canvas point -> zoom-1 world point ->
                # projected metres -> PROJ.inverse. Written from the documented
                # transform, not by calling app.js internals.
                wx = view["w"] / 2 + (px - view["w"] / 2 - view["pan"]["x"]) / view["zoom"]
                wy = view["h"] / 2 + (py - view["h"] / 2 - view["pan"]["y"]) / view["zoom"]
                b = view["bounds"]
                s = min(view["w"] / (b["xmax"] - b["xmin"]),
                        view["h"] / (b["ymax"] - b["ymin"]))
                ox = (view["w"] - s * (b["xmax"] - b["xmin"])) / 2
                oy = (view["h"] - s * (b["ymax"] - b["ymin"])) / 2
                return page.evaluate(
                    "([bx, by]) => PROJ.inverse(bx, by)",
                    [b["xmin"] + (wx - ox) / s, b["ymin"] + (view["h"] - wy - oy) / s])

            # Wheel zoom toward cursor: the lat/lon under a fixed point that the
            # cursor hovers must stay put across a zoom step.
            box = page.locator("#map").bounding_box()
            cx, cy = box["x"] + box["width"] * 0.62, box["y"] + box["height"] * 0.4
            before = _latlon_under(page.evaluate("window.__PS59_VIEW()"),
                                   box["width"] * 0.62, box["height"] * 0.4)
            page.mouse.move(cx, cy)
            page.mouse.wheel(0, -240)
            page.wait_for_timeout(150)
            after = _latlon_under(page.evaluate("window.__PS59_VIEW()"),
                                  box["width"] * 0.62, box["height"] * 0.4)
            assert page.evaluate("window.__PS59_VIEW().zoom") > 3
            assert abs(before["lat"] - after["lat"]) < 0.5, "wheel zoom must anchor the cursor point"
            assert abs(before["lon"] - after["lon"]) < 0.5

            # Drag pans when zoomed.
            pan_before = page.evaluate("window.__PS59_VIEW().pan")
            page.mouse.move(cx, cy)
            page.mouse.down()
            page.mouse.move(cx + 60, cy - 30, steps=5)
            page.mouse.up()
            pan = page.evaluate("window.__PS59_VIEW().pan")
            assert abs(pan["x"] - (pan_before["x"] + 60)) < 2 and \
                   abs(pan["y"] - (pan_before["y"] - 30)) < 2, \
                f"drag should pan the view: before={pan_before} after={pan}"

            # Reset restores the fitted 1x view.
            page.click("#zoom-reset")
            view = page.evaluate("window.__PS59_VIEW()")
            assert view["zoom"] == 1 and view["pan"] == {"x": 0, "y": 0}

            # Core check: click at 3x zoom fills the fields with the exact
            # lat/lon the transform predicts for that canvas point. Chromium
            # reports mouse events with integer-rounded client coords, so the
            # prediction must use the rounded point the handler will see.
            page.evaluate("window.__PS59_SET_ZOOM(3)")
            view = page.evaluate("window.__PS59_VIEW()")
            click_x = box["x"] + round(view["w"] * 0.62)
            click_y = box["y"] + round(view["h"] * 0.4)
            expected = _latlon_under(view, round(click_x) - box["x"],
                                     round(click_y) - box["y"])
            page.click("#pick-start")
            page.mouse.click(click_x, click_y)
            lat = float(page.evaluate("document.getElementById('start-lat').value"))
            lon = float(page.evaluate("document.getElementById('start-lon').value"))
            assert abs(lat - expected["lat"]) < 0.02, \
                f"clicked lat {lat} != transform-predicted {expected['lat']}"
            assert abs(lon - expected["lon"]) < 0.02, \
                f"clicked lon {lon} != transform-predicted {expected['lon']}"
        finally:
            browser.close()
