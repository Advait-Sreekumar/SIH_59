"""`python -m ps59.demo --offline` — build/load the bundle and serve the offline UI.

Cold start target: < 30 s from a clean tree (bundle built on first run, then cached).
Binds 127.0.0.1 only. No network access of any kind.
"""
from __future__ import annotations

import argparse
import time
import webbrowser

from ps59.api.bundle import DEFAULT_BUNDLE


def _ensure_bundle(rebuild: bool) -> float:
    """Build the bundle if absent (or if --rebuild); return seconds spent."""
    t = time.perf_counter()
    if rebuild or not (DEFAULT_BUNDLE / "manifest.json").exists():
        from ps59.demo.build_bundle import build
        m = build()
        print(f"[demo] built bundle: {m['total_mb']} MB")
    else:
        print(f"[demo] using cached bundle at {DEFAULT_BUNDLE}")
    return time.perf_counter() - t


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="PS59 offline demo server")
    ap.add_argument("--offline", action="store_true",
                    help="explicit offline flag (the server is always offline)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8059)
    ap.add_argument("--rebuild", action="store_true", help="force-rebuild the bundle")
    ap.add_argument("--no-open", action="store_true", help="do not open a browser")
    ap.add_argument("--no-serve", action="store_true",
                    help="build + load + self-check only, then exit (used for timing/CI)")
    args = ap.parse_args(argv)

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(f"[demo] refusing to bind non-loopback host '{args.host}'")

    t0 = time.perf_counter()
    build_s = _ensure_bundle(args.rebuild)

    from fastapi.testclient import TestClient
    from ps59.api.app import create_app
    app = create_app()
    with TestClient(app) as c:               # self-check: bundle loads + health ok
        h = c.get("/health").json()
        assert h["status"] == "ok", f"health check failed: {h}"
    ready_s = time.perf_counter() - t0
    print(f"[demo] ready in {ready_s:.2f}s (bundle {build_s:.2f}s) — "
          f"t0={h.get('t0')} leads={h.get('leads_days')}")

    if args.no_serve:
        print(f"[demo] --no-serve: cold-start {ready_s:.2f}s (< 30s target)")
        return

    url = f"http://{args.host}:{args.port}/"
    print(f"[demo] serving offline UI at {url}  (Ctrl-C to stop)")
    if not args.no_open:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
