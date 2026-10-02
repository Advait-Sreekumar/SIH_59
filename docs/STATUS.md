# PS59 — Handoff Status (task list: takeover brief 2026-10-02)

Legend: DONE · PARTIAL · TODO. One commit per task; update this file before each commit.

| # | Task | Status | Notes |
|---|------|--------|-------|
| 0 | Baseline: handoff audit + test pass | DONE | `python -m pytest` = 108 passed. Note: `make` is not installed on this Windows machine; `make test` ≡ `python -m pytest ps59/tests -q`. All previous-session backend work committed here. |
| 1 | CORE: activateVoyage() calls POST /plan for arbitrary start/goal (typed, map click); presets become quick-demo only; vessel works for custom routes | DONE | Exact-match preset coordinates still hit the cached fast path (with MC stats). Map-click pick fixed (blocking overlay removed + exact PROJ.inverse unprojection). Verified in browser: custom PC5 + icebreaker routes drawn, infeasible error path renders, export enabled. |
| 2 | HONESTY: label live results "Live estimate (reduced-resolution bundle, no Monte-Carlo)"; MC stats only on cached presets | DONE | Metrics panel now carries a source tag (teal "cached preset · Monte-Carlo evaluated" / orange "live estimate · reduced-resolution bundle · no Monte-Carlo"); MC rows are replaced by an explanatory note for live routes; encounter probabilities never shown live. Verified in browser both paths. |
| 3 | MAP: click start AND destination, draggable pins, swap button, route hover tooltips, same colors | DONE | `pickMode` state drives both pick buttons (crosshair cursor); start/goal pins drawn on canvas (teal start #4fd1c5 / white goal — route colors untouched); pins draggable (mousedown/move/up, click suppressed after drag, land warning on drop); "Swap start / destination" button; hover tooltip shows route name + cursor lat/lon + ≈km-along (haversine polyline sum, labelled ≈). Verified in browser: pick start, drag start pin onto land, swap, tooltip text. |
| 4 | ERRORS: structured /plan errors {code,message,suggested_cell?}, nearest-navigable suggestion, "Accept suggested point" button | DONE | Infeasible payloads now carry `error: {code: start/goal/points_not_navigable \| unroutable, message, suggested_cell?, suggested_cells?}` (old top-level fields kept for compatibility). UI shows the code, renders "Accept suggested start/goal (lat, lon)" buttons that fill the fields and replan; snapped points now visibly update the input fields ("start moved to nearest navigable water"). Known data artifact (pre-existing, documented): a few isolated land-mask holes near the pole (e.g. -84,45) are statically "navigable" but unreachable — accepting such a suggestion honestly fails with code `unroutable`; proper fix = coastline raster cleanup + bundle rebuild, out of scope. Verified in browser (both paths) + pytest EXIT=0. |
| 5 | AUTOCOMPLETE via GET /locations; add Hobart, Cape Town, Punta Arenas, Christchurch (uncertain flag); mark/hide locations north of 60°S | PARTIAL | /locations + config/locations.yaml done (~38 entries). Missing: the 4 gateway ports, north-of-60 hiding, UI autocomplete. |
| 6 | OFFLINE: service worker caching bundle, online/offline badge, network-disabled test | TODO | |
| 7 | AVOID-AREA: optional blocked_cells in /plan, "Avoid this area" UI, test route changes | TODO | |
| 8 | FIXTURES+BENCH: 4 scenarios to ps59/tests/fixtures/, stop pytest writing report files, benchmark_plan.py 12+ seeded pairs incl. long routes, honest p50/p95 + infeasibles | PARTIAL | scripts/benchmark_plan.py exists (old form, writes JSON to repo root — root JSONs now gitignored). |
| 9 | DOCS: README Mermaid diagram, docs/PITCH.md (3-min script, 5 slides, judge Q&A), docs/DEMO.md | PARTIAL | PHASE1_CACHED_VS_LIVE_REPORT.md + PHASE1_VESSEL_AND_DATE_LIMITATIONS.md exist. Departure date = documented limitation (planner has fixed t0; do NOT add a fake date control). |

## Known constraints (do not violate)
- No Leaflet/MapLibre/OSM/Nominatim; existing EPSG:3031 canvas only.
- No fabricated numbers/controls; label anything simulated; no real-vessel naming.
- demo_bundle/ (~1.57 MB) is committed and is the only data needed live.
- Departure date unsupported by planner (fixed t0) — document, don't fake.
- `make test` ≡ `python -m pytest` (make absent locally).

## Manual test checklist (after Task 5)
See docs/DEMO.md once written; until then: plan custom route, preset route, map
click pick, vessel switch, land-point error, export download, 1280×720 layout.
