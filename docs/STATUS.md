# PS59 — Handoff Status (task list: takeover brief 2026-10-02)

Legend: DONE · PARTIAL · TODO. One commit per task; update this file before each commit.

| # | Task | Status | Notes |
|---|------|--------|-------|
| 0 | Baseline: handoff audit + test pass | DONE | `python -m pytest` = 108 passed. Note: `make` is not installed on this Windows machine; `make test` ≡ `python -m pytest ps59/tests -q`. All previous-session backend work committed here. |
| 1 | CORE: activateVoyage() calls POST /plan for arbitrary start/goal (typed, map click); presets become quick-demo only; vessel works for custom routes | DONE | Exact-match preset coordinates still hit the cached fast path (with MC stats). Map-click pick fixed (blocking overlay removed + exact PROJ.inverse unprojection). Verified in browser: custom PC5 + icebreaker routes drawn, infeasible error path renders, export enabled. |
| 2 | HONESTY: label live results "Live estimate (reduced-resolution bundle, no Monte-Carlo)"; MC stats only on cached presets | DONE | Metrics panel now carries a source tag (teal "cached preset · Monte-Carlo evaluated" / orange "live estimate · reduced-resolution bundle · no Monte-Carlo"); MC rows are replaced by an explanatory note for live routes; encounter probabilities never shown live. Verified in browser both paths. |
| 3 | MAP: click start AND destination, draggable pins, swap button, route hover tooltips, same colors | DONE | `pickMode` state drives both pick buttons (crosshair cursor); start/goal pins drawn on canvas (teal start #4fd1c5 / white goal — route colors untouched); pins draggable (mousedown/move/up, click suppressed after drag, land warning on drop); "Swap start / destination" button; hover tooltip shows route name + cursor lat/lon + ≈km-along (haversine polyline sum, labelled ≈). Verified in browser: pick start, drag start pin onto land, swap, tooltip text. |
| 4 | ERRORS: structured /plan errors {code,message,suggested_cell?}, nearest-navigable suggestion, "Accept suggested point" button | DONE | Infeasible payloads now carry `error: {code: start/goal/points_not_navigable \| unroutable, message, suggested_cell?, suggested_cells?}` (old top-level fields kept for compatibility). UI shows the code, renders "Accept suggested start/goal (lat, lon)" buttons that fill the fields and replan; snapped points now visibly update the input fields ("start moved to nearest navigable water"). Known data artifact (pre-existing, documented): a few isolated land-mask holes near the pole (e.g. -84,45) are statically "navigable" but unreachable — accepting such a suggestion honestly fails with code `unroutable`; proper fix = coastline raster cleanup + bundle rebuild, out of scope. Verified in browser (both paths) + pytest EXIT=0. REFINEMENT (Task A): a
   suggestion is now offered only if the real planner can route it —
   `_pair_routable()` re-runs `plan()` on the post-accept request (pair's own
   window + snaps + PC5 ice/risk gating) before returning any suggested cell;
   mask-hole artifacts (-84,45; deep East-Antarctic plateau) are detected by
   component-size/reachability analysis and demoted. If no routable suggestion
   exists the error is returned WITHOUT one and the message says so ("its
   nearest modelled water is isolated or disconnected from the other endpoint,
   so no routable suggestion is offered"). Accept now always replans feasible
   (verified by 235-point land sweep + tests). |
| 5 | AUTOCOMPLETE via GET /locations; add Hobart, Cape Town, Punta Arenas, Christchurch (uncertain flag); mark/hide locations north of 60°S | DONE | UI fetches `/locations?limit=500` once at startup and populates a native datalist ("Location search" input in Voyage panel) with an "apply to start/destination" selector. Every option is marked honestly: "· coords uncertain" (per-entry `uncertain` flag) and "· north of 60°S (outside grid)". All four gateway ports added to config/locations.yaml as `type: port` with `uncertain: true` and approximate coords; north-of-60 selection sets fields but warns it is outside the modelled grid (planner rejects it with the honest 422/validation). Existing north-of-60 entries (Narsaq, Cape Horn, Cape Agulhas, Drake Passage North) get the same marking — chose marking over hiding so gateway ports remain visible reference points. Verified in browser: Hobart (outside grid) + McMurdo (in-grid) selections. |
| 6 | OFFLINE: service worker caching bundle, online/offline badge, network-disabled test | DONE | `web/sw.js` (versioned cache `ps59-v1`, bump VERSION when bundle/assets change): precaches the shell + every bundle-backed GET the UI can issue (incl. all `/risk/{lead}`); cache-first + populate-on-miss for any same-origin GET; the page posts its actual fetch list on `controllerchange` so boot fetches that race first-time SW registration are covered too. POST `/plan` is never cached — the planner is the local server. Offline badge `OFFLINE · cached bundle` lives in the **footer** (the topbar header was later removed at user request; badge re-homed there, dead topbar CSS removed, body grid rows fixed to `1fr 28px`), driven by `navigator.onLine` + online/offline events. Automated proof: `ps59/tests/test_offline.py` (Playwright + Chromium; `pip install playwright` then `python -m playwright install chromium`) in two honest modes: strict `set_offline(True)` → reload boots shell+data from the SW cache with the badge shown (Chromium's offline emulation also cuts loopback, so `/plan` cannot run in this mode — the UI says so honestly), then "internet cut, loopback alive" (every non-localhost request aborted) → a live custom route still computes; asserts not one recorded request left 127.0.0.1/localhost. `python -m pytest ps59/tests -q` EXIT=0. |
| 6+ | UI-CLEANUP: empty state on load, explicit Load-preset button, Compute disabled until both coords set | DONE | 0a: header removed (body grid 1fr 28px, no header HTML or CSS). 0b: page boots with blank inputs, no pins, no auto-loaded preset; Compute disabled until all four coord fields non-empty (hasCoords + updatePlanButton gating); right panel shows empty state via renderEmptyMetrics(). 0c: section renamed Quick demo presets; dropdown change no longer silently overwrites coords; explicit Load preset button (disabled until preset selected) shows Loaded preset note. 0d: test_offline.py fills all four coords before clicking plan-voyage, input events enable button; no test changes needed. Non-offline suite: 110 passed. |
| FIX | Layout regression from Task 0a header removal | DONE | `#layout` lacked `overflow: hidden` so the inner `minmax(0,1fr)` row resolved to 0 height → map canvas invisible. Fixed: added `overflow: hidden` to `#layout` CSS; deferred initial `draw()` call via `requestAnimationFrame` so canvas sizes correctly after browser paint. Added `test_layout_canvas_height_and_footer_position` in test_offline.py: asserts canvas height > 400px at 1280×720, footer at viewport bottom, panels > 200px, Compute disabled on empty boot. Non-offline suite: 110 passed. |
| FIX2 | Layout still broken after two failed patch attempts (stale SW + CSS conflicts) | DONE | **Root causes identified via browser diagnosis:** (1) The service worker (ps59-v1/v2) was cache-first for ALL files, including shell CSS/JS — so no CSS edit ever reached the browser without manually clearing site data in DevTools. (2) A previous partial edit left `body` as `display:flex` with `height:100%` and `#layout` with `height:100%` — conflicting rules that didn't establish the needed viewport fill. (3) A JS syntax error in `onMapClick` (a dangling template-literal expression + orphaned ternary branch split across lines 343-344) prevented `app.js` from parsing at all, making the map completely blank. **Fixes in one commit:** `style.css` — clean `body { display:grid; grid-template-rows: minmax(0,1fr) auto; height:100dvh }`, `#layout` reverts to no `height:100%` (grid row fills it naturally), `#footer { height:28px }`. `sw.js` — VERSION bumped to `ps59-v3`; shell files (`/`, `/index.html`, `/style.css`, `/app.js`, `/proj3031.js`) now use **network-first** (fetch → cache on success, fall back to cache on network error); data/bundle endpoints remain cache-first. `app.js` — `onMapClick` `setStatus()` call reconstructed. Both Playwright tests pass (`2 passed`). |
| DROPDOWN | "All dropdown-selected points infeasible" bug: diagnosis + fix + tests | DONE | **Cause (STEP 1):** NOT a frontend bug. (a) Primary: real July sea-ice physics at the fixed t0 = 2020-07-01 (winter-max ice) — PC5 refuses modelled SIC ≥ 0.90, which walls off McMurdo/Mawson/Casey/Davis/Halley/Troll/Syowa/Neumayer etc.; the icebreaker (~PC3, refuses ≥ 0.99) does route them. The typed/map-click pairs the user tried earlier were PC5-feasible Drake/Palmer-side water. (b) Secondary: stale yaml entries — 8 curated locations are north of 60°S (outside grid) and 6 in-grid ones sit on land/ice-shelf cells (nearest water 21–80 km away). **Fix (STEP 2):** `location_access()` computes static per-location flags (`in_grid` / `on_land` / `water_access`, main-component snap analysis, cached per bundle); `/locations` + `/locations/{id}` return them; the dropdown labels every entry and REFUSES to fill outside-grid or no-modelled-water selections (explicit validation message, fields untouched); land-located entries fill with an honest "route from nearest open water" note. Unroutable `/plan` errors now carry real planner evidence: max modelled SIC sampled on the straight start-goal line at lead 0 ("reaches 1.00 …; this class refuses SIC ≥ 0.90") plus a probe of every other vessel class — if one routes, the error names it and the UI renders a "Switch to <class> and replan" button (PC5→McMurdo → icebreaker, verified). `ross_ice_edge_north` lon 180 → -180 (same point, representable on the grid). `app.js` map-click `setStatus` ReferenceError fixed; service worker VERSION → `ps59-v4`. **Tests (STEP 3):** new `ps59/tests/test_location_feasibility.py` (6 tests: exact out-of-grid flag set; in-grid ⇒ modelled water; McMurdo PC5 blocked WITH icebreaker alternative; McMurdo icebreaker routes; every icebreaker-valid location participates in ≥2 voyages with other valid locations — counted in EITHER direction because some July stations are departure-locked but still reachable (e.g. Troll); PC5-feasible ⇒ icebreaker-feasible spot checks) + Playwright dropdown end-to-end in `test_offline.py` (Drake→McMurdo via the actual dropdown: PC5 blocked with the icebreaker button → click → feasible route drawn). Full suite: `python -m pytest ps59/tests -q` EXIT=0 (119 passed). **What remains:** the 6 land-cell entries keep visible snap labels (no invented precision added); the South Pole region is in-grid modelled water but unreachable in July for every modelled vessel class — it fails with the honest "no modelled vessel class can route this pair" message rather than being hidden. |
| LOC-CLEANUP | Locations list cleanup: remove out-of-grid / uncertain / unjustified entries | DONE | Removed 16 entries from `config/locations.yaml` (23 remain): all 8 north-of-60°S ports/waypoints (Hobart, Cape Town, Punta Arenas, Christchurch/Lyttelton, Narsaq, Cape Horn, Cape Agulhas, Drake Passage North), the nominal Antarctic Circle / Vinson Massif / Transantarctic Mountains / South Pole waypoints (not marine destinations; South Pole also never routable in any modelled ice state), and the three "summer ice edge" references (seasonal fabrications, misleading against the fixed July t0). De-flagged the last two `uncertain` entries with justification: Halley VI lon corrected to the documented post-2017 position (75°34'S 26°11'W) and Drake Passage South kept as a nominal open-water waypoint (approximate by definition, stated in its note). New yaml-level tests: `test_all_locations_inside_modelled_grid`, `test_no_location_flagged_uncertain`; `OUT_OF_GRID` expectation in `test_location_feasibility.py` is now empty (all 23 in-grid + water-snapping). Search placeholder "e.g. Hobart" → "e.g. McMurdo"; sw VERSION → ps59-v5. |

| 7 | AVOID-AREA: optional blocked_cells in /plan, "Avoid this area" UI, test route changes | TODO | |
| 8 | FIXTURES+BENCH: 4 scenarios to ps59/tests/fixtures/, stop pytest writing report files, benchmark_plan.py 12+ seeded pairs incl. long routes, honest p50/p95 + infeasibles | PARTIAL | scripts/benchmark_plan.py exists (old form, writes JSON to repo root — root JSONs now gitignored). |
| 9 | DOCS: README Mermaid diagram, docs/PITCH.md (3-min script, 5 slides, judge Q&A), docs/DEMO.md | PARTIAL | PHASE1_CACHED_VS_LIVE_REPORT.md + PHASE1_VESSEL_AND_DATE_LIMITATIONS.md exist. Departure date = documented limitation (planner has fixed t0; do NOT add a fake date control). |

## Known constraints (do not violate)
- No Leaflet/MapLibre/OSM/Nominatim; existing EPSG:3031 canvas only.
- No fabricated numbers/controls; label anything simulated; no real-vessel naming.
- demo_bundle/ (~1.57 MB) is committed and is the only data needed live.
- Departure date unsupported by planner (fixed t0) — document, don't fake.
- `make test` ≡ `python -m pytest` (make absent locally).

## Offline manual check (Task 6)
1. Run the app: `python -m ps59.demo --offline --no-open` → http://127.0.0.1:8059/
   (first load online — this installs the service worker and warms its cache).
2. DevTools → Network tab → Throttling → **Offline** → reload. The whole app
   (shell + map data + scenarios) boots from the on-device cache and the orange
   `OFFLINE · cached bundle` badge appears in the footer (right-hand end).
3. Compute a custom route (e.g. start -61.25, -50.5 → destination -63.25, -64.5).
   - DevTools "Offline" is an *emulation*: it also cuts loopback, so `/plan`
     shows "Cannot reach the local planner service" — a Chromium emulation
     limitation, stated honestly in the UI, not an app bug.
   - True no-internet check: disable Wi-Fi/unplug instead (loopback stays up)
     → reload + compute works end-to-end. The automated test in
     `ps59/tests/test_offline.py` proves both halves.

## Manual test checklist (after Task 5) — for the human takeover reviewer
Start the server: `python -m ps59.demo --offline --no-open`, open
`http://127.0.0.1:8059/` in a browser at ~1280×720.

1. **Preset demo**: pick each of the 4 scenarios; feasible ones show a route,
   teal "cached preset · Monte-Carlo evaluated" tag and MC rows; the
   infeasible one shows its failure honestly.
2. **Custom route**: type start -61, -50 and destination -67, -68, compute →
   orange "live estimate · reduced-resolution bundle · no Monte-Carlo" tag,
   no MC rows, 3 routes drawn (colors unchanged), explanation text, export
   button enabled; downloaded JSON has a demo disclaimer.
3. **Vessel class**: switch vessel to the icebreaker and recompute the same
   pair → metrics change; a pair infeasible for PC5 (e.g. into the July
   Weddell sea-ice, goal -70.5, -20) should succeed for the icebreaker.
4. **Map pick**: "Pick start on map" → click water (crosshair cursor) →
   fields fill; same for destination. Pins render (teal start / white goal).
5. **Drag pins**: drag either pin (grab cursor) → fields follow live; drop on
   land → warning that planning will snap; the follow-up plan visibly moves
   the field to the snapped water cell ("moved to nearest navigable water").
6. **Swap**: "Swap start / destination" exchanges both field pairs.
7. **Hover tooltip**: hover any route → tooltip with route name, cursor
   lat/lon and ≈km along route (≈ because it is a polyline great-circle sum).
8. **Land point + Accept suggestion**: start -81, 30 / goal -80, 40, compute →
   structured error shown with code (e.g. goal_not_navigable) and an
   "Accept suggested goal (lat, lon)" button; clicking fills + replans.
   Note: a suggestion can itself be unroutable (mask holes near the pole,
   e.g. -84, 45) and then fails honestly with code `unroutable` — known
   pre-existing coastline-raster artifact.
9. **Location search**: type "McM" → "McMurdo Station (US)"; selecting it as
   destination fills the fields with a note. Compute with PC5 → honest
   infeasible with sampled July sea-ice evidence and a "Switch to
   Polar-icebreaker class ~PC3 (ASSUMPTION) and replan" button → click it →
   route draws. Every listed location is inside the grid; there are no
   uncertain or gateway-port entries any more (cleanup removed them).
10. **Layout**: 1280×720 without scrolling; no external network requests
    (bundle + UI served same-origin only).
