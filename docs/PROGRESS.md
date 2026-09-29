# PS59 — Progress Log

Antarctic Iceberg Trajectory & Navigation Decision-Support System.
Milestone-by-milestone status. Numbers here are regenerated from code, never
hand-edited (`make train-physics` → `artifacts/m2/`, `make eval` → `reports/`).
A one-paragraph honest summary of every milestone report, with links, is in
[`reports/SUMMARY.md`](../reports/SUMMARY.md).

## M1 — Foundation + real-data State ✅ (approved)

- Canonical gridded **State** builder (EPSG:4326, 0.25°, 121×1440), real-data
  adapters (icebergs, ocean currents/SSH, SST, SIC, bathymetry), provenance +
  validity masks, QC report. `python -m ps59.state.build_real`.
- Honest data inventory (`docs/data_inventory.md`) and limitations
  (`docs/LIMITATIONS.md`). 37 State-builder tests passing.

## M2 — QC, baselines, climatology-forced drift, leakage-proof validation ✅

**Housekeeping:** git repo initialised, M1 tagged `m1-foundation`, `.gitignore`
for data/artifacts/caches, stale `d:/SIH/` README paths fixed, `make test` green
from a clean checkout (fixtures regenerated offline by `conftest.py`).

**Track QC & dataset** (`ps59/physics/qc.py`, `dataset.py`): dedup, unphysical-jump
removal, gap/breakup segmentation — all counted. Raw **111 bergs / 67,576 fixes →
111 bergs / 284 segments / 67,546 fixes**. Grounded/stationary bergs are no longer
dropped by a whole-track rule; instead each **(berg, t0, lead) sample** is kept only
if the berg was drifting in the **trailing window ending at t0** (past-only, causal):
threshold **1.0 km/day / 5 d** → **331,499 samples built → 140,235 kept**, with only
**1** effectively-grounded berg reported separately (see `FUTURE_WORK.md` and
LIMITATIONS item 6). Samples are (berg, t0, lead) with leads **1/2/3/5/7 days**,
geodesic (WGS84) distances throughout.

**Baselines** (`baselines.py`): persistence; constant-velocity (last-N-days ENU
velocity, N tuned on train → **N=2d**); per-cell/season climatological drift
(train only).

**Physics** (`drift.py`): empirical free-drift transfer
`v_iceberg = a_w·R(θ)·v_current·(1 − a_ice·SIC)`, forced by a single-day GLORYS
current climatology + monthly NSIDC SIC climatology (train years only), **no
wind**. 3 coefficients fitted on **train only** (Nelder-Mead, seed 59):
`a_w ≈ 0.26–0.30`, `θ ≈ 0–3°`, `a_ice = 0.0` (SIC term added nothing).

**Validation** (`dataset.py`, `eval/metrics.py`): three leakage-proof splits
(time / iceberg / combined), `assert_no_leakage`, berg-level bootstrap CIs,
paired skill-vs-CV CIs.

### Headline (combined split — unseen bergs, later years), median position error

| lead | persistence | clim-drift | **constant-velocity** | physics | physics skill vs CV |
| --- | --- | --- | --- | --- | --- |
| 1 d | 4.1 km | 4.2 km | **2.3 km** | 3.8 km | −66% (CI −91,−40) |
| 2 d | 7.9 km | 8.0 km | **4.9 km** | 7.3 km | −50% (CI −68,−29) |
| 3 d | 11.5 km | 11.7 km | **7.6 km** | 10.8 km | −40% (CI −56,−20) |
| 5 d | 18.7 km | 18.6 km | **13.9 km** | 17.6 km | −24% (CI −45,−3) |
| 7 d | 25.5 km | 25.3 km | **20.9 km** | 23.6 km | −11% (CI −31,+8) |

**What works:** constant-velocity is the strong model at every lead; physics
beats persistence and climatological drift (best *no-history* predictor).
**What doesn't:** physics does **not** beat constant-velocity — expected, because
it has no wind and uses static-climatology currents. Full tables + plot +
interpretation + causal-inclusion sensitivity sweep in `reports/m2_baselines.md`.

**M3 groundwork (built, not trained):** tested feature builder
(`ps59/features/ml_features.py`) — recent velocity/heading, size, SIC-at-berg,
distance-to-coast, bathymetry, season, and physics-predicted displacement.

## M3 — ML residual + conformal uncertainty ✅

Prediction = **constant-velocity forecast + a learned (dE, dN) km residual**; the
physics-predicted displacement is a **feature**, not the base. Everything (physics
coefficients, constant-velocity N, feature scaling, residual model + its
grouped-by-berg hyper-parameter CV) is fit on the **proper-train only**; the test
set is scored **once** per final config. Regenerate with `make ml` →
`artifacts/m3/` + `reports/m3_ml_residual.md`.

**Model selection — "simplest that wins"** (ridge α∈{0.1,1,10,100} vs
HistGradientBoosting; ridge kept unless GBM beats best ridge by >2% on grouped CV):
- **time**: `ridge` α=100 (grouped-by-berg CV median 7.43 km).
- **iceberg**: `gbm` lr=0.1/depth=3/300 trees (CV median 6.93 km).
- **combined (HEADLINE)**: `ridge` α=100 (CV median 7.57 km).

### Headline (combined split — unseen bergs, later years), median error & skill vs CV

| lead | constant-velocity | CV+ML | skill vs CV (95% berg-bootstrap CI) |
| --- | --- | --- | --- |
| 1 d | **2.29 km** | 2.38 km | −3.4% (−10.7, +1.8) |
| 2 d | **4.87 km** | 5.01 km | −3.3% (−11.7, +4.3) |
| 3 d | **7.65 km** | 7.96 km | −3.4% (−11.4, +6.0) |
| 5 d | 13.89 km | 14.04 km | −0.6% (−10.7, +11.9) |
| 7 d | 20.87 km | **20.10 km** | +3.6% (−7.4, +16.4) |

**Honest headline:** on the **combined** split CV+ML is **within noise of
constant-velocity at every lead — every CI includes 0**. On the **iceberg** split
(same berg-disjoint holdout, all years) CV+ML **does beat CV at leads 2/3/5/7 d**
with CIs excluding 0 (e.g. +12.7% @7d, CI +8.0…+17.6), and the **ablation** shows
the gain is carried by own-velocity + physics-displacement + season features (SIC
and size add ~nothing). So the residual helps at longer lead on unseen bergs, but
adding the later-year temporal shift (combined) widens the CIs across zero. Reported
plainly rather than claiming a headline win.

### Uncertainty — conformal coverage (recalibrated, before → after)

Naive split-conformal calibrated on the earlier-year train-carved bergs **under-covers**
on the later-year test bergs (non-exchangeable + only **18** combined-test bergs):
@50→0.40–0.43, @80→0.72–0.76, @90→0.86–0.87. Fixed with **berg-disjoint 6-fold
cross-conformal** (each test berg scored against radii from the other folds' bergs;
deployed radius = mean of fold radii), which restores near-nominal coverage:
**@50→0.50–0.51, @80→0.80–0.81, @90→0.90** (mean radius 50%→10.0 km, 80%→20.8 km,
90%→30.6 km). Both are reported in `reports/m3_ml_residual.md`. The `IcebergForecast`
contract carries a per-lead isotropic σ (cross-conformal radius@68.3%); along/cross
ellipse is future work.

**Leakage discipline verified by tests** (`ps59/tests/test_dataset_splits.py`):
inclusion of a `(berg,t0,lead)` sample uses only fixes at/before t0 (mutating
post-t0 fixes cannot change it); threshold+window chosen on train only. Causal-
inclusion sensitivity sweep ({0.5,1,2} km/day × {3,5,7} d) is a section in the M3
report and moves the kept-sample count smoothly (no cliff at the default).

## M4 — Explainable navigation risk map ✅

A time-indexed, gridded risk field (EPSG:4326, 0.25°, 121×1440) built from **three
traceable hazard layers** combined by a **transparent YAML-weighted sum** (no
black-box fusion). Every cell's risk is reconstructable via `RiskMap.explain(lat,
lon)`; each cell also stores its **dominant** layer and a **provenance-aware
confidence**. Regenerate with `make risk` → `artifacts/risk/` +
`reports/m4_risk.md` (nothing hand-entered).

**Hazard layers** (`ps59/risk/layers.py`), weights in `config/risk.yaml`:
1. **iceberg_encounter** (0.60) — per-cell probability ≥1 forecast berg is within
   the 10 km keep-clear radius, via **seeded Monte-Carlo** (n=400, seed 59) of the
   CV+ML forecast blob spread by the **cross-conformal isotropic σ per lead**
   (1d→3.8, 2d→7.7, 3d→11.5, 5d→20.2, 7d→28.6 km). Combined across bergs as
   P = 1 − Π(1 − p_berg). Order-independent + deterministic (per-berg seed).
2. **sea_ice** (0.25) — explicit piecewise-linear hazard of SIC (0 below 0.15,
   ramping to 1 at 0.80). **SIT is all-NaN → unused**, and the layer says so.
3. **static** (0.15) — land/ice-shelf = 1 (impassable); shallow-water grounding
   ramps 1 at ≤200 m depth to 0 at ≥1000 m, from BEDMAP3 bathymetry.

**Combination:** `total = clip(Σ_k w_k · layer_k, 0, 1)`. Confidence down-weights
climatology-forced (encounter) and clamped (lead-7 SIC) inputs.

**Leakage discipline (identical to M3):** CV+ML is fit on the **berg-disjoint
train** bergs only (chosen `gbm`, grouped-CV median 6.93 km — the M3 iceberg-split
model). The map is built from the **held-out test bergs' out-of-sample forecasts**
at t0 = 2020-07-01; the hindcast scores **only those held-out bergs**. The single
cached State week is in a **train year** (2020-07), so the hold-out is berg-disjoint
but **not** also later-year — stated plainly. Exact-t0 had <5 bergs so the eval
window widened to **t0 ± 1 day** (6 held-out bergs), noted in the report.

### Hindcast — matched AUC (truth cell vs 20 latitude-matched ocean controls)

| lead | n pts | n bergs | matched AUC | 95% berg-bootstrap CI | risk@truth | risk@control |
| --- | --- | --- | --- | --- | --- | --- |
| 1 d | 11 | 5 | 0.909 | [0.838, 1.000] | 0.580 | 0.190 |
| 2 d | 11 | 5 | 0.995 | [0.988, 1.000] | 0.498 | 0.200 |
| 3 d | 11 | 5 | 1.000 | [1.000, 1.000] | 0.405 | 0.205 |
| 5 d | 11 | 5 | 0.859 | [0.738, 0.979] | 0.292 | 0.204 |
| 7 d | 11 | 5 | 0.791 | [0.659, 0.957] | 0.243 | 0.202 |
| **all** | 55 | 5 | **0.911** | **[0.847, 0.986]** | 0.404 | 0.200 |

**What works:** the map concentrates risk where the held-out bergs truly are — the
pooled AUC CI lies well above 0.5, truth-cell risk falls toward the background as
lead grows (encounter blob spreads with σ), and `explain()` reconstructs the total
exactly. **What this is NOT:** because the map is built from the same bergs'
forecasts, the AUC measures the **forecast + calibrated-uncertainty rasterization
jointly** — it is **not** a claim that the map predicts *unseen* bergs' positions
from scratch (that needs a berg-density climatology; see `FUTURE_WORK.md`). Reported
this way in `reports/m4_risk.md` rather than as a standalone predictive win.
**Caveats:** only 5 on-grid held-out bergs / 55 points at one t0 in one train year;
lead 0 is the operational known-position map and is not hindcast-scored (it would be
circular). Tests (`ps59/tests/test_risk.py`, 8) cover layer functions, seeded
determinism, clipped weighted-sum + dominant + confidence, `explain()`
reconstruction, and contract validity. Full suite: **86 passed**.

### M4 hardening — multi-origin, later-year hold-out, fair comparators

`make harden` (= `python -m ps59.risk.harden` → `artifacts/risk/harden.json`, then
regenerates the hardening section of `reports/m4_risk.md`) re-runs the identical
leakage-free scoring over **40 evenly sub-sampled origins per era** (not one t0),
with **real daily NSIDC SIC per (origin, lead)** so lead 7 is no longer clamped, and
reports two eras as separate rows:

- **earlier_2020_2021** — berg-disjoint hold-out (iceberg split), **NOT** later-year;
  40 origins, 20/36 test bergs on-grid, 933 points.
- **later_2022_2023** — berg-disjoint **AND** later-year (combined split), model
  trained on earlier-year berg-disjoint train only; 40 origins, 13/18 test bergs
  on-grid, 1192 points. **The final claim leans only on this row.**

Two **fair comparator** risk maps are scored identically (same AUC, same berg-level
bootstrap CIs): (1) **persistence-risk** — encounter layer from each berg's
last-known position (blob spread only, no forecast drift); (2) **berg-density
climatology** — smoothed historical train-berg occupancy per austral season (never
sees a test berg). Two harder metrics accompany matched-AUC: **rank-percentile**
(vs the whole latitude band, ~thousands of cells) and **top-k% area-capture** (k =
5%, 10%). Leads with < 5 scored bergs are marked *insufficient*.

#### Pooled matched-AUC (95% berg-bootstrap CI) — the honest headline

| era | CV+ML | persistence-risk | berg-density clim | n bergs / points |
| --- | --- | --- | --- | --- |
| earlier_2020_2021 | **0.900** [0.863, 0.938] | 0.865 [0.797, 0.923] | 0.842 [0.776, 0.904] | 20 / 933 |
| **later_2022_2023** | **0.851** [0.810, 0.891] | 0.823 [0.765, 0.876] | 0.720 [0.655, 0.797] | 13 / 1192 |

**What works (stated only as strongly as the later-year row supports):** on the
harder **berg-disjoint AND later-year** hold-out the CV+ML risk map **beats the
berg-density climatology** (pooled AUC 0.851 vs 0.720, CIs disjoint) and does so by a
wide margin at short lead (1 d: 0.956 vs 0.714; beats density at leads 1/2/3 d). Its
pooled AUC CI lies well above 0.5 across **40 origins and 13 bergs** — far more
evidence than the original single-origin, 5-berg result. **What doesn't:** CV+ML is
**within noise of the persistence-risk baseline** at every lead on matched-AUC and
rank-percentile (point estimates consistently higher, e.g. 0.851 vs 0.823 pooled, but
every CI overlaps) — persistence-risk is strong because at short lead the forecast is
close to the last-known position. On the strict **top-5%/10% area-capture** metric
CV+ML's edge over persistence is real at leads 1–3 d but **both fall below density
climatology at leads 5–7 d** (later era top-5%: CV+ML 0.19–0.24 vs density 0.32–0.34),
because the calibrated uncertainty blob (σ ≈ 20–31 km ≈ one 0.25° cell) spreads too
far to keep truth in the flagged top-5%. Reported plainly, not rounded up. New
tests (`test_risk.py`, +5 = **13**) cover `rank_percentile`, `topk_capture`,
`band_ocean_values`, seeded `berg_bootstrap_ci`, and density normalisation.

## M5 — Uncertainty-aware route planner ✅

Plans routes across a **risk-weighted, 16-connected geodesic grid graph** on the
canonical EPSG:4326 0.25° grid, trading travel-time against the M4 modelled risk,
and evaluates the benefit on **seeded Monte-Carlo iceberg worlds**. Regenerate with
`make route` → `artifacts/route/` + `reports/m5_route.md` (nothing hand-entered).

**Graph** (`ps59/route/graph.py`): land / ice-shelf / NaN-static cells are
impassable; **16-connectivity** = 8 king + 8 knight moves (halves the angular
discretisation error of pure 8-connectivity — unit-tested that a diagonal path
length tracks the WGS84 geodesic within ~5%). Every edge weight is a geodesic km.
**Longitude wraps at ±180 only on a full-360° grid** (the canonical 1440-cell
grid); a regional/synthetic grid does **not** wrap, so the two lon edges are never
falsely adjacent.

**Time-dependent risk** (`risk_field.py`): the ship's position at its ETA selects /
linearly interpolates the M4 lead-indexed maps (0,1,2,3,5,7 d); beyond 7 d holds the
last map and flags `extrapolated`. NaN risk → `nan_risk` (elevated, never safe).

**Speed model — stated ASSUMPTION** (`speed.py`, `config/route.yaml`): PS59 has no
measured speed-in-ice curve, so a single piecewise-linear speed(SIC) model is
*assumed and labelled*. **Two named vessel classes** are provided (each an
ASSUMPTION, selectable per scenario via `vessel_class:`): **PC5** (default —
full 25.9 km/h below SIC 0.15 → 3.7 km/h at SIC 0.80; **SIC ≥ 0.90 hard-avoid**)
and **~PC3 icebreaker** (29.6 km/h → 5.6 km/h at SIC 0.95; **SIC ≥ 0.99
hard-avoid** — forces heavier pack). Unknown (NaN) SIC → v_min (cautious), never
open water. Offering a second class is decision support, not a claim: a leg a PC5
must refuse can be feasible for an ice-class hull, while solid SIC ≈ 1.0 winter
pack is impassable even for the icebreaker.

**Planners** (`planner.py`): time-dependent **A\*** with an admissible geodesic
heuristic (FIFO time-dependence approximation, documented in LIMITATIONS). Three
planners share one graph — **shortest-distance**, **fastest** (SIC-speed), and the
**risk-aware recommended** route: edge cost = travel-time + **λ·risk-exposure**, cells
hard-avoided if time-dependent total risk > cap (0.85) or SIC ≥ hard-avoid. A\* ==
Dijkstra optimality unit-tested. λ swept over `[0,0.5,1,2,4,8]` → Pareto front.

**Recommended-λ rule (fixed a priori):** smallest λ giving ≥ 25% risk-exposure
reduction at ≤ 25% distance overhead vs shortest; else the Pareto knee. Never chosen
by hindsight.

**Uncertainty-aware evaluation** (`evaluate.py`): 500 **seeded** iceberg worlds
(seed 59); each berg sampled from its calibrated Gaussian blob. Shortest and
recommended are scored on the **same** worlds (paired), a berg counted as encountered
if any waypoint is within 10 km at the lead matching the ship's ETA there.
Encounter-probability reduction carries a bootstrap 95% CI (1000 resamples) — the
**time-independent, non-circular safety metric**.

### Scenario benefit (four scenarios fixed a priori, endpoints not tuned)

Headline metrics are **time-independent** (they do not reward a route merely for
spending less time in transit), shown *shortest → recommended* with the **added
time and distance beside every benefit**. The dwell-time-weighted risk-hours
objective is demoted to a secondary column with its confound caveat.

| scenario | vessel | feasible | MC P(≥1 enc) sh→rec | Δenc-prob [95% CI] | meanR sh→rec | +time / +dist |
| --- | --- | --- | --- | --- | --- | --- |
| `iceberg_in_path` | PC5 | yes | 0.260 → 0.000 | **+0.260 [+0.222,+0.298]** | 0.162 → 0.070 | −45 h / +80 km (+10%) |
| `dense_sea_ice` | PC5 | **no** | — | — | — | walled out (SIC ≥ 0.90) |
| `clear_passage` | PC5 | yes | 0.000 → 0.000 | +0.000 [0,0] | 0.018 → 0.018 | +0 h / +0 km |
| `dense_sea_ice_icebreaker` | ~PC3 | yes | 0.000 → 0.000 | +0.000 [0,0] | 0.218 → 0.123 | −17 h / +21 km (+3%) |

Secondary (planner objective): risk-hr ↓ = `iceberg_in_path` +83%, `clear_passage`
+30%, `dense_sea_ice_icebreaker` +27%; risk-exp/100 km falls in all three. Risk-hr
confounds "less time in transit" with "avoids hazard" and is **not** the headline.

**What works:** `iceberg_in_path` is a **real, statistically-supported win** — the
recommended detour drops modelled berg-encounter probability 0.26 → 0 on 500 shared
worlds (CI excludes 0) while *also* arriving 45 h sooner (it skips slow pack).
`dense_sea_ice_icebreaker` shows **vessel-class decision support**: on a marginal-ice
leg (input SIC peaks ~0.98, chosen a priori) the **PC5 is walled out entirely** (no
feasible route) while the ~PC3 icebreaker completes it, cutting mean per-cell risk
0.218 → 0.123 — infeasibility for the PC5 is itself the output. **Honest caveats
reported plainly:**
- `dense_sea_ice` (PC5) is **genuinely infeasible** — the mid-Weddell July corridor
  sits in SIC ≈ 0.93–1.0 (~70% of cells ≥ 0.99), impassable even for the icebreaker,
  so we do **not** re-run those endpoints under the icebreaker to manufacture a win.
- `dense_sea_ice_icebreaker`'s benefit is a **sea-ice-risk** reduction, **not** an
  iceberg-encounter one (Δenc-prob = 0: no forecast bergs lie on that leg) — shown
  plainly in the meanR vs Δenc columns.
- `clear_passage` shows a **30% relative risk-hr cut on negligible absolute risk**
  (0.33 → 0.23 risk-hr) but **zero real encounter benefit** (MC 0.0 [0,0]) — the
  honest small/zero-benefit case, included on purpose.
- The **risk-hr metric confounds** "less time in transit" with "avoids high-risk
  cells"; the report leads on the time-independent MC encounter metric + meanR/maxR.
- `iceberg_in_path`'s recommended λ = 0 (ties the fastest route) — λ never had to
  engage the risk term to clear the 25% rule there; the Pareto table shows λ > 0
  buys further reduction. Flagged, not hidden.
- The Weddell/Atlantic legs are **illustrative** operational corridors, not logged
  real voyages (stated in the report).

**Failure modes** (handled + unit-tested): start-on-land, destination-in-hazard,
no-feasible-route (2-row land wall defeats knight jumps), and NaN cells treated as
**elevated risk, not safe**.

**Scope caveat:** the 0.25° ≈ 28 km grid is **too coarse to certify a ship track** —
these are strategic, corridor-scale decisions, not navigation-certified routes (see
LIMITATIONS). **Outputs:** GeoJSON in EPSG:4326 **and** EPSG:3031 (polar
stereographic) per planner variant, `pareto_<id>.csv`, `run.json`,
`route_recs.json` (validated `RouteRecommendation` contracts), `eval_worlds.json`.
New tests (`ps59/tests/test_route.py`, **+20**) cover the graph, speed model,
**vessel-class selection/fallback**, time-dependent risk, A\*-optimality, three
planners, the Pareto rule, seeded MC determinism, data-generated explanation, and
the contract. **Full suite: 111 passed** (91 prior + 20 route).

## M6 — FastAPI backend + custom offline front end ✅

A **self-contained, air-gapped decision-support UI** over the cached model outputs.
No dashboard framework (no Streamlit/Gradio/Dash/Panel/NiceGUI — none, not even in
`pyproject.toml`): a hand-written FastAPI backend + plain HTML/JS front end with
**every asset vendored**. Run with `make demo` (= `python -m ps59.demo --offline`).

**Compact offline bundle** (`ps59/demo/build_bundle.py` → `demo_bundle/`,
gitignored/regenerable): grids quantised to **uint8** (0..1 → 0..254, NaN → 255
sentinel; dominant-layer index +1 with 0="none") and **downsampled stride 2**
(1440 → 720 lon display), base64-packed into **13 JSON files** (7 top-level incl.
`manifest.json` + 6 per-lead risk grids). **Total 1.57 MB**
(target < 50 MB). Build fails if it exceeds 50 MB. Everything the UI shows is
decoded from these **real cached outputs** — no hand-entered demo values.

**Backend** (`ps59/api/app.py`, `bundle.py`): `create_app()` serves contract-shaped
JSON/GeoJSON — `/health`, `/provenance`, `/scenarios`, `/scenarios/{id}`,
`/state/layers`, `/coastline`, `/risk/{lead}`, `/forecasts[?lead=]`, `/routes/{id}`,
`/metrics/{id}`, `/explain/{id}` — plus the static front end. It **reads only the
cached bundle into RAM** (`@lru_cache`), never touches `data/`, never trains or
fetches at request time, and **binds `127.0.0.1` only** (the demo entrypoint refuses
a non-loopback host). Missing bundle → **HTTP 503** with a build hint, not a crash;
unknown scenario/lead → **404**. Headline metrics are the M5 **time-independent**
ones (MC P(≥1 encounter), expected encounters, mean/max cell risk, added
time/distance); risk-hours stays a caveated secondary block.

**Front end** (`ps59/api/web/`, all vendored): a single `<canvas>` polar map via a
**directly-implemented EPSG:3031** transform (`proj3031.js` — closed-form WGS84 polar
stereographic, true-scale 71°S). *Why polar stereographic, and why hand-rolled:* the
AOI encircles the pole (Mercator would tear/blow up the scale), and implementing the
one projection every layer shares avoids vendoring a map library — keeping the demo
**offline and the bundle tiny**. Features: locally-rendered coastline/land/ice-shelf,
layer toggles (SIC / risk / confidence / bergs-with-σ-rings / routes), a **forecast
time slider** over leads 0/1/2/3/5/7 d, a scenario selector (**infeasible → clear
message, not an error**), a **"Why this route"** panel + headline/secondary metrics
tables, provenance/seed/t0/model **badges**, the persistent footer *"strategic advice
on a 0.25° grid, not certified navigation"*, and loading/empty/error states. Verified
**usable at 1280×720 with no scrolling** (document height == viewport height).

**Offline guarantee, enforced by a test:** `test_no_external_urls.py` scans every
shipped `.html/.js/.css/.json/.svg` and **fails** if any references a non-localhost
`http(s)` origin (with positive/negative regex guards). No CDN, online tiles, or web
fonts — the OS system font stack only.

**Measured cold start** (`--no-serve` timing): bundle build **3.0 s**, server ready
**3.6 s cold / 0.6 s cached** — both well under the 30 s target.

**Verification (live, in-browser):** all four scenarios exercised — `iceberg_in_path`
renders risk + bergs + shortest/recommended routes; `dense_sea_ice` (PC5) shows the
infeasible overlay message (not an error); `dense_sea_ice_icebreaker` becomes
feasible; the lead slider redraws bergs/σ across 0→7 d. Fallback screenshots saved to
`docs/demo_screens/`; a 3–5 min walkthrough + Q&A in `docs/DEMO_SCRIPT.md`.

New tests: `ps59/tests/test_api.py` (**14** — every endpoint, its contract shape, its
error path, and the missing-bundle 503, over a freshly-built bundle via `TestClient`,
no sockets) and `ps59/tests/test_no_external_urls.py` (**2**). **Full suite: 127
passed** (111 prior + 16 M6), 2 benign library warnings.
