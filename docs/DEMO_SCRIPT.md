# PS59 — Offline Demo Script (3–5 min walkthrough + Q&A)

**Audience:** SIH panel. **Duration:** 3–5 min live + Q&A.
**Setup:** one terminal, one browser. **No network required** — the demo runs
air-gapped from a cached bundle.

**Timing tally (walkthrough = ~4.5 min):** §1 frame 30 s · §2 layers 60 s ·
§3 uncertainty 30 s · §4 route 60 s · §5 honesty 45 s · §6 close 15 s = **4:00**,
plus ~30 s slack. Q&A is untimed and comes after.

Persistent footer, always on screen: *"Strategic advice on a 0.25° grid, not
certified navigation."* Say this out loud once; it frames every claim.

---

## 0. Before the room (30 s, done in advance)

```bash
make demo
```

This builds the compact bundle from cached artifacts if absent (**~3.6 s cold /
~0.6 s cached**, both well under the 30 s target), starts the FastAPI server on
`127.0.0.1:8059`, and opens the browser. If the projector has no browser, fall
back to `docs/demo_screens/*.jpg`.

> If asked "is it really offline?": the suite has a test
> (`test_no_external_urls.py`) that **fails** if any shipped asset references a
> non-localhost URL. No CDN, no online tiles, no web fonts — all vendored.

---

## 1. Frame the problem (30 s)

> "Ships in the Southern Ocean face two moving hazards: **drifting icebergs** and
> **sea ice**. PS59 turns real BYU iceberg tracks and NSIDC sea-ice data into a
> **navigation risk map** and a **route recommendation** — with **honest
> uncertainty**, offline, on a laptop."

Point at the map: south-polar view (EPSG:3031), Antarctica centred, coastline and
ice-shelf rendered locally. **Why polar stereographic:** the operating area rings
the pole; a Mercator map would tear it apart and explode the scale. One shared
projection (`proj3031.js`) drives every layer — no map library, keeps the demo
tiny and offline.

---

## 2. The layers are traceable, not a black box (60 s)

Toggle layers one at a time (left sidebar):

- **Sea-ice concentration** — from NSIDC daily CDR.
- **Navigation risk** — the M4 field: a **transparent YAML-weighted sum** of three
  layers (iceberg-encounter 0.60, sea-ice 0.25, static/land+bathymetry 0.15). Every
  cell is reconstructable; nothing is fused by a black box.
- **Confidence** — down-weights climatology-forced and clamped inputs, so the map
  never dresses a weak input as a strong one.
- **Icebergs (± 1σ)** — CV+ML forecast positions with the **calibrated
  cross-conformal uncertainty ring**.

> "Risk here is *earned* from named layers with fixed weights — a judge can audit
> any cell."

---

## 3. Uncertainty grows with lead — show it (30 s)

Drag the **forecast time slider**: +0 → +1 → +2 → +3 → +5 → +7 days. As lead
grows, the iceberg **σ-rings expand** and the encounter risk spreads. This is the
calibrated uncertainty (coverage restored to near-nominal via berg-disjoint
cross-conformal), not a cosmetic halo.

> "We predict to **7 days** and no further — daily fixes and forcing quality don't
> support longer, so we don't claim it."

---

## 4. The route recommendation + why (60 s)

Default scenario **`iceberg_in_path`** (PC5 vessel). Two routes drawn:

- **shortest** (blue) — distance-optimal, ignores hazard.
- **recommended** (green) — risk-aware A\* (travel-time + λ·risk-exposure).

Read the **"Why this route"** panel and the **metrics table** (headline row):

- **P(≥1 iceberg encounter): 0.26 → 0.00** — a Monte-Carlo, **time-independent**
  safety metric over **500 seeded iceberg worlds**, with a bootstrap 95% CI that
  **excludes zero** ([+0.222, +0.298]). This is a *real, statistically-supported*
  win.
- **Added time / distance shown beside the benefit:** here the recommended route
  actually arrives **45 h sooner** (it skips slow pack) for **+80 km (+10%)**.

> "The headline is the encounter probability, not risk-hours. Risk-hours confounds
> 'avoids hazard' with 'spends less time in transit', so we **demote it to a
> secondary column** with the caveat visible."

---

## 5. Honesty under pressure — the infeasible & vessel-class cases (45 s)

Switch scenario to **`dense_sea_ice`** (PC5):

> The map greys out with a **clear message, not an error**: *"Scenario infeasible —
> no feasible recommended route (all corridors blocked by land/ice or above the
> risk cap)."* The mid-Weddell July corridor is SIC ≈ 0.93–1.0 — impassable for a
> PC5. **We report infeasibility as an output; we don't fake a route.**

Switch to **`dense_sea_ice_icebreaker`** (~PC3 icebreaker, chosen a priori):

> Same marginal-ice geometry, **feasible** for an ice-class hull — mean per-cell
> risk 0.218 → 0.123. This is **vessel-class decision support**. Note its
> iceberg-encounter benefit is **0** (no forecast bergs on that leg) — shown
> plainly, not spun as an avoidance win.

---

## 6. Close (15 s)

> "Every number on screen comes from **cached real model outputs** — nothing is
> hand-entered. It runs **offline in seconds**. And it's honest about its limits:
> a **0.25° ≈ 28 km strategic grid, not a certified navigation track**."

---

## Q&A — likely questions and honest answers

**Q. Is any of this hard-coded / demo-only data?**
No. The UI reads a bundle built by `python -m ps59.demo.build_bundle` **from the
cached model artifacts** (`artifacts/`). Grids are quantised to uint8 and
downsampled (stride 2) purely for transport size (**1.57 MB**); values are the real
outputs. There are no hand-entered numbers — a rule we enforced across the project.

**Q. Does the model actually beat baselines?**
Depends which, and we say so. On the hardened, **berg-disjoint AND later-year**
hindcast (40 origins, 13 bergs, 1192 pts), the CV+ML risk map's matched-AUC
**0.851 [0.810, 0.891]** beats the **berg-density climatology** (0.720, disjoint
CI) but **ties the persistence baseline** (0.823, overlapping CI). We do **not**
claim it beats persistence. At leads 5–7 d the top-5% flagged area is too diffuse
(σ ≈ one grid cell) and *both* fall below density climatology — reported, not
hidden.

**Q. Why constant-velocity + ML residual, not a physics model?**
Wind isn't available as a grid and currents are a single-day climatology, so a
forced physics model can't beat the berg's own recent motion. CV is the strong
base; the ML residual adds signal at longer lead on unseen bergs. All fit on
train-only, scored once. (M2/M3 reports.)

**Q. Can I trust the route for real navigation?**
No — and we lead with that. 0.25° ≈ 28 km can't resolve leads in the pack or
growlers. These are **strategic, corridor-scale** decisions. The speed-in-ice curve
is a **labelled ASSUMPTION** (two vessel classes), not a measurement.

**Q. How is uncertainty calibrated?**
Berg-disjoint 6-fold **cross-conformal** radii per lead; naive split-conformal
under-covered on later-year bergs, so we switched and restored near-nominal coverage
(@50→0.51, @80→0.80, @90→0.90). Both before/after are in the M3 report.

**Q. Offline — really?**
Yes. Binds `127.0.0.1` only, never trains or fetches at request time, all web assets
vendored. `test_no_external_urls.py` fails the build if any external URL appears.

**Q. How long to start from a clean tree?**
Bundle builds in ~3 s from cached artifacts, server ready in **~3.6 s cold /
~0.6 s cached** — measured, both under the 30 s target.

**Q. (Hard) Why does CV+ML only *tie* persistence-risk on AUC, when it clearly beats
the density climatology?**
Because persistence-risk is a *strong* baseline, not a weak one: it rasterises each
berg's **last-known position** and spreads it by the *same* calibrated σ per lead. At
short lead the true berg is still close to where it was, so "sit on the last fix" is
almost as good as forecasting the drift — the two maps overlap heavily, and their
berg-bootstrapped CIs overlap at every lead (pooled 0.851 vs 0.823). Density
climatology, by contrast, is season-average occupancy that never sees the actual berg,
so it *is* clearly beaten (0.720, disjoint CI). We report CV+ML's point estimate as
consistently higher than persistence but **decline to call it a win**, because the CIs
say we can't distinguish them on this metric with 13 held-out bergs.

**Q. (Hard) Why do your top-5% area-capture numbers get *worse than* density
climatology at long lead (5–7 d)?**
Top-5% capture asks: is the truth cell inside the riskiest **5% of the whole latitude
band's ocean area**? Our encounter blob is spread by the calibrated cross-conformal σ,
which at 5–7 d is **≈ 20–31 km ≈ one full 0.25° grid cell**. That honest uncertainty
smears a single berg's probability mass across many cells, so the *peak* risk per cell
drops and the truth cell often sits just outside the top-5% cut — later-era top-5%
falls to ~0.19–0.24 for both CV+ML and persistence, below density's flat ~0.32–0.34.
Density wins here precisely because it is diffuse *everywhere* and never has to
concentrate. The fix is a berg-density prior blended with the forecast (FUTURE_WORK);
we show the number rather than hide a metric where a simpler comparator wins.

---

## Fallback screenshots (`docs/demo_screens/`)

| File | Shows |
|---|---|
| `01_iceberg_in_path.jpg` | Default scenario: risk map + bergs + shortest/recommended routes (+3 d) |
| `02_dense_sea_ice_infeasible.jpg` | PC5 infeasible → clear message overlay (not an error) |
| `03_dense_sea_ice_icebreaker.jpg` | Same geometry, ~PC3 icebreaker → feasible route |
| `04_iceberg_lead7_uncertainty.jpg` | +7 d: expanded iceberg σ-rings / diffuse encounter risk |
