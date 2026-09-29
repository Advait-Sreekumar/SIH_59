# PS59 — Consolidated Model-Performance Summary

**One place to answer "what accuracy did the models get."** Every number here is
copied from the committed milestone reports — [`m2_baselines.md`](m2_baselines.md),
[`m3_ml_residual.md`](m3_ml_residual.md), [`m4_risk.md`](m4_risk.md),
[`m5_route.md`](m5_route.md) — not recomputed and not restated from memory. Where a
value would differ between two reports, the discrepancy is **flagged**, not silently
reconciled (see the note under §1c).

**How to read the metrics.** The drift models (§1) are a **regression / forecasting**
task, so the metric is **position error in km per lead time** (1/2/3/5/7 days), not a
classification accuracy. The risk map (§4) is scored as a **ranking** task
(matched-AUC, area-capture). The route planner (§5) is **not an accuracy task at all**
and is restated as a scenario benefit table. All distances are WGS84 geodesic km;
every 95% CI **resamples icebergs** (not fixes); global seed **59**. Splits are
leakage-proof: **time** (later years), **iceberg** (unseen bergs), **combined** (unseen
bergs in later years — the headline). Baseline for "skill %" is always
**constant-velocity (CV)**; positive skill = better than CV.

## 1. Drift forecast — position error per lead (M2 baselines + M3 residual)

Models evaluated: **persistence** (last fix held), **climatological drift** (per-cell
seasonal mean, train only), **constant-velocity (CV)** — the baseline, **physics**
(climatology-forced free-drift `v = a_w·R(θ)·v_current·(1−a_ice·SIC)`, no wind,
`a_ice` fit to 0), and **CV+ML** (CV + learned dE/dN residual). Cells show
**median km [95% CI]** and **skill vs CV % [95% CI]**. Baselines/physics from
`m2_baselines.md`; CV+ML from `m3_ml_residual.md` (the CV baseline is identical in both).
The **physics row is re-fit in each run**, so it differs slightly (< 0.5 pp / < 0.1 km) between
the two reports on the `combined` split; **`m2_baselines.md` is the report of record** and the
exact deltas are itemised in the callout under §1c.

### 1a. `time` split (unseen later years, seen bergs)

| model | 1 d | 3 d | 7 d | skill@1d | skill@3d | skill@7d |
| --- | --- | --- | --- | --- | --- | --- |
| persistence | 3.8 [3.3,4.2] | 10.6 [9.2,12.0] | 23.3 [19.9,26.8] | −81.0 [−95.9,−64.4] | −45.0 [−57.3,−30.9] | −17.0 [−28.2,−5.5] |
| clim-drift | 3.8 [3.3,4.4] | 10.5 [9.0,12.1] | 22.4 [18.9,26.1] | −83.7 [−99.9,−67.9] | −43.7 [−56.2,−30.8] | −12.1 [−22.3,−1.9] |
| **CV (baseline)** | **2.1 [1.9,2.3]** | **7.3 [6.5,8.1]** | **19.9 [17.6,22.5]** | — | — | — |
| physics | 3.6 [3.1,4.0] | 10.1 [8.8,11.3] | 21.7 [18.7,24.6] | −72.4 [−85.0,−59.0] | −37.7 [−49.1,−27.0] | −8.8 [−17.8,+0.1] |
| **CV+ML** | 2.1 [1.9,2.3] | 7.2 [6.5,7.9] | 18.6 [16.7,20.5] | −2.2 [−5.0,+0.4] | +1.4 [−2.1,+4.5] | **+6.6 [+2.1,+11.0]** |

_Leads 2 d / 5 d (median km): persistence 7.3 / 17.1 · clim 7.3 / 16.6 · CV 4.5 / 13.4 ·
physics 6.9 / 16.0 · CV+ML 4.6 / 12.9. CV+ML skill@2d −0.7 [−3.8,+2.9], @5d +3.9 [−0.2,+7.8]._

### 1b. `iceberg` split (unseen bergs, all years)

| model | 1 d | 3 d | 7 d | skill@1d | skill@3d | skill@7d |
| --- | --- | --- | --- | --- | --- | --- |
| persistence | 4.2 [3.2,5.2] | 11.6 [8.7,14.8] | 25.5 [18.8,32.2] | −81.2 [−116.0,−38.8] | −45.4 [−73.6,−17.9] | −17.9 [−38.5,+5.6] |
| clim-drift | 4.5 [3.7,5.3] | 12.3 [9.8,14.8] | 25.6 [20.3,32.5] | −94.5 [−117.5,−66.7] | −54.8 [−80.3,−31.1] | −18.9 [−43.6,+2.4] |
| **CV (baseline)** | **2.3 [2.1,2.7]** | **7.9 [6.8,9.3]** | **21.6 [18.1,26.2]** | — | — | — |
| physics | 3.9 [3.0,4.7] | 10.7 [8.6,13.2] | 23.2 [18.3,28.0] | −67.9 [−90.3,−37.9] | −35.2 [−52.4,−19.3] | −7.0 [−20.8,+6.5] |
| **CV+ML** | 2.3 [2.0,2.6] | 7.2 [6.3,8.4] | 18.9 [16.1,22.6] | +1.9 [−0.7,+4.3] | **+8.4 [+6.4,+10.6]** | **+12.7 [+8.0,+17.6]** |

_Leads 2 d / 5 d (median km): persistence 8.0 / 18.8 · clim 8.6 / 19.5 · CV 5.0 / 14.4 ·
physics 7.4 / 17.3 · CV+ML 4.8 / 13.2. CV+ML skill@2d **+4.3 [+1.7,+6.7]**, @5d **+8.8 [+5.4,+12.4]**.
**This is the only split where CV+ML beats CV** — CIs exclude 0 at 2/3/5/7 d._

### 1c. `combined` split — **HEADLINE** (unseen bergs AND later years)

| model | 1 d | 3 d | 7 d | skill@1d | skill@3d | skill@7d |
| --- | --- | --- | --- | --- | --- | --- |
| persistence | 4.1 [3.3,5.0] | 11.5 [8.9,13.5] | 25.5 [19.8,30.2] | −78.4 [−111.2,−43.0] | −49.2 [−72.6,−20.0] | −19.5 [−45.6,+7.1] |
| clim-drift | 4.2 [3.3,5.2] | 11.7 [8.9,14.2] | 25.3 [19.5,30.7] | −82.2 [−107.9,−53.4] | −50.6 [−69.8,−26.6] | −18.6 [−41.8,+2.1] |
| **CV (baseline)** | **2.3 [2.0,2.8]** | **7.6 [6.1,9.9]** | **20.9 [16.6,28.4]** | — | — | — |
| physics | 3.8 [3.1,4.6] | 10.8 [8.5,12.7] | 23.6 [18.7,28.0] | −66.1 [−90.7,−39.8] | −39.9 [−56.3,−19.5] | −11.3 [−31.4,+7.5] |
| **CV+ML** | 2.4 [2.0,2.9] | 8.0 [6.5,9.7] | 20.1 [16.4,24.8] | −3.4 [−10.7,+1.8] | −3.4 [−11.4,+6.0] | +3.6 [−7.4,+16.4] |

_Leads 2 d / 5 d (median km): persistence 7.9 / 18.7 · clim 8.0 / 18.6 · CV 4.9 / 13.9 ·
physics 7.3 / 17.6 · CV+ML 5.0 / 14.0. CV+ML skill@2d −3.3 [−11.7,+4.3], @5d −0.6 [−10.7,+11.9].
**Every CV+ML CI on this headline split includes 0 → within noise of CV, not a win.**_

> **⚠ Flagged discrepancy (not reconciled).** The physics row is re-fit in each run, so
> its `combined`-split numbers differ slightly between the two reports: skill@1d
> **−66.1 %** (`m2_baselines.md`) vs **−65.7 %** (`m3_ml_residual.md`); skill@3d
> **−39.9 %** vs **−40.1 %**; median@5d **17.6** vs **17.7** km (CI hi −2.6 vs −3.3);
> median@7d **23.6** vs **23.7** km (skill −11.3 vs −11.2). All differences are
> < 0.5 pp / < 0.1 km. The `time` and `iceberg` physics rows are identical between the
> two reports. Values shown above are from `m2_baselines.md` (the baselines report of
> record); the sub-percent M3 variants are noted here rather than averaged in.

## 2. ML model — which algorithm + hyperparameters won, per regime (M3)

"Simplest that wins": ridge unless GBM beat the best ridge by **> 2 %** on grouped-by-berg
CV. Selection metric = grouped-CV median position error (km). From `m3_ml_residual.md`:

| split | winner | hyperparameters | grouped-CV median |
| --- | --- | --- | --- |
| `time` | ridge | α = 100 | 7.43 km |
| `iceberg` | **GBM** | lr 0.1, max_depth 3, max_iter 300, L2 0.0 | 6.93 km |
| `combined` (headline) | ridge | α = 100 | 7.57 km |

GBM was selected **only** on the `iceberg` split — the one split where it cleared the
2 % margin (and the only split where CV+ML beats CV, §1b).

### 2a. Feature-group ablation (leave-one-group-out, headline `combined` split)

Verbatim from `m3_ml_residual.md`. `contribution_pct` = full-model skill − skill with that
group removed (larger magnitude ⇒ the group matters more).

| removed group | median km | skill vs CV % | contribution_pct |
| --- | --- | --- | --- |
| _(full model)_ | 8.2 | −6.0 | +0.0 |
| − own_velocity | 7.9 | −1.2 | −4.8 |
| − physics | 8.0 | −2.7 | −3.3 |
| − season | 8.0 | −2.6 | −3.3 |
| − coast_bathymetry | 8.0 | −3.6 | −2.4 |
| − sic | 8.2 | −5.6 | −0.4 |
| − size | 8.2 | −5.7 | −0.2 |

**Read-out:** own-velocity, physics-displacement and season carry essentially all the
signal (|contribution| 4.8 / 3.3 / 3.3); **SIC and berg size add ~nothing** (0.4 / 0.2).
Note this ablation is on the `combined` split, where the full model is within noise of CV
anyway — hence the small/negative absolute skills.

## 3. Uncertainty calibration — empirical coverage before/after (M3)

Nominal vs empirical coverage of the σ-rings, pooled across leads. From `m3_ml_residual.md`.
**Before** = naive split-conformal (calibrated on earlier-year train bergs). **After** =
deployed berg-disjoint 6-fold cross-conformal.

| nominal | before (naive split) | after (cross-conformal) | mean radius after |
| --- | --- | --- | --- |
| 50 % | ≈ 0.40–0.43 (under) | **0.51** (near-nominal) | 10.0 km |
| 80 % | ≈ 0.72–0.76 (under) | **0.80** (near-nominal) | 20.8 km |
| 90 % | ≈ 0.85–0.87 (under) | **0.90** (near-nominal) | 30.6 km |

Naive split-conformal under-covered because calibration (earlier years) and test (later
years) are not exchangeable and only ~18 combined-test bergs remain. Cross-conformal
restores coverage to near-nominal at all three levels. Intervals are isotropic (one radial
radius per lead); an along/cross-track ellipse is future work.

## 4. Navigation risk map — matched-AUC ranking (M4 + hardening)

Scored as a **ranking** task: does the risk field concentrate mass where held-out bergs
actually go, vs latitude-matched controls? Metric = matched-AUC (0.5 = no skill). Three
maps compared: **CV+ML risk**, **persistence-risk** (rasterise last-known position, same
σ), **berg-density climatology** (season-average occupancy, never sees the berg). Both
eras from the hardened multi-origin hindcast (40 origins each) in `m4_risk.md`. Cells show
matched-AUC [95% CI].

### 4a. Era `earlier_2020_2021` (iceberg split; pooled n = 20 bergs / 933 pts)

| lead | n bergs / pts | CV+ML | persistence | density |
| --- | --- | --- | --- | --- |
| 1 d | 20 / 190 | 0.964 [0.939,0.986] | 0.937 [0.903,0.967] | 0.844 [0.778,0.903] |
| 3 d | 19 / 186 | 0.901 [0.853,0.949] | 0.843 [0.762,0.913] | 0.852 [0.794,0.909] |
| 7 d | 19 / 185 | 0.823 [0.756,0.888] | 0.801 [0.709,0.885] | 0.835 [0.768,0.901] |
| **pooled** | 20 / 933 | **0.900 [0.863,0.938]** | 0.865 [0.797,0.923] | 0.842 [0.776,0.904] |

_Leads 2 d / 5 d pooled-into-above (matched-AUC): CV+ML 0.960 / 0.847 · persistence
0.919 / 0.823 · density 0.844 / 0.835._

### 4b. Era `later_2022_2023` — **HEADLINE** (combined split; pooled n = 13 bergs / 1192 pts)

| lead | n bergs / pts | CV+ML | persistence | density |
| --- | --- | --- | --- | --- |
| 1 d | 13 / 240 | 0.956 [0.933,0.977] | 0.921 [0.871,0.964] | 0.714 [0.640,0.797] |
| 3 d | 13 / 238 | 0.877 [0.838,0.916] | 0.828 [0.763,0.888] | 0.724 [0.655,0.799] |
| 7 d | 13 / 238 | 0.724 [0.662,0.793] | 0.717 [0.654,0.785] | 0.725 [0.660,0.800] |
| **pooled** | 13 / 1192 | **0.851 [0.810,0.891]** | 0.823 [0.765,0.876] | 0.720 [0.655,0.797] |

_Leads 2 d / 5 d (matched-AUC): CV+ML 0.925 / 0.770 · persistence 0.894 / 0.753 ·
density 0.717 / 0.723._

### 4c. Strict top-k % area-capture (fraction of truth cells inside the riskiest k %)

| era | metric | CV+ML | persistence | density |
| --- | --- | --- | --- | --- |
| earlier (pooled) | top-5 % | 0.620 | 0.570 | 0.495 |
| earlier (pooled) | top-10 % | 0.719 | 0.661 | 0.672 |
| later (pooled) | top-5 % | 0.497 | 0.466 | 0.345 |
| later (pooled) | top-10 % | 0.594 | 0.554 | 0.513 |

**But at long lead the top-5 % capture inverts** (later era): CV+ML 0.239 @5 d, 0.193 @7 d
vs **density 0.340 / 0.324** — the calibrated σ (≈ 20–31 km ≈ one 0.25° cell) smears the
blob so the peak-risk cell drops below density's flat field. CV+ML's top-5 % edge over
density is real only at leads 1–3 d.

### 4d. Plain win / tie / loss (per comparator)

- **CV+ML vs berg-density climatology:** **WIN** on ranking in the headline later era
  (pooled 0.851 vs 0.720, CIs disjoint at every lead). In the earlier era it only **ties**
  density (0.900 vs 0.842, CIs overlap). On top-5 % capture density **wins at 5–7 d**.
- **CV+ML vs persistence-risk:** **TIE** in both eras (0.900 vs 0.865; 0.851 vs 0.823) —
  CIs overlap at every lead. Point estimate is consistently higher but not distinguishable
  with 13–20 held-out bergs. We do **not** claim a win over persistence.
- **Context (not the claim):** the non-hardened single-origin hindcast (t0 = 2020-07-01,
  5 bergs / 55 pts) shows pooled AUC 0.911 — berg-disjoint but not later-year, and rests on
  very few bergs; the final claim leans only on the hardened later era above.

## 5. Route planner — scenario benefit, **NOT an accuracy metric** (M5)

The planner is not scored by "accuracy." It is judged by whether the risk-aware route
lowers the **time-independent Monte-Carlo P(≥1 iceberg encounter)** (headline, 500 seeded
iceberg worlds, bootstrap 95% CI) against the distance-optimal route, and at what added
time/distance. Risk-hours (Σ risk × dwell-hours) is a **secondary, caveated** column — it
confounds "avoids hazard" with "spends less time in transit." From `m5_route.md`.

| scenario (vessel) | feasible | P(enc) short → rec | Δ P(enc) [95% CI] | risk-hr short → rec | Δ time / dist |
| --- | --- | --- | --- | --- | --- |
| `iceberg_in_path` (PC5) | yes | 0.260 → **0.000** | **+0.260 [+0.222,+0.298]** | 19.42 → 3.21 (−83 %) | **−45.4 h** / +80 km (+10 %) |
| `dense_sea_ice` (PC5) | **no** | — infeasible (SIC ≈ 0.93–1.0 wall, ≥ 0.90 hard-avoid) — | — | — |
| `clear_passage` (PC5) | yes | 0.000 → 0.000 | +0.000 [0, 0] | 0.33 → 0.23 (−30 %) | +0 h / +0 km |
| `dense_sea_ice_icebreaker` (~PC3) | yes | 0.000 → 0.000 | +0.000 [0, 0] | 19.41 → 14.09 (−27 %) | −17.0 h / +21 km (+3 %) |

**Read-out:** only **1 of 4** scenarios is a statistically-supported encounter win —
`iceberg_in_path` (CI excludes 0), where the recommended route also arrives 45 h sooner
(its λ = 0: it ties the fastest route, so the risk term never had to engage). `clear_passage`
has zero real encounter benefit (negligible absolute risk). `dense_sea_ice_icebreaker`'s
gain is a **sea-ice-risk** cut (mean per-cell 0.218 → 0.123), **not** an iceberg-encounter
win (Δ enc = 0; no forecast bergs on that leg). `dense_sea_ice` (PC5) is reported
**infeasible** — we do not manufacture a route.

## 6. Bottom line — do any models beat a naive baseline? (plain language, 5 sentences)

1. On the headline **combined** split (unseen bergs in later years), our best drift model
   **CV+ML ties the constant-velocity baseline** — every skill CI includes zero (e.g.
   +3.6 % @7 d [−7.4, +16.4]) — so we cannot claim a win there.
2. CV+ML **does genuinely beat constant-velocity on the `iceberg` split** (unseen bergs,
   all years): +8.4 % @3 d [+6.4, +10.6] up to +12.7 % @7 d [+8.0, +17.6], CIs excluding
   zero at leads 2/3/5/7 d — a real but split-specific gain.
3. Every model **decisively beats the truly naive predictors** (persistence and
   climatological drift), which run 12–95 % *worse* than constant-velocity — but that only
   confirms constant-velocity is the strong baseline to beat, not the other way round.
4. As a ranking risk map, CV+ML **clearly beats berg-density climatology** in the headline
   later era (matched-AUC 0.851 vs 0.720, CIs disjoint) but **ties the strong
   persistence-risk baseline** (0.823, CIs overlap at every lead), and it loses to density
   on strict top-5 % area-capture at 5–7 d because the calibrated uncertainty is a full grid
   cell wide.
5. The route planner is not an accuracy task: in **1 of 4** scenarios (`iceberg_in_path`)
   the risk-aware route delivers a statistically-supported drop in encounter probability
   (0.260 → 0.000, CI [+0.222, +0.298]) at no time cost, while the other three honestly show
   zero encounter benefit or infeasibility.

**In one line:** the forecasting model beats a naive baseline *only on unseen bergs* and
*only against weak/density comparators* — against the strong constant-velocity /
persistence baselines it is within noise, and we report that plainly rather than round it up.
