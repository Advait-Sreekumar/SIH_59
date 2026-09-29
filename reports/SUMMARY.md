# PS59 — Report Index (honest one-paragraph summaries)

Every number below is regenerated from code into the linked report (`make eval / ml
/ risk / harden / route`); nothing is hand-entered. Distances are WGS84 geodesic km;
the global seed is **59**; every confidence interval resamples **icebergs**, not
fixes. Use this page to jump from a README claim straight to the underlying table.

| Milestone | Report | One-line verdict |
| --- | --- | --- |
| M2 | [`m2_baselines.md`](m2_baselines.md) | Constant-velocity wins at every lead; climatology-forced physics does **not** beat it. |
| M3 | [`m3_ml_residual.md`](m3_ml_residual.md) | ML residual ties CV on the headline split, beats it on unseen bergs; uncertainty recalibrated to near-nominal. |
| M4 | [`m4_risk.md`](m4_risk.md) | Explainable 3-layer risk map beats density climatology on the later-year hold-out but only **ties** persistence-risk. |
| M5 | [`m5_route.md`](m5_route.md) | Route planner gives a real, CI-supported safety win in 1 of 4 scenarios; the others are honestly zero/infeasible. |

---

## M2 — Baselines & climatology-forced drift → [`m2_baselines.md`](m2_baselines.md)

After leakage-proof QC (111 bergs / 284 segments / 67,546 fixes; causal per-sample
inclusion, 140,235 samples kept) and three splits (time / iceberg / combined),
**constant-velocity is the strongest model at every lead** on the headline combined
split — median position error **2.3 km @1 d rising to 20.9 km @7 d**. The
climatology-forced free-drift physics model does **not** beat constant-velocity at any
lead (skill −66% @1 d to −11% @7 d, 95% CIs almost entirely negative); it only edges
persistence and per-cell climatological drift. This is expected and reported plainly:
wind is unavailable as a grid and currents are a single-day climatology, so a forced
model cannot match a berg's own recent motion. The fitted sea-ice damping term went to
**a_ice = 0** in all three regimes. This sets up M3 honestly — the ML residual must
learn the wind + time-varying-current signal the static physics cannot.

## M3 — ML residual + conformal uncertainty → [`m3_ml_residual.md`](m3_ml_residual.md)

The prediction is **constant-velocity + a learned (dE, dN) km residual** (physics
displacement is a *feature*, not the base), everything fit on proper-train only and
scored once. On the **headline combined split (unseen bergs, later years) CV+ML is
within noise of constant-velocity at every lead** — skill −3.4% @1 d to +3.6% @7 d,
every 95% CI includes 0. On the **iceberg split** (unseen bergs, all years) CV+ML
**does beat CV at leads 2/3/5/7 d** (CIs exclude 0, up to **+12.7% @7 d**); the
ablation attributes the gain to own-velocity + physics-displacement + season. Naive
split-conformal **under-covered** the later-year test bergs (@50≈0.41, @80≈0.73,
@90≈0.86, non-exchangeable + only 18 test bergs); the deployed **berg-disjoint 6-fold
cross-conformal** restores near-nominal coverage (**@50≈0.51, @80≈0.80, @90≈0.90**).
Both before/after are reported; uncertainty is a marginal isotropic radius per lead
(along/cross ellipse is future work).

## M4 — Explainable navigation risk map → [`m4_risk.md`](m4_risk.md)

A time-indexed gridded risk field (EPSG:4326, 0.25°) built from **three traceable
layers** combined by a **transparent YAML-weighted sum** — iceberg-encounter (0.60,
Monte-Carlo over the calibrated forecast blob), sea-ice (0.25, piecewise-linear in
SIC) and static land/bathymetry (0.15) — with no black-box fusion; every cell is
reconstructable via `RiskMap.explain()`. The base single-origin hindcast (pooled
matched-AUC **0.911** [0.847, 0.986]) rests on one t0 in a train year and 5 on-grid
held-out bergs, so **`make harden`** re-runs the identical scoring over **40 origins
per era** with real daily SIC (lead 7 no longer clamped) and adds two fair
comparators. On the strongest hold-out (`later_2022_2023`, berg-disjoint **and**
later-year, 13 bergs / 1192 pts) CV+ML's pooled AUC **0.851** [0.810, 0.891] **beats
the berg-density climatology 0.720** [0.655, 0.797] (disjoint CIs) but is **within
noise of persistence-risk 0.823** [0.765, 0.876] — we do **not** claim it beats
persistence. On the strict top-5%/10% area-capture metric CV+ML (and persistence)
**fall below density climatology at leads 5–7 d**, because the calibrated blob
(σ ≈ 20–31 km) is ≈ one grid cell wide. Reported, not hidden.

## M5 — Uncertainty-aware route planner → [`m5_route.md`](m5_route.md)

Routes are planned on a risk-weighted, 16-connected geodesic grid graph (0.25°) by
time-dependent A\* (cost = travel-time + λ·risk-exposure; recommended-λ rule fixed a
priori), and the benefit is scored on **500 seeded Monte-Carlo iceberg worlds** with a
**time-independent** encounter metric (so a route is never rewarded merely for spending
less time in transit). Across four a-priori scenarios: **`iceberg_in_path` is a real,
CI-supported win** — MC P(≥1 encounter) **0.260 → 0.000** [95% CI +0.222, +0.298],
while also arriving 45 h sooner for +80 km (+10%); **`dense_sea_ice` (PC5) is genuinely
infeasible** (SIC ≥ 0.90 wall — reported as an output, not faked); **`clear_passage`**
shows **zero** real encounter benefit (CI [0, 0]) on negligible risk; and
**`dense_sea_ice_icebreaker`** is vessel-class decision support — feasible for a ~PC3
hull where the PC5 is walled out, cutting sea-ice risk (meanR 0.218 → 0.123) with **0**
iceberg-encounter benefit (no forecast bergs on that leg). The vessel speed curves are
labelled **ASSUMPTIONS**; the 0.25° ≈ 28 km grid is **strategic, corridor-scale
decision support — not a navigation-certified track**.

## M6 — Offline FastAPI + EPSG:3031 front end → walkthrough in [`../docs/DEMO_SCRIPT.md`](../docs/DEMO_SCRIPT.md)

M6 has no metrics report of its own — it is the **viewer** over the M2–M5 artifacts.
A hand-written FastAPI backend serves a fully-vendored HTML/JS polar-map UI (no
dashboard framework, no CDN/tiles/fonts — `test_no_external_urls.py` enforces it) from
a compact **1.57 MB** bundle of the real cached outputs. Cold start **~3.6 s** (cached
**~0.6 s**), well under the 30 s target. Everything on screen is decoded from the
cached artifacts — nothing hand-entered.
