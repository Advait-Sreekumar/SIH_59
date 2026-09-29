# PS59 — Submission Checklist

Final pre-submission verification for Smart India Hackathon Problem Statement 59.
Every box is checked against the actual repository, not intent. Where a box needs a
human action before submission (e.g. filling in team names), it is marked **TODO**.

## Repository & access

- [ ] Repository is accessible to the judges (link shared / made public as required).
- [x] `LICENSE` present — MIT for code, with an explicit note that input datasets are
      **not** relicensed or redistributed ([`LICENSE`](../LICENSE)).
- [x] `.gitignore` excludes raw data, artifacts, caches, and local agent/editor state
      (`data/`, `artifacts/`, `outputs/`, `.claude/`, venvs, `__pycache__`).
- [x] `demo_bundle/` is **intentionally committed** (1.57 MB of lossy derived outputs)
      so the demo runs from a clean clone; regenerable via `make bundle`.

## Documentation (judges' front door)

- [x] [`README.md`](../README.md) — problem, one-paragraph solution, honest-framing
      blockquote, architecture, data table (real / climatology / absent), real result
      numbers with report links, reproducibility (judges' fast path + full rebuild),
      team & roles, tech stack ("no dashboard framework"), impact, honesty links.
- [x] README "Team & roles" table lists role areas → modules; name placeholders
      removed (add member names here if the submission portal does not collect them).
- [x] [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) — pipeline diagram, module-by-stage
      table, and the four typed contracts (`StateSlice`, `IcebergForecast`, `RiskMap`,
      `RouteRecommendation`).
- [x] [`docs/LIMITATIONS.md`](LIMITATIONS.md) — one topic-organised doc (data gaps, QC
      & sampling, drift model, uncertainty, risk map, routing, offline demo, grid
      resolution). De-duplicated, complete.
- [x] [`FUTURE_WORK.md`](../FUTURE_WORK.md) — deferred work grouped by pipeline stage,
      cross-referenced to LIMITATIONS; closes with the no-framework hard constraint.
- [x] [`docs/PROGRESS.md`](PROGRESS.md) — one section per milestone M1–M6 with headline
      number + report link; points to `reports/SUMMARY.md`.
- [x] [`docs/DEMO_SCRIPT.md`](DEMO_SCRIPT.md) — 3–5 min walkthrough (~4.5 min tally) +
      Q&A, including the two hard questions (AUC ties persistence; top-5% falls below
      density at long lead).

## Reports (every claim traceable)

- [x] [`reports/SUMMARY.md`](../reports/SUMMARY.md) — index + honest 1-para summary per
      milestone, linking each `reports/mX_*.md`.
- [x] `reports/m2_baselines.md`, `m3_ml_residual.md`, `m4_risk.md`, `m5_route.md`
      present and linked from README + SUMMARY.
- [x] No README/docs claim exceeds what a report shows (baselines: CV wins; M3:
      within-noise on headline, beats CV on iceberg split; M4: beats density, **ties**
      persistence; M5: 1/4 CI-supported encounter win).

## Demo verified from a clean clone

- [ ] Fresh clone → `make setup` → `make demo` serves from the committed bundle
      (see rehearsal report; timing recorded).
- [x] Demo is offline: binds `127.0.0.1` only, reads only the bundle, no network;
      `test_no_external_urls.py` fails the build on any external URL.
- [ ] All four scenarios walked in the running dashboard (`iceberg_in_path`,
      `dense_sea_ice` infeasible, `clear_passage`, `dense_sea_ice_icebreaker`).
- [x] Fallback screenshots present in [`docs/demo_screens/`](demo_screens/).

## Tests & hygiene

- [ ] Full suite passes from a clean clone: `make test` (≥ 127 passed, two test trees
      `ps59/tests` + `Code/state_builder/tests`).
- [x] **No dashboard framework anywhere** — repo-wide case-insensitive grep for
      streamlit / gradio / dash / panel / nicegui returns **no framework import**
      (only honest prose mentions in docs, ruling them out).
- [ ] No secrets/credentials in the working tree or git history.
- [x] Global seed **59**; distances WGS84 geodesic km; CIs resample icebergs.

> The unchecked boxes above are the rehearsal + human-action items completed at
> submission time; see the M7 rehearsal report for the recorded outcomes.
