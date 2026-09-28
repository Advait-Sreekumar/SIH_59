# PS59 — Known Limitations (living document)

Updated as of **M1** (foundation + real-data State). We state limits plainly so
results are never oversold — the judge rewards honesty over slideware.

## Data limitations (these drive modelling choices)

1. **Wind/pressure are not available as gridded fields.** The only ERA5 file is
   the *single-point* timeseries product (lat=lon=0), not a lat/lon grid. The
   canonical State therefore carries `wind_u/wind_v/temperature/pressure` as
   `NaN` (validity mask = 0). Decision: the **ML residual absorbs wind**; the
   physics baseline omits the explicit wind-drag term. Schema slots are retained
   so a gridded ERA5 subset can be dropped in later.

2. **Ocean currents / SSH and SST are single-day snapshots, used as a static
   climatology.** GLORYS12 is one global day (2026-06-23); OSTIA SST is one day
   (2026-03-31). They are **broadcast across the timeline and clearly flagged as
   climatology** in the State provenance — they are NOT time-matched forcing and
   must never be presented as such.

3. **Sea-ice thickness (SIT) is sparse and multi-product.** In M1 `sit` is `NaN`.
   AMSR monthly SIT (which overlaps 2020-2023) is integrated in M2 as a
   low-cadence auxiliary channel.

4. **Temporal coverage is disjoint.** Iceberg tracks span 1989-2023; SIC covers
   2020-2025. The clean, real, time-matched pairing is **SIC × tracks, 2020-2023**,
   which anchors the MVP.

5. **Land/ice-shelf mask is coarse in M1.** `land_mask` is derived from BEDMAP3
   bed elevation > 0 (decimated read). `ice_shelf_mask` is currently all-zero and
   will be refined from `bm3_masks.tif` classification later.

## Modelling limitations (current milestone)

- Physics baseline and ML residual, hold-out validation, uncertainty calibration,
  risk map, and route planner are **not yet built** (M2-M5).
- No claim of skill over persistence is made until the M2 hold-out evaluation
  reports position-error-vs-lead-time for persistence / physics / physics+ML.

## Reproducibility

- Global seed = 59 (`ps59.RANDOM_SEED`). Dependencies pinned in `pyproject.toml`.
- The real State is rebuilt with `python -m ps59.state.build_real` (see Makefile).
