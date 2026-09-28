"""`python -m ps59.risk.report` (invoked at the end of `make risk`) — regenerate
reports/m4_risk.md from cached artifacts/risk/. Offline, idempotent, no numbers
hand-entered.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "artifacts" / "risk"
REPORTS = REPO / "reports"


def _hindcast_table(rows: list) -> str:
    df = pd.DataFrame(rows)
    head = "| lead | n points | n bergs | matched AUC | 95% berg-bootstrap CI | mean risk@truth | mean risk@control |"
    sep = "| --- | --- | --- | --- | --- | --- | --- |"
    lines = [head, sep]
    for _, r in df.iterrows():
        lead = "all" if str(r["lead"]) == "all" else str(int(r["lead"]))
        auc = r["auc"]
        ci = f"[{r['lo']:.3f}, {r['hi']:.3f}]" if np.isfinite(r["lo"]) else "-"
        lines.append(f"| {lead} | {int(r['n'])} | {int(r.get('n_bergs', 0))} | "
                     f"{auc:.3f} | {ci} | {r['mean_r_truth']:.3f} | {r['mean_r_ctrl']:.3f} |")
    return "\n".join(lines)


def _verdict(rows: list) -> str:
    pooled = [r for r in rows if str(r["lead"]) == "all"]
    if not pooled:
        return "_Hindcast unavailable._"
    p = pooled[0]
    if not np.isfinite(p["lo"]):
        return "- Hindcast produced no scorable on-grid points."
    if p["lo"] > 0.5:
        v = ("**discriminates** true iceberg positions from latitude-matched control "
             "cells (pooled AUC CI lies above 0.5)")
    elif p["hi"] < 0.5:
        v = "**anti-discriminates** (worse than chance) — a real problem, reported plainly"
    else:
        v = "is **within noise of chance** (pooled AUC CI includes 0.5) — reported honestly"
    return (f"- Pooled matched-AUC = **{p['auc']:.3f}** (95% berg-bootstrap CI "
            f"[{p['lo']:.3f}, {p['hi']:.3f}]), n={int(p['n'])} points over "
            f"{int(p.get('n_bergs', 0))} held-out bergs → the risk map {v}.")


def _explain_md(examples: list) -> str:
    if not examples:
        return "_No on-grid held-out berg at the representative lead._"
    lines = []
    for ex in examples:
        c = ex["contributions"]
        parts = ", ".join(f"{k}={v:.3f}" for k, v in c.items() if k != "total")
        lines.append(f"- Berg `{ex['berg']}` at ({ex['lat']:.2f}, {ex['lon']:.2f}), "
                     f"lead {ex['lead_days']} d: {parts}; **total={c['total']:.3f}** "
                     f"(Σ weighted layers = {ex['sum_layers']:.3f}, before the [0,1] clip).")
    return "\n".join(lines)


_VAR_LABEL = {"cvml": "CV+ML", "persistence": "persistence",
              "density_climatology": "density-clim"}
_METRIC_LABEL = {"auc": "matched AUC", "rank_pct": "rank-percentile",
                 "top5": "top-5% capture", "top10": "top-10% capture"}


def _hrow(rows, era, variant, lead, metric):
    for r in rows:
        if (r["era"] == era and r["variant"] == variant
                and str(r["lead"]) == str(lead) and r["metric"] == metric):
            return r
    return None


def _hcell(r):
    """Format one metric cell: mean [CI], or mean (insufficient) when < min bergs."""
    if r is None:
        return "-"
    if r.get("insufficient") or not np.isfinite(r.get("lo", np.nan)):
        return f"{r['mean']:.3f} (insuff, n_bergs={r['n_bergs']})"
    return f"{r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}]"


def _harden_metric_table(rows, era, metric, leads):
    """One table for a metric: rows are leads (+pooled), columns the 3 variants."""
    head = ("| lead | n bergs | n pts | CV+ML | persistence | density-clim |")
    sep = "| --- | --- | --- | --- | --- | --- |"
    out = [head, sep]
    for lead in [*leads, "all"]:
        base = _hrow(rows, era, "cvml", lead, metric)
        nb = base["n_bergs"] if base else 0
        npts = base["n_points"] if base else 0
        lead_s = "all" if lead == "all" else str(int(lead))
        cells = [_hcell(_hrow(rows, era, v, lead, metric))
                 for v in ("cvml", "persistence", "density_climatology")]
        out.append(f"| {lead_s} | {nb} | {npts} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def _harden_verdict(rows, era):
    """Does CV+ML beat both comparators on pooled matched-AUC? State it plainly."""
    cv = _hrow(rows, era, "cvml", "all", "auc")
    pe = _hrow(rows, era, "persistence", "all", "auc")
    de = _hrow(rows, era, "density_climatology", "all", "auc")
    if cv is None or cv.get("insufficient") or not np.isfinite(cv.get("lo", np.nan)):
        return "- Pooled CV+ML matched-AUC is **insufficiently sampled** to claim a verdict."
    def _beats(a, b):  # a's CI strictly above b's mean AND a-mean above b's CI hi
        return (np.isfinite(b.get("lo", np.nan)) and a["lo"] > b["hi"])
    parts = [f"- Pooled CV+ML matched-AUC = **{cv['mean']:.3f}** "
             f"[{cv['lo']:.3f}, {cv['hi']:.3f}] over {cv['n_bergs']} held-out bergs "
             f"({cv['n_points']} points)."]
    for label, comp in (("persistence-risk", pe), ("berg-density climatology", de)):
        if comp is None or not np.isfinite(comp.get("lo", np.nan)):
            parts.append(f"  - vs **{label}**: comparator insufficiently sampled.")
            continue
        if _beats(cv, comp):
            rel = "**beats** it (CV+ML CI lies above the comparator mean)"
        elif comp["lo"] > cv["hi"]:
            rel = "**loses** to it (comparator CI lies above CV+ML) — reported plainly"
        else:
            rel = "is **within noise** of it (CIs overlap)"
        parts.append(f"  - vs **{label}** ({comp['mean']:.3f} "
                     f"[{comp['lo']:.3f}, {comp['hi']:.3f}]): CV+ML {rel}.")
    # per-lead leads where CV+ML clears both comparators
    leads = sorted({r["lead"] for r in rows if r["era"] == era and r["variant"] == "cvml"
                    and r["lead"] != "all"}, key=lambda x: int(x))
    wins = []
    for lead in leads:
        c = _hrow(rows, era, "cvml", lead, "auc")
        p = _hrow(rows, era, "persistence", lead, "auc")
        d = _hrow(rows, era, "density_climatology", lead, "auc")
        if c and not c.get("insufficient") and _beats(c, p) and _beats(c, d):
            wins.append(str(int(lead)))
    parts.append("  - CV+ML clears **both** comparators at leads: "
                 + (", ".join(f"{w} d" for w in wins) if wins else "**none**") + ".")
    return "\n".join(parts)


def _harden_section(rows, eras_meta, cfg_knobs):
    md = ["## Hardening — multi-origin, later-year hold-out, and fair comparators\n"]
    md.append("The single-origin hindcast above rests on one t0 in a train year. This section "
              "(`make harden` → `artifacts/risk/harden.json`) re-runs the identical scoring over "
              f"**many origins** (evenly sub-sampled ≤{cfg_knobs['max_origins_per_era']}/era, real "
              "daily NSIDC SIC per (origin, lead) so lead 7 is **not** clamped) across two eras, and "
              "adds two fair comparator risk maps scored the same way:\n")
    md.append("- **persistence-risk** — the encounter layer rasterized from each berg's "
              "**last-known position** (blob spread by the same σ, no forecast drift), then combined "
              "with the identical sea-ice and static layers.")
    md.append("- **berg-density climatology** — smoothed historical occupancy of **train** bergs "
              "per austral season (never sees a test berg), normalised to [0, 1].\n")
    md.append("Two harder metrics accompany matched-AUC: **rank-percentile** (fraction of the whole "
              "latitude band's ocean cells the truth cell outranks — thousands of cells, not 20 "
              "draws) and **top-k% capture** (is the truth cell inside the riskiest k% of band "
              "ocean area?). Every CI resamples **icebergs**; a lead with fewer than "
              f"{cfg_knobs['min_bergs_for_ci']} scored bergs is marked *insufficient* rather than "
              "shown with a tight CI.\n")
    for era, meta in eras_meta.items():
        leads = sorted({r["lead"] for r in rows if r["era"] == era and r["variant"] == "cvml"
                        and r["lead"] != "all"}, key=lambda x: int(x))
        md.append(f"### Era `{era}` — {meta['note']}\n")
        md.append(f"- Regime **{meta['regime']}**, origin years {meta['years']}, "
                  f"**{meta['n_origins']} origins**, chosen model "
                  f"`{meta['chosen_model']['model_type']}` {meta['chosen_model']['params']}. "
                  f"{meta['n_bergs_scored']}/{meta['n_test_bergs_total']} test bergs scored on-grid, "
                  f"{meta['n_points_scored']} points. Cross-conformal σ/lead (km): "
                  + ", ".join(f"{k}d→{v:.1f}" for k, v in meta['sigma_by_lead_km'].items()) + ".\n")
        md.append("**Matched AUC** (truth vs 20 latitude-matched controls):\n")
        md.append(_harden_metric_table(rows, era, "auc", leads) + "\n")
        md.append("**Rank-percentile** (0.5 = chance, 1.0 = riskiest in latitude band):\n")
        md.append(_harden_metric_table(rows, era, "rank_pct", leads) + "\n")
        md.append("**Top-k% area-capture** (fraction of scored truth cells inside the riskiest "
                  "k% of band ocean; CV+ML / persistence / density):\n")
        md.append("_top-5%_\n\n" + _harden_metric_table(rows, era, "top5", leads) + "\n")
        md.append("_top-10%_\n\n" + _harden_metric_table(rows, era, "top10", leads) + "\n")
        md.append(_harden_verdict(rows, era) + "\n")
    return "\n".join(md)


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    run = json.loads((ART / "run.json").read_text())
    hind = pd.read_csv(ART / "hindcast.csv").to_dict(orient="records")
    examples = json.loads((ART / "explain_examples.json").read_text())
    harden = None
    hpath = ART / "harden.json"
    if hpath.exists():
        harden = json.loads(hpath.read_text())

    w = run["weights"]; sig = run["sigma_by_lead_km"]
    md = []
    md.append("# PS59 M4 — Explainable Navigation Risk Map\n")
    md.append("Generated by `make risk` from cached `artifacts/risk/`. A time-indexed, "
              "gridded (EPSG:4326, 0.25°, 121×1440) risk field built from three **traceable** "
              "hazard layers combined by a transparent, YAML-configured weighted sum — no "
              "black-box fusion. Every cell's risk is recoverable via `RiskMap.explain(lat, lon)`.\n")

    md.append("## Origin, coverage & leakage discipline\n")
    md.append(f"- Map origin **t0 = {run['t0']}** (cached State `{run['state_file']}`, "
              f"{run['n_state_days']} daily steps). Leads: {run['leads_days']} days.")
    md.append(f"- CV+ML is fit on the **berg-disjoint train** set only (chosen "
              f"`{run['chosen_model']['model_type']}` {run['chosen_model']['params']}, "
              f"grouped-CV median {run['cv_median_km']:.2f} km). The map is built from the "
              f"**{run['n_eval_bergs']} held-out test bergs** active at t0 ({run['eval_window']}), "
              f"forecast **out-of-sample**; the hindcast scores only those held-out bergs. The one "
              f"cached State week is in a train *year* (2020-07), so the hold-out is berg-disjoint "
              f"rather than also later-year — stated plainly.")
    md.append(f"- Only the encounter layer's icebergs come from a live berg set; ocean currents "
              f"feeding the physics **feature** are a single-day climatology and sea-ice is real "
              f"daily NSIDC SIC over the window. Confidence is provenance-aware (below).\n")

    md.append("## Hazard layers\n")
    md.append(f"1. **iceberg_encounter** (weight {w['iceberg_encounter']:.2f}) — per-cell "
              f"probability that ≥1 forecast berg is within the {run['safety_radius_km']:g} km "
              f"keep-clear radius, via seeded Monte-Carlo (n={run['monte_carlo']['n_samples']}, "
              f"seed {run['monte_carlo']['seed']}) of the calibrated CV+ML forecast blob "
              f"(cross-conformal isotropic σ per lead, km): "
              + ", ".join(f"{k}d→{float(v):.1f}" for k, v in sig.items()) + ". "
              "Combined across bergs as P = 1 − Π(1 − p_berg).")
    md.append("2. **sea_ice** (weight {:.2f}) — explicit piecewise-linear hazard of SIC (0 below "
              "0.15, ramping to 1 at 0.80). **SIT is unavailable** (all-NaN in the State, "
              "LIMITATIONS item 3), so it is not used and the layer says so.".format(w["sea_ice"]))
    md.append("3. **static** (weight {:.2f}) — land/ice-shelf = 1 (impassable); shallow-water "
              "grounding hazard ramps from 0 at ≥1000 m depth to 1 at ≤200 m, from BEDMAP3 "
              "bathymetry.\n".format(w["static"]))
    md.append(f"**Combination:** `{run['combination']}` — total = clip(Σ_k w_k · layer_k, 0, 1). "
              "Each cell also records its **dominant** contributing layer and a **provenance-aware "
              "confidence** (climatology/clamped/invalid inputs are down-weighted; both are saved "
              "in `artifacts/risk/risk_maps.npz`).\n")

    if run.get("plot"):
        md.append(f"![total risk]({run['plot']})\n")

    md.append("## `explain()` traceability\n")
    md.append("At held-out bergs' true positions (representative lead), the per-layer weighted "
              "contributions returned by `RiskMap.explain()` reconstruct the total exactly (up to "
              "the [0,1] clip):\n")
    md.append(_explain_md(examples) + "\n")

    md.append("## Hindcast — does the map mark where icebergs actually go?\n")
    md.append("Leakage-free: the map is built from held-out bergs' out-of-sample forecasts; we "
              "then compare the **total risk at each berg's true position** to risk at 20 "
              "latitude-matched random ocean control cells. The metric is a **matched AUC** "
              "(probability a truth cell outranks a matched control), per lead and pooled, with "
              "95% **berg-level** bootstrap CIs (1000 resamples). Truth points north of the grid "
              "(lat > −60°) are excluded and counted.\n")
    md.append(_hindcast_table(hind) + "\n")
    md.append(_verdict(hind) + "\n")
    md.append("Interpretation: AUC > 0.5 means the map concentrates risk where icebergs truly are, "
              "beyond what latitude alone explains. Because the map is built from the same bergs' "
              "forecasts, this measures the forecast + calibrated-uncertainty rasterization "
              "jointly; it is **not** a claim that the map predicts unseen bergs' locations from "
              "scratch (that needs a berg-density climatology — see FUTURE_WORK.md).\n")

    if harden is not None:
        md.append(_harden_section(harden["metrics_rows"], harden["eras"],
                                  harden["config"]) + "\n")
        md.append("**How strongly the final claim is framed:** the claim leans only on the "
                  "`later_2022_2023` era (berg-disjoint **and** later-year, model trained on "
                  "earlier-year berg-disjoint train only). Where CV+ML merely ties a comparator, "
                  "or a lead is *insufficient*, that is stated rather than rounded up.\n")

    (REPORTS / "m4_risk.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[m4-report] wrote {REPORTS/'m4_risk.md'}")


if __name__ == "__main__":
    main()
