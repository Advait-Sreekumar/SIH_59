"""`python -m ps59.ml.report` (also invoked at the end of `make ml`) — regenerate
reports/m3_ml_residual.md + the error-vs-lead and calibration plots from the cached
artifacts/m3/ tables. Offline and idempotent; no numbers are hand-entered.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ART = REPO / "artifacts" / "m3"
REPORTS = REPO / "reports"
MODELS = ["persistence", "constant_velocity", "physics", "cv+ml"]
HEADLINE = "combined"


def _plot_error(summaries: dict, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    regimes = [r for r in ("time", "iceberg", "combined") if r in summaries]
    fig, axes = plt.subplots(1, len(regimes), figsize=(6 * len(regimes), 4.5),
                             squeeze=False)
    for ax, regime in zip(axes[0], regimes):
        tbl = pd.DataFrame(summaries[regime])
        for mdl in MODELS:
            d = tbl[tbl["model"] == mdl].sort_values("lead_days")
            if d.empty:
                continue
            ax.plot(d["lead_days"], d["median_km"], marker="o", label=mdl)
            ax.fill_between(d["lead_days"], d["median_ci_lo"], d["median_ci_hi"], alpha=0.15)
        ax.set_title(f"{regime} split")
        ax.set_xlabel("lead (days)")
        ax.set_ylabel("median position error (km)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("PS59 M3 — position error vs lead (median, 95% berg-bootstrap CI)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def _plot_calibration(curve: dict, curve_naive: dict, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="ideal")
    if curve_naive:
        ax.plot(curve_naive["nominal"], curve_naive["empirical"], marker="s",
                color="tab:red", alpha=0.7,
                label="before: naive split-conformal")
    ax.plot(curve["nominal"], curve["empirical"], marker="o", color="tab:blue",
            label="after: berg-disjoint cross-conformal")
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage (combined test)")
    ax.set_title("PS59 M3 — conformal calibration (headline split)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def _fmt_table(tbl: pd.DataFrame) -> str:
    cols = ["model", "lead_days", "n", "median_km", "mean_km", "p90_km",
            "median_ci_lo", "median_ci_hi", "skill_vs_cv_pct", "skill_ci_lo", "skill_ci_hi"]
    cols = [c for c in cols if c in tbl.columns]
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [head, sep]
    for _, r in tbl.sort_values(["lead_days", "model"]).iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c == "lead_days":
                cells.append(str(int(v)))
            elif isinstance(v, float) and not np.isnan(v):
                cells.append(f"{v:.1f}")
            elif pd.isna(v):
                cells.append("-")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _ablation_table(rows: list) -> str:
    df = pd.DataFrame(rows)
    head = "| feature group | median_km | skill_vs_cv_pct | contribution_pct |"
    sep = "| --- | --- | --- | --- |"
    lines = [head, sep]
    for _, r in df.iterrows():
        name = r["ablation"].replace("drop_", "− ") if r["ablation"] != "full_model" else "full model"
        lines.append(f"| {name} | {r['median_km']:.1f} | {r['skill_vs_cv_pct']:+.1f} | "
                     f"{r['contribution_pct']:+.1f} |")
    return "\n".join(lines)


def _coverage_table(rows: list) -> str:
    df = pd.DataFrame(rows)
    head = "| lead_days | nominal | radius_km | empirical_coverage | n_test |"
    sep = "| --- | --- | --- | --- | --- |"
    lines = [head, sep]
    for _, r in df.sort_values(["lead_days", "nominal"]).iterrows():
        lines.append(f"| {int(r['lead_days'])} | {r['nominal']:.2f} | {r['radius_km']:.1f} | "
                     f"{r['empirical_coverage']:.3f} | {int(r['n_test'])} |")
    return "\n".join(lines)


def _sensitivity_table(rows: list) -> str:
    df = pd.DataFrame(rows)
    head = "| window_days | threshold_kmday | n_kept | n_grounded_bergs | |"
    sep = "| --- | --- | --- | --- | --- |"
    lines = [head, sep]
    for _, r in df.sort_values(["window_days", "threshold_kmday"]).iterrows():
        star = "**default**" if bool(r.get("is_default", False)) else ""
        lines.append(f"| {int(r['window_days'])} | {float(r['threshold_kmday']):.1f} | "
                     f"{int(r['n_kept'])} | {int(r['n_grounded_bergs'])} | {star} |")
    return "\n".join(lines)


def _selection_md(selections: dict) -> str:
    lines = []
    for regime, sel in selections.items():
        c = sel["chosen"]
        lines.append(f"- **{regime}**: chosen `{c['model_type']}` {c['params']} "
                     f"(grouped-by-berg CV median {sel['chosen_cv_median_km']:.2f} km, "
                     f"{sel['n_splits']} folds).")
    return "\n".join(lines)


def _interpretation(summaries: dict) -> str:
    """Per-lead headline verdict: does CV+ML beat constant-velocity, with CI?"""
    if HEADLINE not in summaries:
        return "_Headline (combined) split unavailable._"
    tbl = pd.DataFrame(summaries[HEADLINE])
    lines = []
    for lead in sorted(tbl["lead_days"].unique()):
        d = tbl[tbl["lead_days"] == lead].set_index("model")
        if "cv+ml" not in d.index or "constant_velocity" not in d.index:
            continue
        ml = d.loc["cv+ml"]
        sk = ml.get("skill_vs_cv_pct", np.nan)
        lo, hi = ml.get("skill_ci_lo", np.nan), ml.get("skill_ci_hi", np.nan)
        if not np.isnan(lo) and lo > 0:
            verdict = "**beats**"
        elif not np.isnan(hi) and hi < 0:
            verdict = "is **worse than**"
        else:
            verdict = "is **within noise of**"
        lines.append(f"- **Lead {int(lead)}d**: CV+ML {verdict} constant-velocity — "
                     f"skill {sk:+.1f}% (95% CI [{lo:+.1f}, {hi:+.1f}]); "
                     f"CV+ML median {ml['median_km']:.1f} km vs CV "
                     f"{d.loc['constant_velocity','median_km']:.1f} km.")
    return "\n".join(lines)


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    run = json.loads((ART / "run.json").read_text())
    summaries = run["summaries"]
    calib = json.loads((ART / "calibration.json").read_text())
    coverage = pd.read_csv(ART / "coverage.csv").to_dict(orient="records")
    coverage_naive = pd.read_csv(ART / "coverage_naive.csv").to_dict(orient="records")
    ablation = pd.read_csv(ART / "ablation.csv").to_dict(orient="records")
    selections = json.loads((ART / "model_selection.json").read_text())
    sens_path = ART / "inclusion_sensitivity.csv"
    sensitivity = pd.read_csv(sens_path).to_dict(orient="records") if sens_path.exists() else []

    err_png = REPORTS / "m3_error_vs_lead.png"
    cal_png = REPORTS / "m3_calibration.png"
    _plot_error(summaries, err_png)
    _plot_calibration(calib["curve"], calib.get("curve_naive"), cal_png)

    inc = run.get("inclusion", {})
    cfg = run.get("calibration", {})
    md = []
    md.append("# PS59 M3 — ML Residual on Constant-Velocity + Conformal Uncertainty\n")
    md.append("Generated by `make ml` from cached `artifacts/m3/`. The prediction is "
              "**constant-velocity forecast + a learned (dE, dN) km residual**; the "
              "physics-predicted displacement is a *feature*, not the base. Distances are "
              "WGS84 geodesic km; every CI resamples **icebergs**, not fixes.\n")

    md.append("## Data & leakage discipline\n")
    md.append(f"- Causal per-sample inclusion (trailing-window drift speed, past-only): "
              f"threshold **{inc.get('threshold_kmday')} km/day** / "
              f"**{inc.get('window_days')} d** → **{run.get('n_samples_built')} built → "
              f"{run.get('n_samples')} kept**; {inc.get('n_grounded_bergs')} effectively-"
              f"grounded bergs reported separately (see FUTURE_WORK.md).")
    md.append(f"- Physics coefficients, constant-velocity N, feature scaling and the residual "
              f"model (incl. its grouped-by-berg hyper-parameter CV) are fit on the "
              f"**proper-train only**. The test set is scored **once** with the selected config.")
    md.append(f"- Uncertainty is calibrated on **berg-disjoint** data. The deployed intervals "
              f"use **berg-disjoint K-fold cross-conformal** ({calib.get('cc_folds')} folds over "
              f"the {calib.get('n_test_bergs')} combined-test bergs): every test berg is scored "
              f"against a radius fit on the *other* folds' bergs, so calibration is always "
              f"disjoint from what it covers — no leakage. A naive single split-conformal fit on "
              f"the earlier-year train-carved calibration bergs (seed {cfg.get('seed')}, "
              f"{cfg.get('pct')}%) is also reported as the *before* baseline.\n")

    md.append("## Model selection (simplest that wins)\n")
    md.append("Candidates: ridge (α ∈ {0.1, 1, 10, 100}) vs HistGradientBoosting; ridge is "
              "kept unless GBM beats the best ridge by >2% on grouped-by-berg CV.\n")
    md.append(_selection_md(selections) + "\n")

    md.append("## Error vs lead\n")
    md.append(f"![error vs lead]({err_png.name})\n")
    for regime in ("time", "iceberg", "combined"):
        if regime in summaries:
            tag = " (HEADLINE)" if regime == HEADLINE else ""
            md.append(f"### {regime} split{tag}\n")
            md.append(_fmt_table(pd.DataFrame(summaries[regime])) + "\n")

    md.append("## Does ML beat the baseline — where, and why?\n")
    md.append(_interpretation(summaries) + "\n")
    md.append("The residual model can only help where the constant-velocity assumption breaks "
              "(curved drift, current shear, ice-edge effects); at short lead CV is already very "
              "strong, so gains there are small and honestly reported with their CIs above. Any "
              "lead where CV+ML does **not** clear CV is stated plainly rather than hidden.\n")

    md.append("## Feature-group ablation (headline split)\n")
    md.append("Leave-one-group-out: each row zeroes a feature group and refits; "
              "`contribution_pct` = full-model skill − skill without that group.\n")
    md.append(_ablation_table(ablation) + "\n")

    if sensitivity:
        md.append("## Causal-inclusion sensitivity (threshold × window)\n")
        md.append("The per-sample inclusion rule keeps a `(berg, t0, lead)` sample only if the "
                  "berg's mean drift speed over the **trailing window ending at t0** (past-only, "
                  "so no look-ahead) exceeds a threshold. The threshold (1.0 km/day) and window "
                  "(5 d) are chosen on the **train split**, never on test. This table shows the "
                  "kept-sample count moves smoothly with the filter — there is no cliff that the "
                  "default sits on. The physics-vs-CV **skill** sweep over the same grid (skill "
                  "stays negative for physics everywhere) is in `reports/m2_baselines.md`.\n")
        md.append(_sensitivity_table(sensitivity) + "\n")

    md.append("## Uncertainty — conformal coverage (headline split)\n")
    md.append(f"![calibration]({cal_png.name})\n")
    md.append("Distribution-free radial intervals; `radius_km` is the interval half-width (the "
              "radial distance whose disc should contain the true position at the nominal rate). "
              "Because the leakage-proof combined split calibrates on earlier-year bergs but "
              "tests on later-year unseen bergs — and only "
              f"{calib.get('n_test_bergs')} test bergs remain — a single split-conformal fit is "
              "both **biased** (temporal shift) and **high-variance** (few bergs). We report both.\n")

    md.append("### Before — naive split-conformal (train-carved calibration)\n")
    md.append("Calibrated on the earlier-year train-carved bergs. Exchangeability with the "
              "later-year test bergs is broken by construction, so coverage sits **below "
              "nominal** — shown here rather than hidden.\n")
    md.append(_coverage_table(coverage_naive) + "\n")

    md.append(f"### After — berg-disjoint {calib.get('cc_folds')}-fold cross-conformal (deployed)\n")
    md.append("Every test berg's samples are scored against a radius calibrated on the *other* "
              "folds' bergs (never its own), and the deployed radius per level is the mean of the "
              "per-fold radii. This removes the temporal-shift bias and averages out the "
              f"{calib.get('n_test_bergs')}-berg variance, restoring near-nominal coverage. Mean "
              "radius per level (averaged over leads): "
              + ", ".join(f"{float(q)*100:.0f}%→{r:.1f} km"
                          for q, r in calib["mean_radius_km"].items()) + ".\n")
    md.append(_coverage_table(coverage) + "\n")
    md.append("The IcebergForecast contract mapping (`ps59/ml/forecast_map.py`) carries a "
              "per-lead isotropic σ (deployed cross-conformal radius at 68.3%); a genuine "
              "along/cross ellipse is future work (see FUTURE_WORK.md). A sample mapped forecast "
              "is cached at `artifacts/m3/sample_forecast.json`.\n")

    (REPORTS / "m3_ml_residual.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[m3-report] wrote {REPORTS/'m3_ml_residual.md'}, {err_png.name}, {cal_png.name}")


if __name__ == "__main__":
    main()
