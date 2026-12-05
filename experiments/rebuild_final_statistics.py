"""
Rebuild the authoritative 50-epoch statistical-inference table from raw artifacts.

Output: FINAL_STATISTICAL_RESULTS_50E.csv
  (the file from which TABLE_RESULTS/csv/TABLE_A2.csv is derived by
  publication_build/generate_table_results.py, and which the manuscript's
  Section 6.2b / Table VI reports).

Inputs (frozen, read-only):
  results/experiments/*.json          ODA-GAIN ablation runs (50-epoch budget)
  results/baselines/learned_*.json    learned-baseline runs (50-epoch budget)

=====================================================================
EXACT DEFINITION OF THE REPORTED QUANTITY (repair of audit issues E5/E12)
=====================================================================
This table does **NOT** report macro-NRMSE, and the quantity below must never
be compared numerically against the macro-NRMSE values of Tables III/IV/V.

  Step 1 (per run, per physical window):
      r_w = sqrt( SUM over masked cells of (yhat - y)^2  /  n_masked )
    where the sum pools ALL seven target variables of that window. This is a
    pooled residual RMSE in *mixed physical units* (mm, W/m^2, degC, m^3/m^3,
    m/s); its absolute magnitude is therefore not physically interpretable.
    (Computed by src/evaluation/evaluator.py and stored as `window_errors`.)

  Step 2: average the 5 per-seed vectors element-wise into ONE vector per
    (site, scenario, comparator) over the 252 physical Tier-1 windows, so no
    seed pseudo-replication enters the inference.

  Step 3: paired difference, arbitrary units:
      d_w = r_w(comparator) - r_w(A4)      
    SIGN CONVENTION (unified with Table V): positive => ODA-GAIN (A4) has the
    LOWER residual, i.e. positive = ODA-GAIN better.

  Step 4: normalisation for the reported index:
      norm_d_w = d_w / sigma_bar_site ,   sigma_bar_site = mean over the 7
    variables of the training-split standard deviation (scaler fit on the
    train split only; constants reproduced from each run's scaler_stats).
    This is a site-wise scalar rescaling that makes the magnitude comparable
    across sites. It is NOT the per-variable macro-NRMSE normalisation used in
    Eq. (1) of the manuscript, in which each variable is divided by its own
    sigma_j before averaging. Only the SIGN and the statistical significance of
    this index are interpretable; magnitudes are not.

  Step 5: two-level hierarchical site-clustered paired bootstrap (B = 10,000,
    sites resampled with replacement, then physical windows resampled within
    each selected site; RNG seed = 42). Reported: percentile 95% CI and the
    percentile bootstrap p-value p = 2*min(P(mean*<=0), P(mean*>=0)) computed
    from the SAME distribution as the CI, so CI and p can never contradict each
    other. Plus Wilcoxon signed-rank and Cohen's d on the raw differences.

  Step 6: Holm-Bonferroni correction across the 7 comparators within each
    scenario (alpha = 0.05).

Reproduction:  python experiments/rebuild_final_statistics.py
  The script is fully deterministic (seeded bootstrap RNG); re-running it
  must yield a byte-identical CSV.
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset.loader import TIER_1_SITES  # noqa: E402
from src.evaluation.statistics import (  # noqa: E402
    compute_cohens_d,
    hierarchical_site_bootstrap_test,
    holm_bonferroni_correction,
)

EXP_DIR = "results/experiments"
BASE_DIR = "results/baselines"
OUT_PATH = os.environ.get("REBUILD_OUT", "FINAL_STATISTICAL_RESULTS_50E.csv")

# Locked site training standard deviations (mean across the 7 target variables),
# identical to the constants used by the original production aggregation
# (experiments/aggregate_results.py, generate_defensible_statistical_significance_table).
SITE_TRAIN_STDS = {
    "CA-LP1": 35.4334,
    "US-Me6": 46.7554,
    "US-UMB": 40.5061,
}

SCENARIOS = ["S1", "S2", "S3", "S4"]
SEEDS = [1, 2, 3, 4, 5]
BASELINE_NAMES = [
    "A0-BCE", "BRITS", "GRU-D", "GRUI-GAN", "SAITS", "CSDI", "CWGAIN-GP",
]
CANDIDATE = "ODA-GAIN (A4)"

OUTPUT_COLUMNS = [
    "scenario", "baseline", "candidate", "n_physical_windows",
    "n_site_clusters", "mean_diff_RMSE", "ci_95_RMSE_low", "ci_95_RMSE_high",
    "mean_diff_normR", "ci_95_normR_low", "ci_95_normR_high",
    "bootstrap_p", "wilcoxon_stat", "wilcoxon_p", "cohens_d",
    "holm_bonferroni_alpha", "significant_05",
]


def _load_window_errors(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    errs = d.get("test_metrics", {}).get("window_errors", [])
    if not errs:
        return None
    return d, np.array(errs, dtype=np.float64)


def load_a4_runs():
    """(site, scenario, seed) -> window-error vector for ODA-GAIN arm A4."""
    out = {}
    for fpath in sorted(glob.glob(os.path.join(EXP_DIR, "*.json"))):
        loaded = _load_window_errors(fpath)
        if loaded is None:
            continue
        d, errs = loaded
        if d.get("ablation_id") == "A4":
            out[(d["site"], d["scenario"], d["seed_idx"])] = errs
    return out


def load_comparator_runs():
    """comparator name -> {(site, scenario, seed) -> window-error vector}."""
    a0 = {}
    for fpath in sorted(glob.glob(os.path.join(EXP_DIR, "*.json"))):
        loaded = _load_window_errors(fpath)
        if loaded is None:
            continue
        d, errs = loaded
        if d.get("ablation_id") == "A0-BCE":
            a0[(d["site"], d["scenario"], d["seed_idx"])] = errs
    comparators = {"A0-BCE": a0}

    learned = {name: {} for name in BASELINE_NAMES if name != "A0-BCE"}
    pat = re.compile(r"learned_(.+?)_(CA-LP1|US-Me6|US-UMB)_(S\d)_seed(\d+)\.json$")
    # Artifact filenames use underscores (learned_GRU_D_...); canonical
    # comparator labels use hyphens (GRU-D). Map filenames to canonical names.
    canonical = {name: name for name in learned}
    canonical.update({
        "GRU_D": "GRU-D", "GRUI_GAN": "GRUI-GAN", "CWGAIN_GP": "CWGAIN-GP",
    })
    for fpath in sorted(glob.glob(os.path.join(BASE_DIR, "learned_*.json"))):
        m = pat.match(os.path.basename(fpath))
        if not m:
            continue
        loaded = _load_window_errors(fpath)
        if loaded is None:
            continue
        d, errs = loaded
        name = canonical.get(m.group(1), m.group(1))
        if name in learned:
            learned[name][(m.group(2), m.group(3), int(m.group(4)))] = errs
    comparators.update(learned)
    return comparators


def main():
    a4_runs = load_a4_runs()
    comparators = load_comparator_runs()

    rows = []
    for scen in SCENARIOS:
        scen_results = []
        p_values_scen = []

        for b_name in BASELINE_NAMES:
            site_diffs_rmse = {}
            site_diffs_nrmse = {}
            total_windows = 0

            for site in TIER_1_SITES:
                cand_seed_errs = []
                base_seed_errs = []
                for seed in SEEDS:
                    c_key = (site, scen, seed)
                    b_val = comparators.get(b_name, {}).get((site, scen, seed))
                    if c_key in a4_runs and b_val is not None:
                        cand_seed_errs.append(a4_runs[c_key])
                        base_seed_errs.append(b_val)

                if len(cand_seed_errs) > 0:
                    # Average across seeds per physical window (preserves
                    # physical-window identity; no seed pseudo-replication).
                    cand_mean_win = np.mean(np.stack(cand_seed_errs, axis=0), axis=0)
                    base_mean_win = np.mean(np.stack(base_seed_errs, axis=0), axis=0)
                    diff_rmse = base_mean_win - cand_mean_win  # positive = A4 better
                    site_diffs_rmse[site] = diff_rmse
                    s_std = SITE_TRAIN_STDS.get(site, 40.0)
                    site_diffs_nrmse[site] = diff_rmse / s_std
                    total_windows += len(diff_rmse)

            if len(site_diffs_rmse) == 0:
                continue

            all_diffs_rmse = np.concatenate(list(site_diffs_rmse.values()))
            all_diffs_nrmse = np.concatenate(list(site_diffs_nrmse.values()))

            p_boot_rmse, (ci_l_rmse, ci_h_rmse), mean_d_rmse = hierarchical_site_bootstrap_test(
                site_diffs_rmse, n_resamples=10000, seed=42
            )
            p_boot_normr, (ci_l_normr, ci_h_normr), mean_d_normr = hierarchical_site_bootstrap_test(
                site_diffs_nrmse, n_resamples=10000, seed=42
            )

            try:
                from scipy import stats as _stats
                w_stat, p_wilc = _stats.wilcoxon(all_diffs_rmse, alternative="two-sided")
            except Exception:
                w_stat, p_wilc = np.nan, np.nan

            d_val = compute_cohens_d(all_diffs_rmse)

            row_dict = {
                "scenario": scen,
                "baseline": b_name,
                "candidate": CANDIDATE,
                "n_physical_windows": total_windows,
                "n_site_clusters": len(site_diffs_rmse),
                "resampling_unit": "hierarchical_site_window_cluster",
                "mean_diff_RMSE": round(mean_d_rmse, 4),
                "ci_95_RMSE_low": round(ci_l_rmse, 4),
                "ci_95_RMSE_high": round(ci_h_rmse, 4),
                "mean_diff_normR": round(mean_d_normr, 4),
                "ci_95_normR_low": round(ci_l_normr, 4),
                "ci_95_normR_high": round(ci_h_normr, 4),
                "bootstrap_p": float(p_boot_rmse),
                "wilcoxon_stat": float(w_stat) if not np.isnan(w_stat) else None,
                "wilcoxon_p": float(p_wilc) if not np.isnan(p_wilc) else None,
                "cohens_d": round(d_val, 4),
            }
            scen_results.append(row_dict)
            p_values_scen.append(p_boot_rmse if not np.isnan(p_boot_rmse) else 1.0)

        hb = holm_bonferroni_correction(p_values_scen, alpha=0.05)
        for r, h in zip(scen_results, hb):
            r["holm_bonferroni_alpha"] = round(h["adjusted_alpha"], 5)
            r["significant_05"] = h["significant"]
            rows.append(r)

    if not rows:
        raise SystemExit("No statistical rows were produced - check artifact directories.")

    df = pd.DataFrame(rows)
    # Column order identical to the frozen authoritative CSV (note: the frozen
    # file does not carry the resampling_unit column; it is documented here).
    df = df[[c for c in OUTPUT_COLUMNS if c in df.columns]]
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} ({len(df)} rows).")


if __name__ == "__main__":
    main()
