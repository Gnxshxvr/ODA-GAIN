"""
Recompute Table VI hierarchical site-clustered bootstrap on per-window macro-NRMSE
(instead of mixed-unit pooled RMSE) AND compare ODA-GAIN A1 vs. Climatology
by gap duration on identical masked cells.

Writes:
  - FINAL_STATISTICAL_RESULTS_50E_NRMSE.csv
  - results/a1_vs_climatology_by_duration.csv
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
from scipy import stats as scipy_stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset.loader import TIER_1_SITES, TARGET_VARIABLES
from src.dataset.pipeline import prepare_site_dataset
from src.dataset.windowing import extract_windows
from src.masking.vault import MaskVault
from src.models.oda_gain import ODAGAIN
from src.baselines.brits import BRITS
from src.baselines.gru_d import GRUD
from src.baselines.cwgain import CWGAINGP
from src.baselines.grui_gan import GRUIGAN
from src.baselines.saits_csdi import SAITS, CSDIDiffusion
from src.baselines.classical import SeasonalClimatologyImputer
from src.features.co_missing import compute_co_missing_depth
from src.features.run_length import compute_split_run_length
from src.features.temporal import compute_temporal_context
from src.evaluation.metrics import compute_evaluation_metrics
from src.evaluation.statistics import (
    compute_cohens_d,
    hierarchical_site_bootstrap_test,
    holm_bonferroni_correction,
)

SCENARIOS = ["S1", "S2", "S3", "S4"]
SEEDS = [1, 2, 3, 4, 5]
COMPARATOR_NAMES = [
    "A0-BCE", "BRITS", "GRU-D", "GRUI-GAN", "SAITS", "CSDI", "CWGAIN-GP"
]
CANDIDATE = "ODA-GAIN (A4)"

BASELINE_FILE_PREFIX = {
    "BRITS": "BRITS",
    "GRU-D": "GRU_D",
    "GRUI-GAN": "GRUI_GAN",
    "SAITS": "SAITS",
    "CSDI": "CSDI",
    "CWGAIN-GP": "CWGAIN_GP",
}


def compute_per_window_macro_nrmse(true_raw, pred_raw, eval_M, train_stds):
    """
    Per-window macro-NRMSE: for each window w, compute per-variable RMSE / sigma_j,train
    for variables with >=1 masked cell in window w, then average over those variables.
    """
    N_test, T, V = true_raw.shape
    out = np.zeros(N_test, dtype=np.float64)
    for w in range(N_test):
        var_nrmses = []
        for j in range(V):
            m_j = eval_M[w, :, j] > 0.5
            n_j = np.sum(m_j)
            if n_j > 0:
                rmse_j = np.sqrt(np.mean((pred_raw[w, m_j, j] - true_raw[w, m_j, j]) ** 2))
                var_nrmses.append(rmse_j / train_stds[TARGET_VARIABLES[j]])
        out[w] = float(np.mean(var_nrmses)) if var_nrmses else 0.0
    return out


def compute_gap_block_lengths_hours(eval_M):
    """
    For each masked cell (eval_M == 1), compute the total duration (in hours, dt=0.5)
    of the contiguous missing block it belongs to within each (window, variable).
    """
    N, T, V = eval_M.shape
    block_hours = np.zeros((N, T, V), dtype=np.float32)
    for w in range(N):
        for j in range(V):
            t = 0
            while t < T:
                if eval_M[w, t, j] > 0.5:
                    start = t
                    while t < T and eval_M[w, t, j] > 0.5:
                        t += 1
                    length_h = (t - start) * 0.5
                    block_hours[w, start:t, j] = length_h
                else:
                    t += 1
    return block_hours


def load_oda_gain_pred(ablation_id, site, scenario, seed, wb_test, test_m, test_r, test_c, test_tau, scaler, device):
    ckpt_path = f"checkpoints/experiments/{site}_{scenario}_{ablation_id}_seed{seed}.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ODAGAIN(ablation_id=ablation_id)
    gen_sd = {k[len("generator."):]: v for k, v in ckpt["model_state_dict"].items() if k.startswith("generator.")}
    model.generator.load_state_dict(gen_sd, strict=True)
    model.eval()
    model.to(device)

    test_z = wb_test.values * test_m
    with torch.no_grad():
        _, x_imp = model(
            torch.tensor(test_z, dtype=torch.float32, device=device),
            torch.tensor(test_m, dtype=torch.float32, device=device),
            r_hat=torch.tensor(test_r, dtype=torch.float32, device=device),
            c_hat=torch.tensor(test_c, dtype=torch.float32, device=device),
            tau=torch.tensor(test_tau, dtype=torch.float32, device=device),
        )
        pred_norm = x_imp.cpu().numpy()
    return scaler.inverse_transform(pred_norm)


def load_baseline_pred(b_name, site, scenario, seed, wb_test, test_m, test_r, scaler, device):
    prefix = BASELINE_FILE_PREFIX[b_name]
    ckpt_path = f"checkpoints/baselines/{prefix}_{site}_{scenario}_seed{seed}.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    if b_name == "BRITS":
        model = BRITS(input_dim=7, hidden_dim=128)
    elif b_name == "GRU-D":
        model = GRUD(input_dim=7, hidden_dim=128)
    elif b_name == "CWGAIN-GP":
        model = CWGAINGP(input_dim=7, hidden_dim=128)
    elif b_name == "GRUI-GAN":
        model = GRUIGAN(input_dim=7, hidden_dim=128)
    elif b_name == "SAITS":
        model = SAITS(input_dim=7, d_model=64, n_heads=4, n_layers=2)
    elif b_name == "CSDI":
        model = CSDIDiffusion(input_dim=7, hidden_dim=64, n_steps=20)
    else:
        raise ValueError(b_name)

    try:
        model.load_state_dict(ckpt["state_dict"], strict=True)
    except RuntimeError:
        model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()
    model.to(device)

    test_z = wb_test.values * test_m
    t_z = torch.tensor(test_z, dtype=torch.float32, device=device)
    t_m = torch.tensor(test_m, dtype=torch.float32, device=device)
    t_delta = torch.tensor(test_r, dtype=torch.float32, device=device)

    with torch.no_grad():
        if b_name == "BRITS":
            pred_norm = model(t_z, t_m, t_delta).cpu().numpy()
        elif b_name == "GRU-D":
            _, pred_imp = model(t_z, t_m, t_delta)
            pred_norm = pred_imp.cpu().numpy()
        elif b_name == "CWGAIN-GP":
            _, x_imp = model(t_z, t_m)
            pred_norm = x_imp.cpu().numpy()
        elif b_name == "GRUI-GAN":
            _, x_imp = model(t_z, t_m, t_delta)
            pred_norm = x_imp.cpu().numpy()
        elif b_name == "SAITS":
            _, x_imp = model(t_z, t_m)
            pred_norm = x_imp.cpu().numpy()
        elif b_name == "CSDI":
            torch.manual_seed(42 + seed)
            x_imp = model.sample_point_prediction(t_z, t_m, n_samples=50)
            pred_norm = x_imp.cpu().numpy()
    return scaler.inverse_transform(pred_norm)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    vault = MaskVault()

    # Prepare Tier-1 site datasets and Climatology imputers
    site_data = {}
    for site in TIER_1_SITES:
        ds = prepare_site_dataset(site)
        wb_te = extract_windows(ds.norm_splits["test"], window_length=336, is_test=True)
        clim = SeasonalClimatologyImputer()
        clim.fit(ds.raw_splits["train"])
        true_raw = ds.scaler.inverse_transform(wb_te.values)
        site_data[site] = {
            "ds": ds,
            "wb_te": wb_te,
            "scaler": ds.scaler,
            "true_raw": true_raw,
            "clim": clim,
        }
        print(f"Loaded {site}: {len(wb_te.values)} test windows")

    # Store per-window macro-NRMSE for Table VI: {(comp, site, scen, seed): array(N_w)}
    win_nrmse = {}
    # Also store A1 vs Climatology duration-binned errors
    dur_bins = [
        ("lt_6h", 0.0, 6.0, "left_inclusive_right_exclusive"),
        ("2_to_72h", 2.0, 72.0, "closed"),
        ("6_to_12h", 6.0, 12.0, "left_inclusive_right_exclusive"),
        ("12_to_24h", 12.0, 24.0, "left_inclusive_right_exclusive"),
        ("24_to_72h", 24.0, 72.0, "closed"),
        ("gt_72h", 72.0, 1e9, "right_only_strict_gt"),
        ("ge_168h", 168.0, 1e9, "ge"),
    ]
    a1_clim_rows = []

    for site in TIER_1_SITES:
        sd = site_data[site]
        wb_te = sd["wb_te"]
        scaler = sd["scaler"]
        true_raw = sd["true_raw"]
        clim = sd["clim"]
        N_test, T, V = wb_te.values.shape
        test_tau = wb_te.tau if wb_te.tau is not None else compute_temporal_context(wb_te.timestamps)

        for scen in SCENARIOS:
            for seed in SEEDS:
                test_m, test_M, _ = vault.get_test_masks(
                    site=site, scenario=scen, seed=seed, n_windows=N_test, T=T, V=V
                )
                # Split-continuous r_hat
                if wb_te.r_hat is not None:
                    test_r = wb_te.r_hat
                else:
                    max_end = max(e for s, e in wb_te.window_indices)
                    split_m = np.ones((max_end, V), dtype=np.float32)
                    for w, (s, e) in enumerate(wb_te.window_indices):
                        split_m[s:e] = test_m[w]
                    split_r = compute_split_run_length(split_m, dt=0.5, window_hours=168.0)
                    test_r = np.stack([split_r[s:e] for s, e in wb_te.window_indices], axis=0)
                test_c = compute_co_missing_depth(test_m, n_vars=V)

                # A4
                pred_a4 = load_oda_gain_pred("A4", site, scen, seed, wb_te, test_m, test_r, test_c, test_tau, scaler, device)
                win_nrmse[("ODA-GAIN (A4)", site, scen, seed)] = compute_per_window_macro_nrmse(
                    true_raw, pred_a4, test_M, scaler.std
                )

                # A0-BCE
                pred_a0 = load_oda_gain_pred("A0-BCE", site, scen, seed, wb_te, test_m, test_r, test_c, test_tau, scaler, device)
                win_nrmse[("A0-BCE", site, scen, seed)] = compute_per_window_macro_nrmse(
                    true_raw, pred_a0, test_M, scaler.std
                )

                # Learned baselines
                for b_name in ["BRITS", "GRU-D", "GRUI-GAN", "SAITS", "CSDI", "CWGAIN-GP"]:
                    pred_b = load_baseline_pred(b_name, site, scen, seed, wb_te, test_m, test_r, scaler, device)
                    win_nrmse[(b_name, site, scen, seed)] = compute_per_window_macro_nrmse(
                        true_raw, pred_b, test_M, scaler.std
                    )

                # A1 vs Climatology by gap duration
                pred_a1 = load_oda_gain_pred("A1", site, scen, seed, wb_te, test_m, test_r, test_c, test_tau, scaler, device)
                raw_masked = true_raw * test_m
                pred_clim = clim.impute(raw_masked, test_m, wb_te.timestamps)
                block_h = compute_gap_block_lengths_hours(test_M)

                for bin_name, lo, hi, mode in dur_bins:
                    if mode == "left_inclusive_right_exclusive":
                        sub_M = test_M * ((block_h >= lo) & (block_h < hi))
                    elif mode == "closed":
                        sub_M = test_M * ((block_h >= lo) & (block_h <= hi))
                    elif mode == "right_only_strict_gt":
                        sub_M = test_M * (block_h > lo)
                    elif mode == "ge":
                        sub_M = test_M * (block_h >= lo)
                    n_cells = int(np.sum(sub_M > 0.5))
                    if n_cells > 0:
                        m_a1 = compute_evaluation_metrics(true_raw, pred_a1, sub_M, train_stds=scaler.std)
                        m_cl = compute_evaluation_metrics(true_raw, pred_clim, sub_M, train_stds=scaler.std)
                        a1_clim_rows.append({
                            "site": site,
                            "scenario": scen,
                            "seed": seed,
                            "duration_bin": bin_name,
                            "n_masked_cells": n_cells,
                            "A1_macro_nrmse": m_a1["macro_average"]["nrmse"],
                            "Climatology_macro_nrmse": m_cl["macro_average"]["nrmse"],
                            "diff_Clim_minus_A1": m_cl["macro_average"]["nrmse"] - m_a1["macro_average"]["nrmse"],
                        })
            print(f"Completed {site} {scen}")

    # Build Table VI on per-window macro-NRMSE
    rows = []
    for scen in SCENARIOS:
        scen_results = []
        p_vals = []
        for b_name in COMPARATOR_NAMES:
            site_diffs = {}
            total_windows = 0
            for site in TIER_1_SITES:
                cand_vecs = [win_nrmse[("ODA-GAIN (A4)", site, scen, s)] for s in SEEDS]
                base_vecs = [win_nrmse[(b_name, site, scen, s)] for s in SEEDS]
                cand_mean = np.mean(np.stack(cand_vecs, axis=0), axis=0)
                base_mean = np.mean(np.stack(base_vecs, axis=0), axis=0)
                diff = base_mean - cand_mean  # positive = A4 has LOWER macro-NRMSE (better)
                site_diffs[site] = diff
                total_windows += len(diff)

            all_diffs = np.concatenate(list(site_diffs.values()))
            p_boot, (ci_l, ci_h), mean_d = hierarchical_site_bootstrap_test(
                site_diffs, n_resamples=10000, seed=42
            )
            w_stat, p_wilc = scipy_stats.wilcoxon(all_diffs, alternative="two-sided")
            d_val = compute_cohens_d(all_diffs)

            row_dict = {
                "scenario": scen,
                "baseline": b_name,
                "candidate": CANDIDATE,
                "n_physical_windows": total_windows,
                "n_site_clusters": len(site_diffs),
                "mean_diff_macro_NRMSE": round(mean_d, 4),
                "ci_95_low": round(ci_l, 4),
                "ci_95_high": round(ci_h, 4),
                "bootstrap_p": float(p_boot),
                "wilcoxon_stat": float(w_stat),
                "wilcoxon_p": float(p_wilc),
                "cohens_d": round(d_val, 4),
            }
            scen_results.append(row_dict)
            p_vals.append(float(p_boot))

        hb = holm_bonferroni_correction(p_vals, alpha=0.05)
        for r, h in zip(scen_results, hb):
            r["holm_bonferroni_alpha"] = round(h["adjusted_alpha"], 4)
            r["significant_05"] = bool(h["significant"])
            rows.append(r)

    df_out = pd.DataFrame(rows)
    df_out.to_csv("FINAL_STATISTICAL_RESULTS_50E_NRMSE.csv", index=False)
    print("\nSaved FINAL_STATISTICAL_RESULTS_50E_NRMSE.csv:")
    print(df_out[["scenario", "baseline", "mean_diff_macro_NRMSE", "ci_95_low", "ci_95_high", "bootstrap_p", "holm_bonferroni_alpha", "cohens_d", "significant_05"]].to_string(index=False))

    df_dur = pd.DataFrame(a1_clim_rows)
    df_dur.to_csv("results/a1_vs_climatology_by_duration.csv", index=False)
    print("\nSaved results/a1_vs_climatology_by_duration.csv:")
    summary = df_dur.groupby(["scenario", "duration_bin"])[["n_masked_cells", "A1_macro_nrmse", "Climatology_macro_nrmse", "diff_Clim_minus_A1"]].mean()
    print(summary.to_string())


if __name__ == "__main__":
    main()
