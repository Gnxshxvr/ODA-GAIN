"""
MDS (Marginal Distribution Sampling) Full Benchmark Evaluation Runner
Following Reichstein et al. (2005).

Evaluates the retrospective MDS baseline across:
- 3 Tier-1 AmeriFlux Sites: CA-LP1, US-Me6, US-UMB
- 4 Outage Scenarios: S1 (MCAR), S2 (Block), S3 (Sensor Outage), S4 (Co-Missing)
- 5 MaskVault Evaluation Seeds: 1, 2, 3, 4, 5
Total: 3 x 4 x 5 = 60 complete experimental runs.

Operates strictly in raw physical units against frozen MaskVault evaluation masks.
Zero modifications to ODA-GAIN models, checkpoints, or masks.
"""
import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.baselines.mds import impute_mds
from src.dataset.loader import LOCKED_SITES, TARGET_VARIABLES
from src.dataset.pipeline import prepare_site_dataset
from src.dataset.windowing import extract_windows
from src.evaluation.metrics import compute_evaluation_metrics
from src.masking.vault import MaskVault

TIER_1_SITES = ["CA-LP1", "US-Me6", "US-UMB"]
SCENARIOS = ["S1", "S2", "S3", "S4"]
SEEDS = [1, 2, 3, 4, 5]


def evaluate_single_mds_run(
    site: str,
    scenario: str,
    seed: int,
    vault: MaskVault,
    window_len: int = 336,
) -> Tuple[Dict, Dict, str]:
    """Runs MDS on a single (site, scenario, seed) tuple."""
    # 1. Dataset loading & extraction
    ds = prepare_site_dataset(site)
    wb_test = extract_windows(ds.norm_splits["test"], window_length=window_len, is_test=True)

    N_test, T, V = wb_test.values.shape

    # 2. Retrieve bitwise-identical frozen test masks from MaskVault
    test_m, test_M, mask_sha256 = vault.get_test_masks(
        site=site,
        scenario=scenario,
        seed=seed,
        n_windows=N_test,
        T=T,
        V=V,
    )

    # 3. Convert to physical units
    true_raw = ds.scaler.inverse_transform(wb_test.values)
    train_stds = ds.scaler.std
    raw_train = ds.raw_splits["train"]
    train_medians = {
        v: float(raw_train[v].dropna().median())
        for v in TARGET_VARIABLES
    }

    # 4. Impute via MDS (retrospective search across ±7d and ±14d)
    imputed_raw, mds_stats = impute_mds(
        values_batch=true_raw,
        mask_batch=test_m,
        timestamps=wb_test.timestamps,
        fallback_medians=train_medians,
    )

    # 5. Compute standard metrics on artificially masked evaluation cells strictly
    metrics = compute_evaluation_metrics(
        y_true=true_raw,
        y_pred=imputed_raw,
        M_mask=test_M,
        train_stds=train_stds,
    )

    return metrics, mds_stats, mask_sha256


def run_all_mds(output_csv: str = "results/mds_results.csv", output_dir: str = "results/baselines"):
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    vault = MaskVault()
    all_records = []

    print("=================================================================")
    print("STARTING COMPLETE MDS RETROSPECTIVE BENCHMARK EVALUATION")
    print(f"Sites: {TIER_1_SITES}")
    print(f"Scenarios: {SCENARIOS}")
    print(f"Seeds: {SEEDS}")
    print("=================================================================\n")

    t_start = time.time()
    count = 0

    for site in TIER_1_SITES:
        for scenario in SCENARIOS:
            for seed in SEEDS:
                count += 1
                t0 = time.time()
                metrics, stats, mask_sha256 = evaluate_single_mds_run(
                    site=site,
                    scenario=scenario,
                    seed=seed,
                    vault=vault,
                )
                elapsed = time.time() - t0

                macro = metrics["macro_average"]
                record = {
                    "site": site,
                    "scenario": scenario,
                    "seed": seed,
                    "mask_sha256": mask_sha256,
                    "macro_mae": macro["mae"],
                    "macro_rmse": macro["rmse"],
                    "macro_nrmse": macro["nrmse"],
                    "macro_r2": macro["r2"],
                    "coverage_pct": stats["coverage_pct"],
                    "total_missing_cells": stats["total_target_cells"],
                    "successfully_imputed": stats["successfully_imputed"],
                    "unresolved": stats["unresolved"],
                    "tier_1_strict_met_7d": stats["tier_counts"]["tier_1_strict_met_7d"],
                    "tier_2_sw_hour_7d": stats["tier_counts"]["tier_2_sw_hour_7d"],
                    "tier_3_mdv_7d": stats["tier_counts"]["tier_3_mdv_7d"],
                    "tier_4_strict_met_14d": stats["tier_counts"]["tier_4_strict_met_14d"],
                    "tier_5_sw_hour_14d": stats["tier_counts"]["tier_5_sw_hour_14d"],
                    "tier_6_mdv_14d": stats["tier_counts"]["tier_6_mdv_14d"],
                    "runtime_sec": round(elapsed, 2),
                }
                # Per-variable NRMSE
                for v in TARGET_VARIABLES:
                    record[f"{v}_nrmse"] = metrics[v]["nrmse"]
                    record[f"{v}_r2"] = metrics[v]["r2"]

                all_records.append(record)

                print(
                    f"[{count:2d}/60] {site} | {scenario} | Seed {seed} | "
                    f"NRMSE: {macro['nrmse']:.4f} | R2: {macro['r2']:.4f} | "
                    f"Coverage: {stats['coverage_pct']:.1f}% | ({elapsed:.2f}s)"
                )

                # Save individual run JSON
                json_payload = {
                    "baseline": "MDS (Marginal Distribution Sampling)",
                    "classification": "RETROSPECTIVE (Non-causal, lookahead window ±7d/±14d)",
                    "site": site,
                    "scenario": scenario,
                    "seed": seed,
                    "mask_sha256": mask_sha256,
                    "metrics": metrics,
                    "mds_stats": stats,
                }
                json_path = os.path.join(output_dir, f"mds_{site}_{scenario}_seed{seed}.json")
                with open(json_path, "w", encoding="utf-8") as f:
                    json.dump(json_payload, f, indent=2)

    total_time = time.time() - t_start
    df_all = pd.DataFrame(all_records)
    df_all.to_csv(output_csv, index=False)
    print(f"\nSaved all 60 detailed MDS evaluation rows to: {output_csv}")
    print(f"Total benchmark time: {total_time:.2f} seconds ({total_time / 60:.2f} minutes)\n")

    # Display Macro Summary across Scenarios (mean across 3 sites and 5 seeds)
    summary = df_all.groupby(["scenario"])[["macro_nrmse", "macro_mae", "macro_rmse", "macro_r2", "coverage_pct"]].mean().reset_index()
    print("=== SUMMARY MDS PERFORMANCE BY SCENARIO (Mean across Tier-1 Sites & Seeds) ===")
    print(summary.to_string(index=False))

    return df_all


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run MDS Benchmark")
    parser.add_argument("--csv_out", type=str, default="results/mds_results.csv")
    parser.add_argument("--dir_out", type=str, default="results/baselines")
    args = parser.parse_args()

    run_all_mds(output_csv=args.csv_out, output_dir=args.dir_out)
