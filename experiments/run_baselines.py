"""
Classical Baseline comparison runner per Phase 13 & 14.
Runs classical imputation methods on bitwise-identical MaskVault test masks.
"""
import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.baselines.classical import (
    SeasonalClimatologyImputer,
    impute_cubic_spline,
    impute_knn,
    impute_linear_interpolation,
    impute_locf,
    impute_median,
    impute_mice,
)
from src.dataset.loader import LOCKED_SITES, TARGET_VARIABLES
from src.dataset.pipeline import prepare_site_dataset
from src.dataset.windowing import extract_windows
from src.evaluation.metrics import compute_evaluation_metrics
from src.masking.vault import MaskVault


def main():
    parser = argparse.ArgumentParser(description="Run Classical Baseline Imputations")
    parser.add_argument("--site", type=str, default="CA-LP1", choices=LOCKED_SITES)
    parser.add_argument("--scenario", type=str, default="S4", choices=["S1", "S2", "S3", "S4"])
    parser.add_argument("--seed", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--window_len", type=int, default=336)
    parser.add_argument("--output_dir", type=str, default="results/baselines")
    parser.add_argument("--smoke", action="store_true", help="Run quick smoke test on first 5 windows")
    parser.add_argument("--allow-overwrite-frozen", action="store_true", help="Explicitly permit overwriting frozen publication artifacts")
    args = parser.parse_args()

    norm_out = os.path.normpath(args.output_dir).replace("\\", "/")
    if ("results/baselines" in norm_out or "results/experiments" in norm_out) and not args.allow_overwrite_frozen:
        raise RuntimeError(
            f"REFUSAL: Target directory '{args.output_dir}' contains frozen publication artifacts. "
            "To prevent accidental overwriting of frozen benchmark results, direct execution is protected. "
            "Pass --allow-overwrite-frozen if you deliberately intend to overwrite."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Running Classical Baselines on site={args.site}, scenario={args.scenario}, seed={args.seed}")

    # 1. Dataset loading & splitting
    ds = prepare_site_dataset(args.site)
    wb_test = extract_windows(ds.norm_splits["test"], window_length=args.window_len, is_test=True)

    if args.smoke:
        wb_test_vals = wb_test.values[:5]
        wb_test_ts = wb_test.timestamps[:5]
    else:
        wb_test_vals = wb_test.values
        wb_test_ts = wb_test.timestamps

    N_test, T, V = wb_test_vals.shape

    # 2. Retrieve bitwise-identical test masks from MaskVault
    vault = MaskVault()
    test_m, test_M, mask_sha256 = vault.get_test_masks(
        site=args.site,
        scenario=args.scenario,
        seed=args.seed,
        n_windows=N_test,
        T=T,
        V=V,
    )

    true_raw = ds.scaler.inverse_transform(wb_test_vals)
    train_stds = ds.scaler.std
    raw_train = ds.raw_splits["train"]

    train_medians = {
        v: float(raw_train[v].dropna().median())
        for v in TARGET_VARIABLES
    }

    results = {}
    print("Evaluating Median...")
    results["median"] = compute_evaluation_metrics(true_raw, impute_median(true_raw, test_m, train_medians), test_M, train_stds)

    print("Evaluating LOCF...")
    results["locf"] = compute_evaluation_metrics(true_raw, impute_locf(true_raw, test_m, train_medians), test_M, train_stds)

    print("Evaluating Linear Interpolation...")
    results["linear"] = compute_evaluation_metrics(true_raw, impute_linear_interpolation(true_raw, test_m, train_medians), test_M, train_stds)

    print("Evaluating Cubic Spline...")
    results["spline"] = compute_evaluation_metrics(true_raw, impute_cubic_spline(true_raw, test_m, train_medians), test_M, train_stds)

    print("Evaluating Seasonal Climatology...")
    clim = SeasonalClimatologyImputer()
    clim.fit(raw_train)
    results["climatology"] = compute_evaluation_metrics(true_raw, clim.impute(true_raw, test_m, wb_test_ts), test_M, train_stds)

    print("Evaluating kNN (k=5)...")
    results["knn_5"] = compute_evaluation_metrics(true_raw, impute_knn(true_raw, test_m, n_neighbors=5, train_medians=train_medians), test_M, train_stds)

    print("Evaluating MICE...")
    results["mice"] = compute_evaluation_metrics(true_raw, impute_mice(true_raw, test_m, max_iter=10, train_medians=train_medians), test_M, train_stds)

    summary_rows = []
    for model_name, m_dict in results.items():
        macro = m_dict["macro_average"]
        summary_rows.append({
            "model": model_name,
            "macro_nrmse": macro["nrmse"],
            "macro_mae": macro["mae"],
            "macro_rmse": macro["rmse"],
            "macro_r2": macro["r2"],
        })
    df_summary = pd.DataFrame(summary_rows).sort_values("macro_nrmse")
    print("\n=== Classical Baseline Summary ===")
    print(df_summary.to_string(index=False))

    payload = {
        "site": args.site,
        "scenario": args.scenario,
        "seed_idx": args.seed,
        "mask_sha256": mask_sha256,
        "n_test_windows": N_test,
        "baselines": results,
    }

    out_file = os.path.join(args.output_dir, f"classical_{args.site}_{args.scenario}_seed{args.seed}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nClassical baseline results saved to {out_file}")


if __name__ == "__main__":
    main()
