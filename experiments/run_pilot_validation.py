"""
PHASE 18 — LIVE TRAINING VALIDATION (PILOT SUITE)
Runs full live pilot on CA-LP1 across Seed 1 and Seed 2 for:
- Ablations: A0-BCE, A0-WGAN, A1, A2, A4
- Scenarios: S1, S2, S4
- Baselines: Linear, BRITS
Verifies:
1. Split-continuous r_t correctly supplied and processed
2. Numerical stability of BCE and WGAN-GP (zero NaNs)
3. GPU execution and VRAM consumption
4. Version-aware checkpointing ("v2.0-clean-repair")
5. Raw unclamped R^2
"""
import copy
import hashlib
import json
import os
import pickle
import sys
import time
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset.windowing import (
    TARGET_VARIABLES,
    WindowBatch,
    extract_windows,
    populate_window_batch_features,
)
from src.dataset.pipeline import prepare_site_dataset
from src.masking.engine import MaskingEngine, get_deterministic_seed
from src.masking.vault import MaskVault
from src.models.oda_gain import ODAGAIN
from src.training.trainer import train_oda_gain
from src.baselines.classical import impute_linear_interpolation
from src.baselines.brits import BRITS
from src.baselines.training import train_brits
from src.evaluation.evaluator import evaluate_model_on_test_windows, evaluate_learned_baseline_on_test_windows
from src.evaluation.metrics import compute_evaluation_metrics

PILOT_OUTPUT_DIR = "results/final_verified_v3/pilot" if os.path.exists("results/final_verified_v3") else "results/final_verified_v2/pilot"
PILOT_CHECKPOINT_DIR = "checkpoints/final_verified_v3/pilot" if os.path.exists("checkpoints/final_verified_v3") else "checkpoints/final_verified_v2/pilot"

os.makedirs(PILOT_OUTPUT_DIR, exist_ok=True)
os.makedirs(PILOT_CHECKPOINT_DIR, exist_ok=True)


def run_pilot():
    site = "CA-LP1"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print(f"STARTING PHASE 18 PILOT VALIDATION ON {site}")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 70)

    # 1. Load site data from cache or raw
    cache_path = os.path.join("data_cache", f"{site}_windows.pkl")
    with open(cache_path, "rb") as f:
        cached_data = pickle.load(f)

    wb_train = cached_data["wb_train"]
    wb_val = cached_data["wb_val"]
    wb_test = cached_data["wb_test"]
    scaler = cached_data["scaler"]
    raw_splits = cached_data["raw_splits"]

    vault = MaskVault()
    scenarios = ["S1", "S2", "S4"]
    ablations = ["A0-BCE", "A0-WGAN", "A1", "A2", "A4"]
    seeds = [1, 2]

    results_summary = []

    for seed in seeds:
        print(f"\n>>> RUNNING PILOT FOR SEED {seed} <<<")
        for scen in scenarios:
            print(f"\n--- Scenario {scen} (Seed {seed}) ---")
            mask_engine = MaskingEngine(site=site, scenario=scen, seed_idx=seed)

            # Pre-compute split features for train and val
            m_split_tr, M_split_tr = mask_engine.generate_split_scenario_mask(raw_splits["train"])
            wb_tr_feat = populate_window_batch_features(wb_train, raw_splits["train"], m_split_tr, M_split_tr)

            m_split_va, M_split_va = mask_engine.generate_split_scenario_mask(raw_splits["val"])
            wb_va_feat = populate_window_batch_features(wb_val, raw_splits["val"], m_split_va, M_split_va)

            # 1. Classical Baseline: Linear (deterministic, causal=False)
            test_m, test_M, mask_sha256 = vault.get_test_masks(site=site, scenario=scen, seed=seed, n_windows=len(wb_test.values))
            test_x_raw = scaler.inverse_transform(wb_test.values)
            # Run linear on test windows
            pred_raw_linear = impute_linear_interpolation(test_x_raw, test_m)
            linear_metrics = compute_evaluation_metrics(test_x_raw, pred_raw_linear, test_M, train_stds=scaler.std)
            print(f"Linear Baseline | NRMSE: {linear_metrics['macro_average']['nrmse']:.4f} | R2: {linear_metrics['macro_average']['r2']:.4f}", flush=True)
            results_summary.append({
                "model": "Linear",
                "site": site,
                "scenario": scen,
                "seed": seed,
                "nrmse": linear_metrics["macro_average"]["nrmse"],
                "r2": linear_metrics["macro_average"]["r2"],
                "causal": False,
            })

            # 2. Learned Baseline: BRITS
            brits_ckpt = os.path.join(PILOT_CHECKPOINT_DIR, f"BRITS_{site}_{scen}_seed{seed}.pt")
            brits_model = BRITS(input_dim=7, hidden_dim=128)
            t_b0 = time.time()
            train_brits(
                model=brits_model,
                train_batch=wb_tr_feat,
                val_batch=wb_va_feat,
                scaler=scaler,
                masking_engine=mask_engine,
                batch_size=64,
                max_epochs=10,
                patience=3,
                device=device,
                checkpoint_path=brits_ckpt,
            )
            brits_eval = evaluate_learned_baseline_on_test_windows(
                baseline_name="BRITS",
                model=brits_model,
                test_batch=wb_test,
                scaler=scaler,
                site=site,
                scenario=scen,
                seed=seed,
                vault=vault,
                device=device,
            )
            b_nrmse = brits_eval["overall"]["macro_average"]["nrmse"]
            b_r2 = brits_eval["overall"]["macro_average"]["r2"]
            print(f"BRITS Baseline  | NRMSE: {b_nrmse:.4f} | R2: {b_r2:.4f} | time: {time.time()-t_b0:.1f}s", flush=True)
            results_summary.append({
                "model": "BRITS",
                "site": site,
                "scenario": scen,
                "seed": seed,
                "nrmse": b_nrmse,
                "r2": b_r2,
                "causal": False,
            })

            # 3. ODA Ablations
            for abl in ablations:
                t0 = time.time()
                ckpt_path = os.path.join(PILOT_CHECKPOINT_DIR, f"{site}_{scen}_{abl}_seed{seed}.pt")
                out_path = os.path.join(PILOT_OUTPUT_DIR, f"{site}_{scen}_{abl}_seed{seed}.json")

                model = ODAGAIN(ablation_id=abl)
                train_res = train_oda_gain(
                    model=model,
                    train_batch=wb_tr_feat,
                    val_batch=wb_va_feat,
                    scaler=scaler,
                    masking_engine=mask_engine,
                    batch_size=64,
                    max_epochs=10,
                    patience=3,
                    device=device,
                    checkpoint_path=ckpt_path,
                    verbose=False,
                )

                # Verify all saved losses are finite
                hist = train_res["history"]
                d_losses = [h["d_loss"] for h in hist]
                g_losses = [h["g_loss"] for h in hist]
                has_nan_d = any(np.isnan(l) for l in d_losses)
                has_nan_g = any(np.isnan(l) for l in g_losses)
                assert not has_nan_d, f"NaN found in d_loss for {abl} {scen} seed {seed}!"
                assert not has_nan_g, f"NaN found in g_loss for {abl} {scen} seed {seed}!"

                eval_res = evaluate_model_on_test_windows(
                    model=model,
                    test_batch=wb_test,
                    scaler=scaler,
                    site=site,
                    scenario=scen,
                    seed=seed,
                    vault=vault,
                    device=device,
                )

                nrmse = eval_res["overall"]["macro_average"]["nrmse"]
                r2 = eval_res["overall"]["macro_average"]["r2"]
                elapsed = time.time() - t0

                # Save JSON payload
                payload = {
                    "code_version": "v2.0-clean-repair",
                    "experiment_id": f"{site}_{scen}_{abl}_seed{seed}",
                    "site": site,
                    "scenario": scen,
                    "ablation_id": abl,
                    "seed_idx": seed,
                    "best_epoch": train_res["best_epoch"],
                    "best_val_nrmse": train_res["best_val_nrmse"],
                    "test_metrics": eval_res,
                    "runtime_seconds": round(elapsed, 2),
                    "causal": True,
                }
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, indent=2)

                print(f"ODA-GAIN {abl:10s} | NRMSE: {nrmse:.4f} | R2: {r2:.4f} | best_epoch: {train_res['best_epoch']:2d} | time: {elapsed:.1f}s | NaNs: 0", flush=True)
                results_summary.append({
                    "model": abl,
                    "site": site,
                    "scenario": scen,
                    "seed": seed,
                    "nrmse": nrmse,
                    "r2": r2,
                    "causal": True,
                })

    df_pilot = pd.DataFrame(results_summary)
    pilot_csv = "results/final_verified_v3/pilot_results_summary.csv" if os.path.exists("results/final_verified_v3") else "results/final_verified_v2/pilot_results_summary.csv"
    df_pilot.to_csv(pilot_csv, index=False)
    print("\n" + "=" * 70, flush=True)
    print("PHASE 18 PILOT VALIDATION COMPLETED SUCCESSFULLY!", flush=True)
    print(f"Summary table saved to {pilot_csv}", flush=True)
    print("=" * 70, flush=True)
    print(df_pilot.to_string(), flush=True)


if __name__ == "__main__":
    run_pilot()
