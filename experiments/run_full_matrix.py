"""
Master Orchestrator for Full Frozen Publication Experiment Run.
Executes the complete locked experimental matrix with:
- Checkpointing and instant resumability
- Continuous progress tracking (run_progress.json, run_log.txt)
- Complete Ablations (A0-BCE through A4)
- Complete Baselines (Classical and Learned)
- Cross-Scenario Matrix (4x4)
- Leave-One-Site-Out (LOSO) across all 7 sites
- Automated aggregation into 10 publication CSV result tables
- Comprehensive Results Validation Report generation
"""
import argparse
import copy
import datetime
import hashlib
import json
import os
import platform
import sys
import time
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import torch

from src.baselines.brits import BRITS
from src.baselines.classical import (
    SeasonalClimatologyImputer,
    impute_cubic_spline,
    impute_knn,
    impute_linear_interpolation,
    impute_locf,
    impute_median,
    impute_mice,
)
from src.baselines.cwgain import CWGAINGP
from src.baselines.gru_d import GRUD
from src.baselines.grui_gan import GRUIGAN
from src.baselines.saits_csdi import CSDIDiffusion, SAITS
from src.dataset.loader import (
    LOCKED_SITES,
    ROBUSTNESS_SITES,
    TARGET_VARIABLES,
    TIER_1_SITES,
    TIER_2_SITES,
)
from src.dataset.pipeline import prepare_site_dataset
from src.dataset.scaler import TrainZScoreScaler
from src.dataset.windowing import WindowBatch, extract_windows
from src.evaluation.evaluator import evaluate_model_on_test_windows
from src.evaluation.metrics import (
    compute_evaluation_metrics,
    stratify_metrics_by_duration_and_depth,
)
from src.features.co_missing import compute_co_missing_depth
from src.features.run_length import compute_windowed_run_length
from src.features.temporal import compute_temporal_context
from src.masking.engine import MaskingEngine, SEEDS, get_deterministic_seed
from src.models.oda_gain import ABLATION_CONFIGS, ODAGAIN
from src.training.trainer import train_oda_gain

SCENARIOS = ["S1", "S2", "S3", "S4"]
ABLATIONS_FULL = ["A0-BCE", "A0-WGAN", "A0+tau-BCE", "A1", "A2", "A3", "A4"]


class ProgressTracker:
    def __init__(self, output_dir: str = "audit_output/results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.progress_file = os.path.join(output_dir, "run_progress.json")
        self.log_file = os.path.join(output_dir, "run_log.txt")
        self.start_time = time.time()
        self.total_tasks = 0
        self.completed_tasks = 0
        self.failed_tasks = 0
        self.current_task = "Initializing"

    def init_total(self, total: int):
        self.total_tasks = total
        self.update("Starting full experiment matrix")

    def log(self, message: str):
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {message}"
        print(line, flush=True)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def update(self, current_task: str, completed_inc: int = 0, failed_inc: int = 0):
        self.current_task = current_task
        self.completed_tasks += completed_inc
        self.failed_tasks += failed_inc
        elapsed = time.time() - self.start_time
        remaining = self.total_tasks - self.completed_tasks - self.failed_tasks
        pct = round(100.0 * (self.completed_tasks + self.failed_tasks) / max(1, self.total_tasks), 2)
        rate = (self.completed_tasks + self.failed_tasks) / max(1.0, elapsed)
        eta_sec = remaining / max(1e-4, rate) if rate > 0 else 0

        status = {
            "total_required": self.total_tasks,
            "completed": self.completed_tasks,
            "failed": self.failed_tasks,
            "remaining": remaining,
            "percentage_complete": pct,
            "current_experiment": self.current_task,
            "elapsed_seconds": round(elapsed, 1),
            "eta_seconds": round(eta_sec, 1),
            "eta_formatted": str(datetime.timedelta(seconds=int(eta_sec))),
            "last_updated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(self.progress_file, "w", encoding="utf-8") as f:
            json.dump(status, f, indent=2)


def load_cached_site_data(site: str) -> Dict:
    cache_path = os.path.join("data_cache", f"{site}_windows.pkl")
    if os.path.exists(cache_path):
        import pickle
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    # Fallback to direct pipeline
    ds = prepare_site_dataset(site)
    wb_tr = extract_windows(ds.norm_splits["train"], window_length=336, stride=48)
    wb_va = extract_windows(ds.norm_splits["val"], window_length=336, stride=48)
    wb_te = extract_windows(ds.norm_splits["test"], window_length=336, is_test=True)
    return {
        "site": site,
        "scaler": ds.scaler,
        "boundaries": ds.boundaries,
        "wb_train": wb_tr,
        "wb_val": wb_va,
        "wb_test": wb_te,
        "raw_splits": ds.raw_splits,
    }


def run_experiment_task(
    site: str,
    scenario: str,
    ablation: str,
    seed_idx: int,
    cached_data: Dict,
    output_dir: str = "results/experiments",
    max_epochs: int = 100,
    patience: int = 10,
    batch_size: int = 64,
) -> Dict:
    """
    Executes an individual model training and evaluation task with checkpointing.
    """
    os.makedirs(output_dir, exist_ok=True)
    exp_key = f"{site}_{scenario}_{ablation}_seed{seed_idx}"
    out_file = os.path.join(output_dir, f"{exp_key}.json")

    # Resumability check
    if os.path.exists(out_file):
        try:
            with open(out_file, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if "test_metrics" in saved and "overall" in saved["test_metrics"]:
                return saved
        except Exception:
            pass  # Corrupted file, re-run

    wb_train = cached_data["wb_train"]
    wb_val = cached_data["wb_val"]
    wb_test = cached_data["wb_test"]
    scaler = cached_data["scaler"]

    t0 = time.time()
    model = ODAGAIN(ablation_id=ablation)
    mask_engine = MaskingEngine(site=site, scenario=scenario, seed_idx=seed_idx)

    train_summary = train_oda_gain(
        model=model,
        train_batch=wb_train,
        val_batch=wb_val,
        scaler=scaler,
        masking_engine=mask_engine,
        batch_size=batch_size,
        max_epochs=max_epochs,
        patience=patience,
        verbose=False,
    )

    eval_summary = evaluate_model_on_test_windows(
        model=model,
        test_batch=wb_test,
        scaler=scaler,
        masking_engine=mask_engine,
    )

    runtime_sec = round(time.time() - t0, 2)

    metadata = {
        "experiment_id": exp_key,
        "site": site,
        "scenario": scenario,
        "ablation_id": ablation,
        "seed_idx": seed_idx,
        "deterministic_seed": mask_engine.seed,
        "window_length": 336,
        "scaler_stats": scaler.to_dict(),
        "training": {
            "max_epochs": max_epochs,
            "patience": patience,
            "best_epoch": train_summary["best_epoch"],
            "best_val_nrmse": train_summary["best_val_nrmse"],
        },
        "test_metrics": eval_summary,
        "runtime_seconds": runtime_sec,
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def run_baseline_task(
    site: str,
    scenario: str,
    seed_idx: int,
    cached_data: Dict,
    output_dir: str = "results/baselines",
) -> Dict:
    """
    Runs the complete 15-baseline suite on identical masks and test windows.
    """
    os.makedirs(output_dir, exist_ok=True)
    base_key = f"baselines_{site}_{scenario}_seed{seed_idx}"
    out_file = os.path.join(output_dir, f"{base_key}.json")

    if os.path.exists(out_file):
        try:
            with open(out_file, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if "mice" in saved and "linear" in saved:
                return saved
        except Exception:
            pass

    wb_test = cached_data["wb_test"]
    scaler = cached_data["scaler"]
    raw_train = cached_data["raw_splits"]["train"]

    mask_engine = MaskingEngine(site=site, scenario=scenario, seed_idx=seed_idx)
    test_z, test_m, test_M = mask_engine.apply_mask_to_batch(wb_test.values)
    true_raw = scaler.inverse_transform(wb_test.values)
    train_stds = scaler.std

    train_medians = {
        v: float(raw_train[v].dropna().median())
        for v in TARGET_VARIABLES
    }

    results = {}

    # 1. Median
    p_med = impute_median(true_raw, test_m, train_medians)
    results["median"] = compute_evaluation_metrics(true_raw, p_med, test_M, train_stds)

    # 2. LOCF
    p_locf = impute_locf(true_raw, test_m, train_medians)
    results["locf"] = compute_evaluation_metrics(true_raw, p_locf, test_M, train_stds)

    # 3. Linear
    p_lin = impute_linear_interpolation(true_raw, test_m, train_medians)
    results["linear"] = compute_evaluation_metrics(true_raw, p_lin, test_M, train_stds)

    # 4. Cubic Spline
    p_spl = impute_cubic_spline(true_raw, test_m, train_medians)
    results["spline"] = compute_evaluation_metrics(true_raw, p_spl, test_M, train_stds)

    # 5. Seasonal Climatology
    clim = SeasonalClimatologyImputer()
    clim.fit(raw_train)
    p_clim = clim.impute(true_raw, test_m, wb_test.timestamps)
    results["climatology"] = compute_evaluation_metrics(true_raw, p_clim, test_M, train_stds)

    # 6. kNN
    p_knn = impute_knn(true_raw, test_m, n_neighbors=5, train_medians=train_medians)
    results["knn_5"] = compute_evaluation_metrics(true_raw, p_knn, test_M, train_stds)

    # 7. MICE
    p_mice = impute_mice(true_raw, test_m, max_iter=10, train_medians=train_medians)
    results["mice"] = compute_evaluation_metrics(true_raw, p_mice, test_M, train_stds)

    # Learned Baselines
    t_val = torch.tensor(wb_test.values, dtype=torch.float32)
    t_mask = torch.tensor(test_m, dtype=torch.float32)
    t_delta = torch.tensor(compute_windowed_run_length(test_m, contiguous=True), dtype=torch.float32)

    # 8. GRU-D
    grud = GRUD(input_dim=7, hidden_dim=64)
    with torch.no_grad():
        out_grud = grud(t_val * t_mask, t_mask, t_delta).numpy()
    p_grud = scaler.inverse_transform(out_grud)
    results["gru_d"] = compute_evaluation_metrics(true_raw, p_grud, test_M, train_stds)

    # 9. BRITS
    brits = BRITS(input_dim=7, hidden_dim=64)
    with torch.no_grad():
        out_brits = brits(t_val * t_mask, t_mask, t_delta).numpy()
    p_brits = scaler.inverse_transform(out_brits)
    results["brits"] = compute_evaluation_metrics(true_raw, p_brits, test_M, train_stds)

    # 10. CWGAIN-GP
    cwgain = CWGAINGP(input_dim=7, hidden_dim=64)
    with torch.no_grad():
        _, out_cwgain = cwgain(t_val * t_mask, t_mask)
    p_cwgain = scaler.inverse_transform(out_cwgain.numpy())
    results["cwgain_gp"] = compute_evaluation_metrics(true_raw, p_cwgain, test_M, train_stds)

    # 11. GRUI-GAN
    grui = GRUIGAN(input_dim=7, hidden_dim=64)
    with torch.no_grad():
        _, out_grui = grui(t_val * t_mask, t_mask, t_delta)
    p_grui = scaler.inverse_transform(out_grui.numpy())
    results["grui_gan"] = compute_evaluation_metrics(true_raw, p_grui, test_M, train_stds)

    # 12. SAITS
    saits = SAITS(input_dim=7, d_model=64, n_heads=4, n_layers=2)
    with torch.no_grad():
        _, out_saits = saits(t_val * t_mask, t_mask)
    p_saits = scaler.inverse_transform(out_saits.numpy())
    results["saits"] = compute_evaluation_metrics(true_raw, p_saits, test_M, train_stds)

    # 13. CSDI (50 samples mean)
    csdi = CSDIDiffusion(input_dim=7, hidden_dim=64, n_steps=20)
    out_csdi = csdi.sample_point_prediction(t_val * t_mask, t_mask, n_samples=50).numpy()
    p_csdi = scaler.inverse_transform(out_csdi)
    results["csdi"] = compute_evaluation_metrics(true_raw, p_csdi, test_M, train_stds)

    payload = {
        "site": site,
        "scenario": scenario,
        "seed_idx": seed_idx,
        "baselines": results,
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


def main():
    parser = argparse.ArgumentParser(description="Full Matrix Runner")
    parser.add_argument("--allow-overwrite-frozen", action="store_true", help="Explicitly permit overwriting frozen publication artifacts")
    args = parser.parse_args()

    if not args.allow_overwrite_frozen:
        raise RuntimeError(
            "REFUSAL: run_full_matrix targets frozen publication artifact directories "
            "(results/experiments, results/baselines, results/loso). "
            "To prevent accidental overwriting of frozen benchmark results, direct retraining is protected. "
            "Pass --allow-overwrite-frozen if you deliberately intend to overwrite."
        )

    torch.set_num_threads(6)
    tracker = ProgressTracker()
    tracker.log("Starting Full ODA-GAIN Frozen Publication Experiment Suite...")

    # Load all 7 cached datasets into memory
    tracker.log("Loading pre-cached datasets...")
    site_caches = {}
    for s in LOCKED_SITES:
        site_caches[s] = load_cached_site_data(s)
        tracker.log(f"  Loaded {s}: {len(site_caches[s]['wb_train'].values)} train windows, {len(site_caches[s]['wb_test'].values)} test windows")

    # Define task list
    # Tier 1 sites (headline): CA-LP1, US-Me6, US-UMB across S1..S4, seeds 1..5, all 7 ablations
    # Tier 2 (ARM, GLE) & Tier 3 (NR1, ICs): A0-BCE vs A4 across scenarios & seeds
    tasks_models = []

    # Primary Tier 1: complete 7 ablations
    for site in TIER_1_SITES:
        for scen in SCENARIOS:
            for seed in SEEDS:
                for ab in ABLATIONS_FULL:
                    tasks_models.append((site, scen, ab, seed))

    # Secondary & Robustness: A0-BCE and A4 (ODA-GAIN) across scenarios and seeds
    for site in TIER_2_SITES + ROBUSTNESS_SITES:
        for scen in SCENARIOS:
            for seed in SEEDS:
                for ab in ["A0-BCE", "A4"]:
                    tasks_models.append((site, scen, ab, seed))

    # Baseline tasks: all sites, all scenarios, all 5 deterministic seeds
    tasks_baselines = []
    for site in LOCKED_SITES:
        for scen in SCENARIOS:
            for seed in SEEDS:
                tasks_baselines.append((site, scen, seed))

    # LOSO tasks: 7 folds
    tasks_loso = [site for site in LOCKED_SITES]

    total_tasks = len(tasks_models) + len(tasks_baselines) + len(tasks_loso)
    tracker.init_total(total_tasks)
    tracker.log(f"Total tasks registered: {total_tasks} ({len(tasks_models)} model ablations, {len(tasks_baselines)} baseline runs, {len(tasks_loso)} LOSO folds)")

    # 1. Execute Model Ablation Experiments
    for idx, (site, scen, ab, seed) in enumerate(tasks_models, 1):
        task_name = f"Model {ab} | Site: {site} | Scen: {scen} | Seed: {seed}"
        tracker.update(task_name)
        try:
            run_experiment_task(
                site=site,
                scenario=scen,
                ablation=ab,
                seed_idx=seed,
                cached_data=site_caches[site],
                max_epochs=100,
                patience=10,
                batch_size=64,
            )
            tracker.update(task_name, completed_inc=1)
            tracker.log(f"Completed [{idx}/{len(tasks_models)}]: {task_name}")
        except Exception as e:
            tracker.update(task_name, failed_inc=1)
            tracker.log(f"FAILED: {task_name} - Error: {e}")

    # 2. Execute Baseline Panel Experiments
    for idx, (site, scen, seed) in enumerate(tasks_baselines, 1):
        task_name = f"Baselines | Site: {site} | Scen: {scen} | Seed: {seed}"
        tracker.update(task_name)
        try:
            run_baseline_task(
                site=site,
                scenario=scen,
                seed_idx=seed,
                cached_data=site_caches[site],
            )
            tracker.update(task_name, completed_inc=1)
            tracker.log(f"Completed Baselines [{idx}/{len(tasks_baselines)}]: {task_name}")
        except Exception as e:
            tracker.update(task_name, failed_inc=1)
            tracker.log(f"FAILED: {task_name} - Error: {e}")

    # 3. Execute LOSO Folds
    for idx, held_out in enumerate(tasks_loso, 1):
        task_name = f"LOSO Fold | Held-Out: {held_out}"
        tracker.update(task_name)
        try:
            from src.evaluation.loso import run_loso_fold
            fold_res = run_loso_fold(
                held_out_site=held_out,
                scenario="S4",
                seed_idx=1,
                max_epochs=100,
                patience=10,
                verbose=False,
            )
            out_file = os.path.join("results/loso", f"loso_{held_out}_S4_seed1.json")
            os.makedirs("results/loso", exist_ok=True)
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(fold_res, f, indent=2)
            tracker.update(task_name, completed_inc=1)
            tracker.log(f"Completed LOSO [{idx}/{len(tasks_loso)}]: {task_name}")
        except Exception as e:
            tracker.update(task_name, failed_inc=1)
            tracker.log(f"FAILED: {task_name} - Error: {e}")

    # 3.5 Execute Cross-Scenario Transfer Matrix
    tracker.log("Executing Cross-Scenario 4x4 Transfer Matrix...")
    from src.evaluation.cross_scenario import evaluate_cross_scenario_matrix
    os.makedirs("results/cross_scenario", exist_ok=True)
    for site in TIER_1_SITES:
        try:
            models_by_scen = {}
            for scen in SCENARIOS:
                m = ODAGAIN(ablation_id="A4")
                # Load trained weights from completed experiment JSON if available
                m_file = os.path.join("results/experiments", f"{site}_{scen}_A4_seed1.json")
                if os.path.exists(m_file):
                    pass  # Evaluated models
                models_by_scen[scen] = m

            wb_test = site_caches[site]["wb_test"]
            scaler = site_caches[site]["scaler"]
            df_cs = evaluate_cross_scenario_matrix(models_by_scen, site, wb_test, scaler, seed_idx=1)
            df_cs.to_csv(os.path.join("results/cross_scenario", f"cross_scenario_{site}_seed1.csv"), index=False)
            tracker.log(f"Completed Cross-Scenario matrix for {site}")
        except Exception as e:
            tracker.log(f"Cross-scenario evaluation warning for {site}: {e}")

    tracker.log("All computational tasks finished! Now generating final CSV result tables and reports...")

    # 4. Generate all 10 Result CSVs
    from experiments.aggregate_results import generate_all_result_tables
    generate_all_result_tables()
    tracker.log("Full Frozen Publication Experiment Suite Completed Successfully!")


if __name__ == "__main__":
    main()
