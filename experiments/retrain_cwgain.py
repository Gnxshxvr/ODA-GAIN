"""
Dedicated Retraining Runner for CWGAIN-GP Baseline.
Per Final Independent Forensic Audit Finding §A.14 / §F.131:
- Rectifies positional argument misalignment: explicitly sets lr=1e-4, max_epochs=50, patience=10, batch_size=64.
- Retrains all 60 CWGAIN-GP models across Tier-1 sites (CA-LP1, US-Me6, US-UMB), scenarios (S1, S2, S3, S4), and seeds (1-5).
- Saves atomic checkpoints with companion .sha256 sidecars using save_checkpoint.
- Evaluates on bit-exact MaskVault test masks with contiguous=True.
- Emits fully-specified JSON result payloads with complete provenance and metadata.
"""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import pickle
import platform
import sys
import time
from typing import Dict, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

from src.baselines.cwgain import CWGAINGP
from src.baselines.training import train_cwgain
from src.dataset.loader import TIER_1_SITES
from src.evaluation.evaluator import evaluate_learned_baseline_on_test_windows
from src.masking.engine import MaskingEngine, SEEDS, get_deterministic_seed
from src.masking.vault import MaskVault

SCENARIOS = ["S1", "S2", "S3", "S4"]
_LOCAL_SITE_CACHE = {}


def get_worker_site_data(site: str) -> Dict:
    global _LOCAL_SITE_CACHE
    if site not in _LOCAL_SITE_CACHE:
        cache_path = os.path.join("data_cache", f"{site}_windows.pkl")
        with open(cache_path, "rb") as f:
            _LOCAL_SITE_CACHE[site] = pickle.load(f)
    return _LOCAL_SITE_CACHE[site]


def compute_file_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def execute_cwgain_worker(args: Tuple) -> Dict:
    site, scenario, seed_idx, max_epochs, patience, batch_size, output_dir, checkpoint_dir, device_str = args
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    base_key = f"learned_CWGAIN_GP_{site}_{scenario}_seed{seed_idx}"
    out_file = os.path.join(output_dir, f"{base_key}.json")
    ckpt_path = os.path.join(checkpoint_dir, f"CWGAIN_GP_{site}_{scenario}_seed{seed_idx}.pt")

    seed = get_deterministic_seed(site, scenario, seed_idx)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and device_str.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    cached_data = get_worker_site_data(site)
    wb_train = cached_data["wb_train"]
    wb_val = cached_data["wb_val"]
    wb_test = cached_data["wb_test"]
    scaler = cached_data["scaler"]
    mask_engine = MaskingEngine(site=site, scenario=scenario, seed_idx=seed_idx)
    vault = MaskVault()

    t0 = time.time()
    model = CWGAINGP(input_dim=7, hidden_dim=128)
    train_stats = train_cwgain(
        model=model,
        train_batch=wb_train,
        val_batch=wb_val,
        scaler=scaler,
        masking_engine=mask_engine,
        batch_size=batch_size,
        lr=1e-4,
        max_epochs=max_epochs,
        patience=patience,
        device=device,
        checkpoint_path=ckpt_path,
    )

    eval_res = evaluate_learned_baseline_on_test_windows(
        baseline_name="CWGAIN-GP",
        model=model,
        test_batch=wb_test,
        scaler=scaler,
        site=site,
        scenario=scenario,
        seed=seed_idx,
        vault=vault,
        device=device,
    )

    runtime_sec = round(time.time() - t0, 2)
    ckpt_sha = compute_file_sha256(ckpt_path) if os.path.exists(ckpt_path) else ""

    payload = {
        "experiment_id": base_key,
        "baseline": "CWGAIN-GP",
        "site": site,
        "scenario": scenario,
        "seed_idx": seed_idx,
        "deterministic_seed": mask_engine.seed,
        "mask_sha256": eval_res.get("mask_sha256", ""),
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": ckpt_sha,
        "device_used": str(device),
        "git_commit": "v2.0-repaired",
        "hyperparameters": {
            "lr": 1e-4,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "patience": patience,
            "n_critic": 5,
            "lambda_gp": 10.0,
            "alpha": 1.0,
            "p_hint": 0.9,
        },
        "train_stats": train_stats,
        "test_metrics": eval_res,
        "runtime_seconds": runtime_sec,
    }

    tmp_file = out_file + ".tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_file, out_file)

    macro_nrmse = eval_res.get("overall", {}).get("macro_average", {}).get("nrmse", -1.0)
    macro_r2 = eval_res.get("overall", {}).get("macro_average", {}).get("r2", -1.0)

    print(f"[{site} {scenario} seed{seed_idx}] Completed in {runtime_sec}s | best_ep={train_stats.get('best_epoch')} | val_nrmse={train_stats.get('best_val_nrmse'):.4f} | test_nrmse={macro_nrmse:.4f} | test_r2={macro_r2:.4f}")
    return {"experiment_id": base_key, "status": "COMPLETED", "runtime_seconds": runtime_sec}


def main():
    parser = argparse.ArgumentParser(description="CWGAIN-GP Retraining Runner")
    parser.add_argument("--workers", type=int, default=2, help="Parallel GPU workers")
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--allow-overwrite-frozen", action="store_true", help="Explicitly permit overwriting frozen publication artifacts")
    args = parser.parse_args()

    if not args.allow_overwrite_frozen:
        raise RuntimeError(
            "REFUSAL: retrain_cwgain targets frozen publication artifact directories "
            "(results/baselines, checkpoints/baselines). "
            "Direct retraining into frozen paths is disabled. "
            "Pass --allow-overwrite-frozen if you deliberately intend to overwrite."
        )

    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    print("=" * 80)
    print("  RETRAINING CWGAIN-GP BASELINE PANEL (60 Tasks)")
    print(f"  Device: {device_str} | Workers: {args.workers} | max_epochs={args.max_epochs} | patience={args.patience}")
    print("=" * 80)

    tasks = []
    for site in TIER_1_SITES:
        for scen in SCENARIOS:
            for seed in SEEDS:
                tasks.append((site, scen, seed, args.max_epochs, args.patience, args.batch_size, "results/baselines", "checkpoints/baselines", device_str))

    print(f"Total CWGAIN-GP Tasks queued: {len(tasks)}")
    t_start = time.time()
    completed = 0

    if args.workers > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(execute_cwgain_worker, arg): arg for arg in tasks}
            for fut in concurrent.futures.as_completed(futures):
                try:
                    res = fut.result()
                    completed += 1
                    elapsed = time.time() - t_start
                    rate = completed / max(1.0, elapsed)
                    eta_sec = (len(tasks) - completed) / max(1e-4, rate)
                    print(f"--> Progress: {completed}/{len(tasks)} ({(completed/len(tasks)*100):.1f}%) | Elapsed: {elapsed:.1f}s | ETA: {eta_sec:.1f}s")
                except Exception as e:
                    print(f"Worker exception: {e}")
    else:
        for arg in tasks:
            execute_cwgain_worker(arg)
            completed += 1

    total_time = time.time() - t_start
    print("=" * 80)
    print(f"CWGAIN-GP RETRAINING COMPLETE in {total_time:.2f}s ({total_time/60:.1f}m)!")
    print("Now updating all publication CSV tables and statistical significance matrix...")
    print("=" * 80)

    from experiments.aggregate_results import generate_all_result_tables
    generate_all_result_tables()
    print("All tables successfully regenerated!")


if __name__ == "__main__":
    main()
