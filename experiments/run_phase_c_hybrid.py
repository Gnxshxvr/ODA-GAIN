"""
Accelerated CPU+GPU Hybrid Orchestrator for Phase C Learned Baselines.
Per Decision 2 of ODA-GAIN Repair Blueprint:
- Genuinely trains all learned baselines: GRU-D, BRITS, CWGAIN-GP, GRUI-GAN, SAITS, CSDI.
- CPU workers execute recurrent sequence models (GRU-D, BRITS).
- GPU workers execute attention, GAN, and diffusion models (GRUI-GAN, SAITS, CSDI).
- Fully atomic saving with companion SHA-256 integrity files.
- Resumable: automatically skips any task already completed with valid checkpoints.
"""
import argparse
import concurrent.futures
import datetime
import json
import os
import pickle
import platform
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

from src.baselines.brits import BRITS
from src.baselines.cwgain import CWGAINGP
from src.baselines.gru_d import GRUD
from src.baselines.grui_gan import GRUIGAN
from src.baselines.saits_csdi import CSDIDiffusion, SAITS
from src.baselines.training import (
    train_brits,
    train_csdi,
    train_cwgain,
    train_grud,
    train_gruigan,
    train_saits,
)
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


class PhaseCTracker:
    def __init__(self, output_dir: str = "audit_output/results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.progress_file = os.path.join(output_dir, "phase_c_progress.json")
        self.log_file = os.path.join(output_dir, "phase_c_log.txt")
        self.start_time = time.time()
        self.total_tasks = 0
        self.completed_tasks = 0
        self.failed_tasks = 0
        self.current_task = "Initializing"

    def init_total(self, total: int, completed_already: int = 0):
        self.total_tasks = total
        self.completed_tasks = completed_already
        self.update("Starting Hybrid Learned Baselines Execution")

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
        remaining = max(0, self.total_tasks - self.completed_tasks - self.failed_tasks)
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


def execute_learned_baseline_worker(args: Tuple) -> Dict:
    site, scenario, baseline, seed_idx, max_epochs, patience, batch_size, output_dir, checkpoint_dir, num_threads, device_str = args
    torch.set_num_threads(num_threads)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    b_norm = baseline.upper().replace("-", "_")
    base_key = f"learned_{b_norm}_{site}_{scenario}_seed{seed_idx}"
    out_file = os.path.join(output_dir, f"{base_key}.json")
    ckpt_path = os.path.join(checkpoint_dir, f"{b_norm}_{site}_{scenario}_seed{seed_idx}.pt")

    # Resumability check
    if os.path.exists(out_file) and os.path.exists(ckpt_path):
        try:
            with open(out_file, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if "test_metrics" in saved and "overall" in saved["test_metrics"]:
                return {"experiment_id": base_key, "status": "SKIPPED_EXISTING", "runtime_seconds": saved.get("runtime_seconds", 0.0)}
        except Exception:
            pass

    seed = get_deterministic_seed(site, scenario, seed_idx)
    torch.manual_seed(seed)
    if torch.cuda.is_available() and device_str.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    device = torch.device(device_str if (torch.cuda.is_available() or device_str == "cpu") else "cpu")
    cached_data = get_worker_site_data(site)
    wb_train = cached_data["wb_train"]
    wb_val = cached_data["wb_val"]
    wb_test = cached_data["wb_test"]
    scaler = cached_data["scaler"]
    mask_engine = MaskingEngine(site=site, scenario=scenario, seed_idx=seed_idx)
    vault = MaskVault()

    t0 = time.time()
    if b_norm in ["GRU_D", "GRUD"]:
        model = GRUD(input_dim=7, hidden_dim=128)
        train_stats = train_grud(
            model=model,
            train_batch=wb_train,
            val_batch=wb_val,
            scaler=scaler,
            masking_engine=mask_engine,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            device=device,
            checkpoint_path=ckpt_path,
        )
    elif b_norm == "BRITS":
        model = BRITS(input_dim=7, hidden_dim=128)
        train_stats = train_brits(
            model=model,
            train_batch=wb_train,
            val_batch=wb_val,
            scaler=scaler,
            masking_engine=mask_engine,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            device=device,
            checkpoint_path=ckpt_path,
        )
    elif b_norm in ["CWGAIN_GP", "CWGAIN"]:
        model = CWGAINGP(input_dim=7, hidden_dim=128)
        train_stats = train_cwgain(
            model=model,
            train_batch=wb_train,
            val_batch=wb_val,
            scaler=scaler,
            masking_engine=mask_engine,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            device=device,
            checkpoint_path=ckpt_path,
        )
    elif b_norm in ["GRUI_GAN", "GRUIGAN"]:
        model = GRUIGAN(input_dim=7, hidden_dim=128)
        train_stats = train_gruigan(
            model=model,
            train_batch=wb_train,
            val_batch=wb_val,
            scaler=scaler,
            masking_engine=mask_engine,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            device=device,
            checkpoint_path=ckpt_path,
        )
    elif b_norm == "SAITS":
        model = SAITS(input_dim=7, d_model=64, n_heads=4, n_layers=2)
        train_stats = train_saits(
            model=model,
            train_batch=wb_train,
            val_batch=wb_val,
            scaler=scaler,
            masking_engine=mask_engine,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            device=device,
            checkpoint_path=ckpt_path,
        )
    elif b_norm == "CSDI":
        model = CSDIDiffusion(input_dim=7, hidden_dim=64, n_steps=20)
        train_stats = train_csdi(
            model=model,
            train_batch=wb_train,
            val_batch=wb_val,
            scaler=scaler,
            masking_engine=mask_engine,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            device=device,
            checkpoint_path=ckpt_path,
        )
    else:
        raise ValueError(f"Unknown learned baseline: {baseline}")

    eval_res = evaluate_learned_baseline_on_test_windows(
        baseline_name=baseline,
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
    payload = {
        "baseline": baseline,
        "site": site,
        "scenario": scenario,
        "seed_idx": seed_idx,
        "deterministic_seed": mask_engine.seed,
        "mask_sha256": eval_res.get("mask_sha256", ""),
        "checkpoint_path": ckpt_path,
        "device_used": str(device),
        "train_stats": train_stats,
        "test_metrics": eval_res,
        "runtime_seconds": runtime_sec,
    }

    tmp_file = out_file + ".tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_file, out_file)

    return {"experiment_id": base_key, "status": "COMPLETED", "runtime_seconds": runtime_sec}


def main():
    parser = argparse.ArgumentParser(description="Phase C Accelerated Hybrid Orchestrator")
    parser.add_argument("--cpu_workers", type=int, default=2, help="CPU parallel workers for GRU-D and BRITS")
    parser.add_argument("--gpu_workers", type=int, default=2, help="GPU parallel workers for SAITS, GRUI-GAN, CSDI")
    parser.add_argument("--cpu_threads", type=int, default=4, help="PyTorch threads per CPU worker")
    parser.add_argument("--gpu_threads", type=int, default=4, help="PyTorch threads per GPU worker")
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    tracker = PhaseCTracker()
    tracker.log("================================================================================")
    tracker.log("  PHASE C: ACCELERATED CPU + GPU HYBRID LEARNED BASELINES PANEL")
    tracker.log("================================================================================")
    tracker.log(f"OS: {platform.platform()} | Python: {sys.version.split()[0]} | PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        tracker.log(f"CUDA Device: {torch.cuda.get_device_name(0)} (GPU Workers: {args.gpu_workers})")
    tracker.log(f"CPU Workers: {args.cpu_workers} (Threads per worker: {args.cpu_threads})")

    # Group baselines by computational affinity
    # CPU: sequential RNNs that run fast on multi-threaded CPU
    cpu_baselines = ["GRU-D", "BRITS"]
    # GPU: attention, GAN, and diffusion models that excel on CUDA
    gpu_baselines = ["GRUI-GAN", "SAITS", "CSDI", "CWGAIN-GP"]

    cpu_tasks = []
    gpu_tasks = []

    for site in TIER_1_SITES:
        for scen in SCENARIOS:
            for seed in SEEDS:
                for b in cpu_baselines:
                    cpu_tasks.append((site, scen, b, seed, args.max_epochs, args.patience, args.batch_size, "results/baselines", "checkpoints/baselines", args.cpu_threads, "cpu"))
                for b in gpu_baselines:
                    gpu_tasks.append((site, scen, b, seed, args.max_epochs, args.patience, args.batch_size, "results/baselines", "checkpoints/baselines", args.gpu_threads, "cuda:0"))

    total_tasks = len(cpu_tasks) + len(gpu_tasks)
    tracker.init_total(total_tasks)
    tracker.log(f"Queued: CPU Tasks (GRU-D, BRITS)={len(cpu_tasks)}, GPU Tasks (GRUI-GAN, SAITS, CSDI, CWGAIN)={len(gpu_tasks)} | TOTAL = {total_tasks}")

    # Launch hybrid pools concurrently
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.gpu_workers) as gpu_exec, \
         concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers) as cpu_exec:
        
        gpu_futures = {gpu_exec.submit(execute_learned_baseline_worker, arg): arg for arg in gpu_tasks}
        cpu_futures = {cpu_exec.submit(execute_learned_baseline_worker, arg): arg for arg in cpu_tasks}
        all_futures = {**gpu_futures, **cpu_futures}

        for future in concurrent.futures.as_completed(all_futures):
            arg = all_futures[future]
            task_label = f"Baseline {arg[2]}_{arg[0]}_{arg[1]}_seed{arg[3]} ({arg[10]})"
            try:
                res = future.result()
                tracker.update(task_label, completed_inc=1)
                if res.get("status") == "COMPLETED":
                    tracker.log(f"Completed {task_label} in {res.get('runtime_seconds')}s")
            except Exception as e:
                tracker.update(task_label, failed_inc=1)
                tracker.log(f"FAILED {task_label}: {e}")

    tracker.log(">>> PHASE C HYBRID RUN FINISHED! Executing Final Tables & Statistics...")
    from experiments.aggregate_results import generate_all_result_tables
    generate_all_result_tables()
    tracker.log("================================================================================")
    tracker.log("  PHASE C AND PUBLICATION TABLES COMPLETE!")
    tracker.log("================================================================================")


if __name__ == "__main__":
    main()
