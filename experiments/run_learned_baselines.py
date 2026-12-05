"""
Learned Baselines Runner per Decision 2 (Option 1) of ODA-GAIN Scientific & Reproducibility Repair.
Genuinely trains GRU-D, BRITS, CWGAIN-GP, GRUI-GAN, SAITS, CSDI across Tier-1 sites,
scenarios, and seeds, saves checkpoints, and evaluates on MaskVault test masks.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Optional
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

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
from src.dataset.loader import LOCKED_SITES, TARGET_VARIABLES
from src.dataset.pipeline import prepare_site_dataset
from src.dataset.windowing import extract_windows
from src.evaluation.evaluator import evaluate_learned_baseline_on_test_windows
from src.masking.engine import MaskingEngine
from src.masking.vault import MaskVault

LEARNED_BASELINES = ["GRU-D", "BRITS", "CWGAIN-GP", "GRUI-GAN", "SAITS", "CSDI"]


def run_single_learned_baseline(
    baseline_name: str,
    site: str,
    scenario: str,
    seed: int,
    wb_train,
    wb_val,
    wb_test,
    scaler,
    mask_engine,
    vault: MaskVault,
    checkpoint_dir: str = "checkpoints/baselines",
    output_dir: str = "results/baselines",
    max_epochs: int = 50,
    batch_size: int = 64,
    smoke: bool = False,
    device: Optional[torch.device] = None,
) -> Dict:
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    b_norm = baseline_name.upper().replace("-", "_")
    out_file = os.path.join(output_dir, f"learned_{b_norm}_{site}_{scenario}_seed{seed}.json")
    ckpt_path = os.path.join(checkpoint_dir, f"{b_norm}_{site}_{scenario}_seed{seed}.pt")

    print(f"--- Training & Evaluating Baseline: {baseline_name} on {site} {scenario} seed={seed} ---")
    start_t = time.time()

    # 1. Initialize and Train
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
            patience=5 if smoke else 10,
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
            patience=5 if smoke else 10,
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
            patience=5 if smoke else 10,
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
            patience=5 if smoke else 10,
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
            patience=5 if smoke else 10,
            device=device,
            checkpoint_path=ckpt_path,
        )
    elif b_norm == "CSDI":
        model = CSDIDiffusion(input_dim=7, hidden_dim=64, n_steps=10 if smoke else 20)
        train_stats = train_csdi(
            model=model,
            train_batch=wb_train,
            val_batch=wb_val,
            scaler=scaler,
            masking_engine=mask_engine,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=5 if smoke else 10,
            device=device,
            checkpoint_path=ckpt_path,
        )
    else:
        raise ValueError(f"Unknown baseline: {baseline_name}")

    # 2. Evaluate on MaskVault Test Masks
    eval_res = evaluate_learned_baseline_on_test_windows(
        baseline_name=baseline_name,
        model=model,
        test_batch=wb_test,
        scaler=scaler,
        site=site,
        scenario=scenario,
        seed=seed,
        vault=vault,
        device=device,
    )

    elapsed_sec = round(time.time() - start_t, 2)
    macro_nrmse = eval_res["overall"]["macro_average"]["nrmse"]
    print(f"Finished {baseline_name}: NRMSE={macro_nrmse:.4f} in {elapsed_sec}s")

    result_payload = {
        "baseline": baseline_name,
        "site": site,
        "scenario": scenario,
        "seed_idx": seed,
        "checkpoint_path": ckpt_path,
        "mask_sha256": eval_res.get("mask_sha256", ""),
        "train_stats": train_stats,
        "test_metrics": eval_res,
        "runtime_seconds": elapsed_sec,
    }

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result_payload, f, indent=2)

    return result_payload


def main():
    parser = argparse.ArgumentParser(description="Run Learned Baselines")
    parser.add_argument("--site", type=str, default="CA-LP1", choices=LOCKED_SITES)
    parser.add_argument("--scenario", type=str, default="S4", choices=["S1", "S2", "S3", "S4"])
    parser.add_argument("--seed", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--baseline", type=str, default="all", choices=["all"] + LEARNED_BASELINES)
    parser.add_argument("--window_len", type=int, default=336)
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test")
    parser.add_argument("--allow-overwrite-frozen", action="store_true", help="Explicitly permit overwriting frozen publication artifacts")
    args = parser.parse_args()

    if not args.allow_overwrite_frozen:
        raise RuntimeError(
            "REFUSAL: Target directory 'results/baselines' contains frozen publication artifacts. "
            "To prevent accidental overwriting of frozen benchmark results, direct retraining is protected. "
            "Pass --allow-overwrite-frozen if you deliberately intend to overwrite."
        )

    if args.smoke:
        args.max_epochs = 2
        args.batch_size = 16

    ds = prepare_site_dataset(args.site)
    wb_train = extract_windows(ds.norm_splits["train"], window_length=args.window_len, stride=48)
    wb_val = extract_windows(ds.norm_splits["val"], window_length=args.window_len, stride=48)
    wb_test = extract_windows(ds.norm_splits["test"], window_length=args.window_len, is_test=True)

    mask_engine = MaskingEngine(site=args.site, scenario=args.scenario, seed_idx=args.seed)
    vault = MaskVault()

    baselines_to_run = LEARNED_BASELINES if args.baseline == "all" else [args.baseline]
    for b in baselines_to_run:
        run_single_learned_baseline(
            baseline_name=b,
            site=args.site,
            scenario=args.scenario,
            seed=args.seed,
            wb_train=wb_train,
            wb_val=wb_val,
            wb_test=wb_test,
            scaler=ds.scaler,
            mask_engine=mask_engine,
            vault=vault,
            max_epochs=args.max_epochs,
            batch_size=args.batch_size,
            smoke=args.smoke,
        )


if __name__ == "__main__":
    main()
