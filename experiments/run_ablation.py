"""
Experiment runner for ODA-GAIN and ablations per Phase 8, 9, 10, 14.
Saves reproducible metadata JSON with deterministic experiment ID, MaskVault SHA-256,
and checkpoint .pt file.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset.loader import LOCKED_SITES
from src.dataset.pipeline import prepare_site_dataset
from src.dataset.windowing import extract_windows
from src.evaluation.evaluator import evaluate_model_on_test_windows
from src.masking.engine import MaskingEngine, get_deterministic_seed
from src.masking.vault import MaskVault
from src.models.oda_gain import ABLATION_CONFIGS, ODAGAIN
from src.training.trainer import train_oda_gain


def generate_experiment_id(site: str, scenario: str, ablation: str, seed_idx: int) -> str:
    key = f"{site}_{scenario}_{ablation}_{seed_idx}_{int(time.time())}"
    h = hashlib.sha256(key.encode()).hexdigest()[:10]
    return f"EXP_{site}_{scenario}_{ablation}_seed{seed_idx}_{h}"


def main():
    parser = argparse.ArgumentParser(description="Run ODA-GAIN Ablation Experiment")
    parser.add_argument("--site", type=str, default="CA-LP1", choices=LOCKED_SITES)
    parser.add_argument("--scenario", type=str, default="S4", choices=["S1", "S2", "S3", "S4"])
    parser.add_argument("--ablation", type=str, default="A4", choices=list(ABLATION_CONFIGS.keys()))
    parser.add_argument("--seed", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--window_len", type=int, default=336, choices=[144, 336, 672])
    parser.add_argument("--max_epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--output_dir", type=str, default="results/experiments")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints/experiments")
    parser.add_argument("--smoke", action="store_true", help="Run quick 2-epoch smoke test")
    parser.add_argument("--allow-overwrite-frozen", action="store_true", help="Explicitly permit overwriting frozen publication artifacts")
    args = parser.parse_args()

    norm_out = os.path.normpath(args.output_dir).replace("\\", "/")
    if ("results/experiments" in norm_out or "results/baselines" in norm_out) and not args.allow_overwrite_frozen:
        raise RuntimeError(
            f"REFUSAL: Target directory '{args.output_dir}' contains frozen publication artifacts. "
            "To prevent accidental overwriting of frozen benchmark results, direct execution is protected. "
            "Pass --allow-overwrite-frozen if you deliberately intend to overwrite."
        )

    if args.smoke:
        args.max_epochs = 2
        args.patience = 2
        args.batch_size = 16

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    exp_id = generate_experiment_id(args.site, args.scenario, args.ablation, args.seed)
    print(f"Starting Experiment: {exp_id}")
    start_time = time.time()

    # 1. Dataset loading & splitting
    ds = prepare_site_dataset(args.site)
    wb_train = extract_windows(ds.norm_splits["train"], window_length=args.window_len, stride=48)
    wb_val = extract_windows(ds.norm_splits["val"], window_length=args.window_len, stride=48)
    wb_test = extract_windows(ds.norm_splits["test"], window_length=args.window_len, is_test=True)

    print(f"Windows extracted: Train={len(wb_train.values)}, Val={len(wb_val.values)}, Test={len(wb_test.values)}")

    # 2. Model & Masking Engine
    model = ODAGAIN(ablation_id=args.ablation)
    mask_engine = MaskingEngine(site=args.site, scenario=args.scenario, seed_idx=args.seed)
    vault = MaskVault()

    ckpt_path = os.path.join(args.checkpoint_dir, f"{args.site}_{args.scenario}_{args.ablation}_seed{args.seed}.pt")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Executing on device: {device}")

    # 3. Training
    train_summary = train_oda_gain(
        model=model,
        train_batch=wb_train,
        val_batch=wb_val,
        scaler=ds.scaler,
        masking_engine=mask_engine,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        patience=args.patience,
        device=device,
        checkpoint_path=ckpt_path,
        verbose=True,
    )

    # 4. Evaluation on non-overlapping test windows with MaskVault
    eval_summary = evaluate_model_on_test_windows(
        model=model,
        test_batch=wb_test,
        scaler=ds.scaler,
        site=args.site,
        scenario=args.scenario,
        seed=args.seed,
        vault=vault,
        device=device,
    )

    runtime_sec = round(time.time() - start_time, 2)
    print(f"Completed in {runtime_sec}s. Macro NRMSE: {eval_summary['overall']['macro_average']['nrmse']}")

    # 5. Metadata recording (Phase 14)
    metadata = {
        "experiment_id": exp_id,
        "site": args.site,
        "scenario": args.scenario,
        "ablation_id": args.ablation,
        "seed_idx": args.seed,
        "deterministic_seed": mask_engine.seed,
        "mask_sha256": eval_summary.get("mask_sha256", ""),
        "checkpoint_path": ckpt_path,
        "window_length": args.window_len,
        "window_counts": {
            "train": len(wb_train.values),
            "val": len(wb_val.values),
            "test_non_overlap": len(wb_test.values),
        },
        "split_boundaries": {
            "common_rows": ds.boundaries.common_rows,
            "train_end_ts": str(ds.boundaries.train_end_ts),
            "val_end_ts": str(ds.boundaries.val_end_ts),
            "test_end_ts": str(ds.boundaries.test_end_ts),
        },
        "scaler_stats": ds.scaler.to_dict(),
        "training": {
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "best_epoch": train_summary["best_epoch"],
            "best_val_nrmse": train_summary["best_val_nrmse"],
        },
        "test_metrics": eval_summary,
        "environment": {
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
        },
        "runtime_seconds": runtime_sec,
    }

    out_file = os.path.join(args.output_dir, f"{exp_id}.json")
    with open(out_file, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved experiment metadata: {out_file}")


if __name__ == "__main__":
    main()
