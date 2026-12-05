"""
Cross-scenario transfer experiment runner per Phase 11.
Trains models across S1, S2, S3, S4 and evaluates the complete 4x4 transfer matrix.
"""
import argparse
import os
import sys
import pandas as pd
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset.loader import LOCKED_SITES
from src.dataset.pipeline import prepare_site_dataset
from src.dataset.windowing import extract_windows
from src.evaluation.cross_scenario import SCENARIOS, evaluate_cross_scenario_matrix
from src.masking.engine import MaskingEngine
from src.models.oda_gain import ODAGAIN
from src.training.trainer import train_oda_gain


def main():
    parser = argparse.ArgumentParser(description="Run Cross-Scenario Transfer Matrix")
    parser.add_argument("--site", type=str, default="CA-LP1", choices=LOCKED_SITES)
    parser.add_argument("--seed", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--window_len", type=int, default=336)
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints/experiments",
    )
    parser.add_argument("--output_dir", type=str, default="results/cross_scenario")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Running Cross-Scenario Matrix for site={args.site}, seed={args.seed}")

    ds = prepare_site_dataset(args.site)
    wb_test = extract_windows(ds.norm_splits["test"], window_length=args.window_len, is_test=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print("\n--- Evaluating 4x4 Transfer Matrix from Checkpoints ---")
    df_matrix = evaluate_cross_scenario_matrix(
        site=args.site,
        test_batch=wb_test,
        scaler=ds.scaler,
        seed_idx=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        device=device,
    )

    out_csv = os.path.join(args.output_dir, f"cross_scenario_{args.site}_seed{args.seed}.csv")
    df_matrix.to_csv(out_csv, index=False)
    print(f"\nCross-scenario results saved to {out_csv}")

    macro_df = df_matrix[df_matrix["variable"] == "macro_average"]
    pivot = macro_df.pivot(index="train_scenario", columns="test_scenario", values="NRMSE")
    print("\nMacro NRMSE Transfer Matrix (Rows: Train, Columns: Test):")
    print(pivot)


if __name__ == "__main__":
    main()
