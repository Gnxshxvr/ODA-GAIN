"""
Leave-One-Site-Out (LOSO) Cross-Site Generalization runner per Phase 12.
Trains on N-1 sites and evaluates generalization on the held-out site.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.dataset.loader import LOCKED_SITES, TIER_1_SITES
from src.evaluation.loso import run_loso_fold


def main():
    parser = argparse.ArgumentParser(description="Run LOSO Cross-Site Evaluation")
    parser.add_argument("--held_out", type=str, default="CA-LP1", choices=LOCKED_SITES)
    parser.add_argument("--scenario", type=str, default="S4", choices=["S1", "S2", "S3", "S4"])
    parser.add_argument("--seed", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--output_dir", type=str, default="results/final_verified_v3/loso")
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test")
    parser.add_argument("--allow-overwrite-frozen", action="store_true", help="Explicitly permit overwriting frozen publication artifacts")
    args = parser.parse_args()

    norm_out = os.path.normpath(args.output_dir).replace("\\", "/")
    target_file = os.path.join(args.output_dir, f"loso_{args.held_out}_seed{args.seed}.json")
    if os.path.exists(target_file) and not args.allow_overwrite_frozen:
        raise RuntimeError(
            f"REFUSAL: Target '{target_file}' is an existing frozen LOSO artifact. "
            "Direct overwriting is prohibited. Pass --allow-overwrite-frozen if you deliberately intend to overwrite."
        )

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Starting LOSO Fold: Held out={args.held_out}, Scenario={args.scenario}, Seed={args.seed}")

    max_epochs = 2 if args.smoke else 50
    patience = 2 if args.smoke else 10

    # In smoke mode, restrict training sites to Tier 1 for speed
    train_sites = [s for s in TIER_1_SITES if s != args.held_out] if args.smoke else None

    fold_results = run_loso_fold(
        held_out_site=args.held_out,
        train_sites=train_sites,
        scenario=args.scenario,
        seed_idx=args.seed,
        max_epochs=max_epochs,
        patience=patience,
        verbose=True,
    )

    macro_nrmse = fold_results["test_results"]["overall"]["macro_average"]["nrmse"]
    print(f"\nHeld-out Site '{args.held_out}' Generalization Macro NRMSE: {macro_nrmse}")

    out_file = os.path.join(args.output_dir, f"loso_{args.held_out}_seed{args.seed}.json")
    with open(out_file, "w") as f:
        json.dump(fold_results, f, indent=2)
    print(f"LOSO results saved to {out_file}")


if __name__ == "__main__":
    main()
