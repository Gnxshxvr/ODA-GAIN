"""
Cross-scenario transfer evaluation per Phase 9 and Phase 11.
Evaluates scenario-trained A4 models across all four scenarios S1, S2, S3, S4 using trained checkpoints.
Strictly verifies checkpoint existence; never instantiates untrained models.
"""
import os
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import torch

from src.dataset.scaler import TrainZScoreScaler
from src.dataset.windowing import WindowBatch
from src.evaluation.evaluator import evaluate_model_on_test_windows
from src.masking.vault import MaskVault
from src.models.oda_gain import ODAGAIN
from src.training.checkpoint import load_checkpoint

import hashlib

SCENARIOS = ["S1", "S2", "S3", "S4"]
TARGET_VARIABLES = ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]


def hash_file_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def evaluate_cross_scenario_matrix(
    site: str,
    test_batch: WindowBatch,
    scaler: TrainZScoreScaler,
    seed_idx: int = 1,
    checkpoint_dir: Optional[str] = None,
    vault: Optional[MaskVault] = None,
    device: Optional[torch.device] = None,
) -> pd.DataFrame:
    """
    Evaluates every scenario-trained A4 model on all 4 test scenarios.
    Strictly loads verified checkpoints and records provenance.
    """
    if checkpoint_dir is None:
        checkpoint_dir = "checkpoints/experiments"

    if not os.path.exists(checkpoint_dir):
        raise FileNotFoundError(f"Authoritative 50-epoch checkpoint directory not found: {checkpoint_dir}")

    if device is None:
        device = torch.device("cpu")
    if vault is None:
        vault = MaskVault()

    rows = []

    for train_scen in SCENARIOS:
        ckpt_path = os.path.join(checkpoint_dir, f"{site}_{train_scen}_A4_seed{seed_idx}.pt")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"CRITICAL: Cross-scenario transfer evaluation requires trained checkpoint {ckpt_path}, "
                "but it does not exist! Untrained cross-scenario evaluation is strictly forbidden."
            )

        ckpt_sha256 = hash_file_sha256(ckpt_path)
        ckpt_mtime = os.path.getmtime(ckpt_path)

        ckpt = load_checkpoint(ckpt_path, device=device)
        model = ODAGAIN(ablation_id="A4")
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device)
        model.eval()

        for test_scen in SCENARIOS:
            eval_res = evaluate_model_on_test_windows(
                model=model,
                test_batch=test_batch,
                scaler=scaler,
                site=site,
                scenario=test_scen,
                seed=seed_idx,
                vault=vault,
                device=device,
            )

            mask_sha256 = eval_res.get("mask_sha256", "")
            scaler_id = f"{site}_train_scaler"

            metrics_per_var = eval_res["overall"]
            for v in TARGET_VARIABLES:
                m = metrics_per_var[v]
                rows.append({
                    "code_version": "v3.0-clean-repair",
                    "checkpoint_path": ckpt_path,
                    "checkpoint_sha256": ckpt_sha256,
                    "checkpoint_mtime": ckpt_mtime,
                    "mask_sha256": mask_sha256,
                    "scaler_id": scaler_id,
                    "train_scenario": train_scen,
                    "test_scenario": test_scen,
                    "site": site,
                    "model": "A4",
                    "seed": seed_idx,
                    "variable": v,
                    "RMSE": m["rmse"],
                    "MAE": m["mae"],
                    "R2": m["r2"],
                    "NRMSE": m["nrmse"],
                })

            macro = metrics_per_var["macro_average"]
            rows.append({
                "code_version": "v3.0-clean-repair",
                "checkpoint_path": ckpt_path,
                "checkpoint_sha256": ckpt_sha256,
                "checkpoint_mtime": ckpt_mtime,
                "mask_sha256": mask_sha256,
                "scaler_id": scaler_id,
                "train_scenario": train_scen,
                "test_scenario": test_scen,
                "site": site,
                "model": "A4",
                "seed": seed_idx,
                "variable": "macro_average",
                "RMSE": macro["rmse"],
                "MAE": macro["mae"],
                "R2": macro["r2"],
                "NRMSE": macro["nrmse"],
            })

    df_results = pd.DataFrame(rows)
    return df_results


def verify_diagonal_reconciliation(
    df_results: pd.DataFrame,
    site: str,
    seed_idx: int,
    results_dir: Optional[str] = None,
    tolerance: float = 1e-4,
) -> bool:
    """
    DIAGONAL_RECONCILIATION_TEST:
    Ensures S1->S1, S2->S2, S3->S3, S4->S4 match direct A4 test results within numerical tolerance.
    """
    if results_dir is None:
        if os.path.exists("results/final_verified_v3/experiments"):
            results_dir = "results/final_verified_v3/experiments"
        else:
            results_dir = "results/final_verified_v2/experiments"

    import json
    for scen in SCENARIOS:
        diag_rows = df_results[
            (df_results["train_scenario"] == scen) &
            (df_results["test_scenario"] == scen) &
            (df_results["variable"] == "macro_average")
        ]
        if len(diag_rows) == 0:
            raise AssertionError(f"Missing diagonal row for scenario {scen}!")

        diag_nrmse = float(diag_rows["NRMSE"].iloc[0])

        exp_json = os.path.join(results_dir, f"{site}_{scen}_A4_seed{seed_idx}.json")
        if not os.path.exists(exp_json):
            raise FileNotFoundError(f"Cannot reconcile: {exp_json} does not exist!")

        with open(exp_json, "r", encoding="utf-8") as f:
            direct_data = json.load(f)

        direct_nrmse = float(direct_data["test_metrics"]["overall"]["macro_average"]["nrmse"])
        diff = abs(diag_nrmse - direct_nrmse)
        if diff > tolerance:
            raise AssertionError(
                f"DIAGONAL RECONCILIATION FAILED for {site} {scen} seed={seed_idx}: "
                f"Cross-scenario diagonal NRMSE={diag_nrmse:.6f} vs Direct A4 NRMSE={direct_nrmse:.6f} (diff={diff:.6e} > {tolerance})"
            )
    return True
