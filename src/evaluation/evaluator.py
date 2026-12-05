"""
Standardized model evaluation engine per oda_gain_spec_v1.1.md Section 11 and Phase 2/13.
- Non-overlapping test windows strictly
- Evaluates on artificially masked cells with known ground truth only
- Bitwise-identical test masks retrieved via MaskVault
- Raw physical units computation
- Stratification by gap duration and co-missing depth
"""
from typing import Dict, List, Optional
import numpy as np
import torch

from src.dataset.scaler import TrainZScoreScaler
from src.dataset.windowing import WindowBatch
from src.evaluation.metrics import (
    compute_evaluation_metrics,
    stratify_metrics_by_duration_and_depth,
)
from src.features.co_missing import compute_co_missing_depth
from src.features.run_length import compute_elapsed_run_length, compute_split_run_length, compute_windowed_run_length
from src.features.temporal import compute_temporal_context
from src.masking.vault import MaskVault
from src.models.oda_gain import ODAGAIN


def evaluate_model_on_test_windows(
    model: ODAGAIN,
    test_batch: WindowBatch,
    scaler: TrainZScoreScaler,
    site: str,
    scenario: str,
    seed: int,
    vault: Optional[MaskVault] = None,
    device: Optional[torch.device] = None,
) -> Dict:
    if device is None:
        device = torch.device("cpu")
    if vault is None:
        vault = MaskVault()

    model.eval()
    model.to(device)

    test_x = test_batch.values  # (N_test, T, V) in normalized units
    N_test, T, V = test_x.shape

    # 1. Retrieve bitwise-identical test mask from MaskVault
    test_m, test_M, mask_sha256 = vault.get_test_masks(
        site=site,
        scenario=scenario,
        seed=seed,
        n_windows=N_test,
        T=T,
        V=V,
    )

    test_z = test_x * test_m

    # 2. Conditioning features (split-continuous per Phase 2)
    if test_batch.r_hat is not None:
        test_r = test_batch.r_hat
        test_c = test_batch.c_hat if test_batch.c_hat is not None else compute_co_missing_depth(test_m, n_vars=V)
        test_tau = test_batch.tau if test_batch.tau is not None else compute_temporal_context(test_batch.timestamps)
    else:
        if len(test_batch.window_indices) > 0:
            max_end = max(e for s, e in test_batch.window_indices)
            split_m = np.ones((max_end, V), dtype=np.float32)
            for w, (s, e) in enumerate(test_batch.window_indices):
                split_m[s:e] = test_m[w]
            split_r = compute_split_run_length(split_m, dt=0.5, window_hours=168.0)
            test_r = np.stack([split_r[s:e] for s, e in test_batch.window_indices], axis=0)
        else:
            if model.ablation_id in ["A2", "A4"]:
                raise ValueError(
                    f"CRITICAL [Phase 8]: Test batch missing pre-computed split-continuous r_hat for ablation {model.ablation_id}. "
                    "Silent fallback to window-local r_t is strictly prohibited in V3 production."
                )
            # Legacy window-local helper preserved for non-outage ablations per Phase 8
            test_r = compute_windowed_run_length(test_m, dt=0.5, window_hours=168.0)
        test_c = compute_co_missing_depth(test_m, n_vars=V)
        test_tau = compute_temporal_context(test_batch.timestamps)

    t_z = torch.tensor(test_z, dtype=torch.float32, device=device)
    t_m = torch.tensor(test_m, dtype=torch.float32, device=device)
    t_r = torch.tensor(test_r, dtype=torch.float32, device=device)
    t_c = torch.tensor(test_c, dtype=torch.float32, device=device)
    t_tau = torch.tensor(test_tau, dtype=torch.float32, device=device)

    with torch.no_grad():
        _, x_imp = model(t_z, t_m, r_hat=t_r, c_hat=t_c, tau=t_tau)
        pred_norm = x_imp.cpu().numpy()

    # 3. Inverse-transform to raw physical units
    pred_raw = scaler.inverse_transform(pred_norm)
    true_raw = scaler.inverse_transform(test_x)

    # 4. Overall metrics on masked cells
    overall_metrics = compute_evaluation_metrics(
        true_raw,
        pred_raw,
        test_M,
        train_stds=scaler.std,
    )

    # 5. Stratification
    r_hours = test_r * 168.0
    c_count = test_c * 7.0
    stratified_metrics = stratify_metrics_by_duration_and_depth(
        true_raw,
        pred_raw,
        test_M,
        r_hours=r_hours,
        c_depth=c_count,
        train_stds=scaler.std,
    )

    # 6. Window-level errors for paired statistical testing
    diff_raw = (pred_raw - true_raw) * test_M
    # Compute per-window macro-NRMSE
    window_errors = []
    for w in range(N_test):
        w_diff = diff_raw[w]
        w_m = test_M[w]
        if np.sum(w_m) > 0:
            w_rmse = np.sqrt(np.sum(w_diff ** 2) / (np.sum(w_m) + 1e-8))
            window_errors.append(float(w_rmse))
        else:
            window_errors.append(0.0)

    return {
        "overall": overall_metrics,
        "stratified": stratified_metrics,
        "n_test_windows": len(test_x),
        "mask_sha256": mask_sha256,
        "window_errors": window_errors,
    }


def evaluate_learned_baseline_on_test_windows(
    baseline_name: str,
    model: torch.nn.Module,
    test_batch: WindowBatch,
    scaler: TrainZScoreScaler,
    site: str,
    scenario: str,
    seed: int,
    vault: Optional[MaskVault] = None,
    device: Optional[torch.device] = None,
) -> Dict:
    if device is None:
        device = torch.device("cpu")
    if vault is None:
        vault = MaskVault()

    model.eval()
    model.to(device)

    test_x = test_batch.values
    N_test, T, V = test_x.shape

    test_m, test_M, mask_sha256 = vault.get_test_masks(
        site=site,
        scenario=scenario,
        seed=seed,
        n_windows=N_test,
        T=T,
        V=V,
    )

    test_z = test_x * test_m

    if test_batch.r_hat is not None:
        test_delta = test_batch.r_hat
    else:
        if len(test_batch.window_indices) > 0:
            max_end = max(e for s, e in test_batch.window_indices)
            split_m = np.ones((max_end, V), dtype=np.float32)
            for w, (s, e) in enumerate(test_batch.window_indices):
                split_m[s:e] = test_m[w]
            split_delta = compute_split_run_length(split_m, dt=0.5, window_hours=168.0)
            test_delta = np.stack([split_delta[s:e] for s, e in test_batch.window_indices], axis=0)
        else:
            test_delta = compute_windowed_run_length(test_m, dt=0.5, window_hours=168.0)

    t_z = torch.tensor(test_z, dtype=torch.float32, device=device)
    t_m = torch.tensor(test_m, dtype=torch.float32, device=device)
    t_delta = torch.tensor(test_delta, dtype=torch.float32, device=device)

    with torch.no_grad():
        b_upper = baseline_name.upper()
        if "BRITS" in b_upper:
            pred_norm = model(t_z, t_m, t_delta).cpu().numpy()
        elif "GRU-D" in b_upper or "GRUD" in b_upper:
            _, pred_imp = model(t_z, t_m, t_delta)
            pred_norm = pred_imp.cpu().numpy()
        elif "CWGAIN" in b_upper:
            _, x_imp = model(t_z, t_m)
            pred_norm = x_imp.cpu().numpy()
        elif "GRUI" in b_upper:
            _, x_imp = model(t_z, t_m, t_delta)
            pred_norm = x_imp.cpu().numpy()
        elif "SAITS" in b_upper:
            _, x_imp = model(t_z, t_m)
            pred_norm = x_imp.cpu().numpy()
        elif "CSDI" in b_upper:
            # 50 diffusion sample mean per Spec v1.1
            x_imp = model.sample_point_prediction(t_z, t_m, n_samples=50)
            pred_norm = x_imp.cpu().numpy()
        else:
            raise ValueError(f"Unknown learned baseline: {baseline_name}")

    pred_raw = scaler.inverse_transform(pred_norm)
    true_raw = scaler.inverse_transform(test_x)

    overall_metrics = compute_evaluation_metrics(
        true_raw,
        pred_raw,
        test_M,
        train_stds=scaler.std,
    )

    r_hours = test_delta * 168.0
    c_count = compute_co_missing_depth(test_m, n_vars=V) * 7.0
    stratified_metrics = stratify_metrics_by_duration_and_depth(
        true_raw,
        pred_raw,
        test_M,
        r_hours=r_hours,
        c_depth=c_count,
        train_stds=scaler.std,
    )

    diff_raw = (pred_raw - true_raw) * test_M
    window_errors = []
    for w in range(N_test):
        w_diff = diff_raw[w]
        w_m = test_M[w]
        if np.sum(w_m) > 0:
            w_rmse = np.sqrt(np.sum(w_diff ** 2) / (np.sum(w_m) + 1e-8))
            window_errors.append(float(w_rmse))
        else:
            window_errors.append(0.0)

    return {
        "overall": overall_metrics,
        "stratified": stratified_metrics,
        "n_test_windows": len(test_x),
        "mask_sha256": mask_sha256,
        "window_errors": window_errors,
    }
