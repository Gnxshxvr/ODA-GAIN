"""
Evaluation metrics per oda_gain_spec_v1.1.md Section 11.
- MAE, RMSE, R2 (NSE), Bias, NRMSE
- Raw physical units (post inverse-transformation)
- NRMSE = RMSE / training_std (training statistics only!)
- Stratified reporting by gap length and co-missing depth.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np

TARGET_VARIABLES = ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]


def compute_metrics_for_variable(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    train_std: float,
) -> Dict[str, float]:
    """
    Computes regression metrics for 1D arrays of ground truth and predictions.
    train_std: standard deviation from training split only (used for NRMSE).
    """
    assert len(y_true) == len(y_pred), "Length mismatch between y_true and y_pred"
    if len(y_true) == 0:
        return {"mae": np.nan, "rmse": np.nan, "r2": np.nan, "bias": np.nan, "nrmse": np.nan, "n_obs": 0}

    diff = y_pred - y_true
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))

    # R2 / Nash-Sutcliffe Efficiency
    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    # NRMSE = RMSE / training_std
    nrmse = rmse / train_std if train_std > 1e-12 else np.nan

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "bias": round(bias, 4),
        "nrmse": round(nrmse, 4),
        "n_obs": int(len(y_true)),
    }


def compute_evaluation_metrics(
    y_true: np.ndarray,       # (..., V) in raw physical units
    y_pred: np.ndarray,       # (..., V) in raw physical units
    M_mask: np.ndarray,       # (..., V) binary, 1 = artificially masked / evaluated
    train_stds: Dict[str, float],
    variables: Optional[List[str]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Computes per-variable metrics over masked cells strictly (M == 1.0).
    """
    if variables is None:
        variables = TARGET_VARIABLES

    results = {}
    V = len(variables)

    # Flatten batch and time
    y_true_flat = y_true.reshape(-1, V)
    y_pred_flat = y_pred.reshape(-1, V)
    mask_flat = M_mask.reshape(-1, V)

    for j, v in enumerate(variables):
        eval_idx = (mask_flat[:, j] == 1.0) & ~np.isnan(y_true_flat[:, j])
        yt = y_true_flat[eval_idx, j]
        yp = y_pred_flat[eval_idx, j]
        t_std = train_stds[v]
        results[v] = compute_metrics_for_variable(yt, yp, train_std=t_std)

    def safe_nanmean(vals):
        valid = [x for x in vals if not np.isnan(x)]
        return float(np.mean(valid)) if valid else np.nan

    macro_mae = safe_nanmean([results[v]["mae"] for v in variables])
    macro_rmse = safe_nanmean([results[v]["rmse"] for v in variables])
    macro_r2 = safe_nanmean([results[v]["r2"] for v in variables])
    macro_bias = safe_nanmean([results[v]["bias"] for v in variables])
    macro_nrmse = safe_nanmean([results[v]["nrmse"] for v in variables])

    results["macro_average"] = {
        "mae": round(macro_mae, 4) if not np.isnan(macro_mae) else np.nan,
        "rmse": round(macro_rmse, 4) if not np.isnan(macro_rmse) else np.nan,
        "r2": round(macro_r2, 4) if not np.isnan(macro_r2) else np.nan,
        "bias": round(macro_bias, 4) if not np.isnan(macro_bias) else np.nan,
        "nrmse": round(macro_nrmse, 4) if not np.isnan(macro_nrmse) else np.nan,
    }

    return results


def stratify_metrics_by_duration_and_depth(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    M_mask: np.ndarray,
    r_hours: np.ndarray,       # (..., V) elapsed outage hours
    c_depth: np.ndarray,       # (..., 1) co-missing count {0..7}
    train_stds: Dict[str, float],
    gap_thresholds: List[float] = [6.0, 12.0, 24.0, 72.0, 168.0],
    depth_bins: List[Tuple[int, int]] = [(1, 1), (2, 2), (3, 7)],
) -> Dict[str, Dict]:
    """
    Stratifies metrics by gap duration and co-missing depth.
    """
    stratified = {"by_duration": {}, "by_depth": {}}

    # By duration
    for h in gap_thresholds:
        # Evaluate cells where outage duration reached at least h hours
        dur_mask = M_mask * (r_hours >= h)
        res = compute_evaluation_metrics(y_true, y_pred, dur_mask, train_stds)
        stratified["by_duration"][f">={int(h)}h"] = res

    # By co-missing depth
    for d_min, d_max in depth_bins:
        label = f"depth_{d_min}" if d_min == d_max else f"depth_{d_min}_to_{d_max}"
        depth_match = (c_depth >= d_min) & (c_depth <= d_max)  # (..., 1)
        depth_mask = M_mask * depth_match.astype(np.float32)
        res = compute_evaluation_metrics(y_true, y_pred, depth_mask, train_stds)
        stratified["by_depth"][label] = res

    return stratified
