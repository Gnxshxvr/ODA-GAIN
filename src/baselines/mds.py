"""
MDS (Marginal Distribution Sampling) Retrospective Imputation Baseline
Following Reichstein et al. (2005) "On the separation of net ecosystem exchange
into assimilation and ecosystem respiration: review and improved algorithm",
Global Change Biology 11, 1424–1439.

CRITICAL METHODOLOGICAL CLASSIFICATION:
MDS is a RETROSPECTIVE baseline (accesses neighboring observations across ±7 to ±14 days).
It is NOT a forward-causal streaming model. It represents the historical domain gold-standard
for offline eddy covariance flux gap filling.

ANTI-LEAKAGE GUARANTEES:
1. Target value at evaluation cell (t, j) NEVER enters the candidate pool.
2. Only cells marked as OBSERVED (mask == 1.0) in the masked test sequence are eligible candidates.
3. Artificially hidden evaluation cells (mask == 0.0) are strictly excluded from candidates.
4. Operates strictly in physical units (SW_IN ±50 W/m², TA ±2.5 °C, RH ±5.0 %).
5. Returns NaN for unresolvable cells (no fabricated values); tracks exact coverage.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

TARGET_VARIABLES = ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]

# Meteorological index mapping
MET_INDICES = {
    "TA": 0,      # Air Temperature (°C), tolerance ±2.5
    "RH": 1,      # Relative Humidity (%), tolerance ±5.0
    "SW_IN": 3,   # Incoming Shortwave Radiation (W/m²), tolerance ±50.0
}


def impute_mds(
    values_batch: np.ndarray,
    mask_batch: np.ndarray,
    timestamps: np.ndarray,
    target_variables: Optional[List[str]] = None,
    sw_in_tol: float = 50.0,
    ta_tol: float = 2.5,
    rh_tol: float = 5.0,
    window_days_narrow: float = 7.0,
    window_days_wide: float = 14.0,
    hour_tol: float = 1.0,
    min_candidates: int = 1,
    fallback_medians: Optional[Dict[str, float]] = None,
) -> Tuple[np.ndarray, Dict[str, any]]:
    """
    Imputes missing values using classical Marginal Distribution Sampling (MDS).

    Args:
        values_batch: (B, T, V) or (N, V) array of values in physical units.
        mask_batch: (B, T, V) or (N, V) binary mask (1.0 = observed, 0.0 = missing).
        timestamps: (B, T) or (N,) array of np.datetime64 or pd.Timestamp.
        target_variables: List of V variable names (defaults to TARGET_VARIABLES).
        sw_in_tol: SW_IN tolerance in W/m² (default 50.0).
        ta_tol: TA tolerance in °C (default 2.5).
        rh_tol: RH tolerance in % (default 5.0).
        window_days_narrow: narrow search window in days (default 7.0).
        window_days_wide: wide search window in days (default 14.0).
        hour_tol: time-of-day tolerance in hours (default 1.0).
        min_candidates: minimum matching observations required to aggregate.
        fallback_medians: optional dict of per-variable medians for unresolved cells.

    Returns:
        imputed: array with same shape as values_batch in physical units.
        stats: dictionary with imputation counts, coverage, and tier breakdowns.
    """
    if target_variables is None:
        target_variables = TARGET_VARIABLES

    orig_shape = values_batch.shape
    V = orig_shape[-1]

    # Flatten batch and time to 2D for chronological sequence search
    flat_vals = values_batch.reshape(-1, V).astype(np.float64)
    flat_mask = mask_batch.reshape(-1, V).astype(np.float64)
    N = len(flat_vals)

    # Convert timestamps to integer seconds and fractional hour-of-day
    dti = pd.to_datetime(timestamps.ravel())
    ts_sec = (dti.astype("int64") // 10**9).values
    ts_hour = (dti.hour.values + dti.minute.values / 60.0 + dti.second.values / 3600.0).astype(np.float64)

    sec_narrow = int(window_days_narrow * 86400)
    sec_wide = int(window_days_wide * 86400)

    tolerances = {
        MET_INDICES["SW_IN"]: sw_in_tol,
        MET_INDICES["TA"]: ta_tol,
        MET_INDICES["RH"]: rh_tol,
    }

    imputed_flat = flat_vals.copy()

    total_missing = 0
    resolved_count = 0
    unresolved_count = 0
    tier_counts = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}

    # Iterate variable-by-variable (Target-Variable Aware)
    for j in range(V):
        v_name = target_variables[j]
        missing_indices = np.where(flat_mask[:, j] == 0.0)[0]
        total_missing += len(missing_indices)

        for i in missing_indices:
            t_eval = ts_sec[i]
            h_eval = ts_hour[i]

            # Candidate temporal boundaries (wide search window ±14 days)
            left_wide = np.searchsorted(ts_sec, t_eval - sec_wide, side="left")
            right_wide = np.searchsorted(ts_sec, t_eval + sec_wide, side="right")

            # Slice candidate segment
            cand_indices = np.arange(left_wide, right_wide)
            # Anti-leakage: candidate MUST NOT be evaluation point itself (k != i)
            # and MUST be observed for target variable j (flat_mask[k, j] == 1.0 and not NaN)
            valid_cand_mask = (
                (cand_indices != i)
                & (flat_mask[cand_indices, j] == 1.0)
                & ~np.isnan(flat_vals[cand_indices, j])
            )
            cand_indices = cand_indices[valid_cand_mask]

            if len(cand_indices) == 0:
                unresolved_count += 1
                tier_counts[7] += 1
                if fallback_medians and v_name in fallback_medians:
                    imputed_flat[i, j] = fallback_medians[v_name]
                else:
                    imputed_flat[i, j] = np.nan
                continue

            cand_sec = ts_sec[cand_indices]
            cand_hour = ts_hour[cand_indices]
            cand_vals = flat_vals[cand_indices]
            cand_masks = flat_mask[cand_indices]

            # Temporal masks
            in_narrow = np.abs(cand_sec - t_eval) <= sec_narrow
            in_wide = np.abs(cand_sec - t_eval) <= sec_wide

            # Diurnal hour matching (circular distance modulo 24)
            hour_diff = np.abs(cand_hour - h_eval)
            hour_diff = np.minimum(hour_diff, 24.0 - hour_diff)
            match_hour = hour_diff <= hour_tol

            # Available meteorological variables at evaluation timestamp i (excluding target j)
            avail_met = [
                idx for name, idx in MET_INDICES.items()
                if idx != j and flat_mask[i, idx] == 1.0
            ]

            def match_met_vars(cand_sub_idx):
                """Check if candidate observations match available met conditions within tolerances."""
                if len(avail_met) == 0 or len(cand_sub_idx) == 0:
                    return np.zeros(len(cand_sub_idx), dtype=bool)
                m_ok = np.ones(len(cand_sub_idx), dtype=bool)
                for m_idx in avail_met:
                    tol = tolerances[m_idx]
                    # Candidate must also have observed met variable
                    m_obs = cand_masks[cand_sub_idx, m_idx] == 1.0
                    m_diff = np.abs(cand_vals[cand_sub_idx, m_idx] - flat_vals[i, m_idx])
                    m_ok &= m_obs & (m_diff <= tol)
                return m_ok

            def match_sw_in(cand_sub_idx):
                """Check if candidate matches SW_IN tolerance specifically."""
                sw_idx = MET_INDICES["SW_IN"]
                if sw_idx == j or flat_mask[i, sw_idx] != 1.0 or len(cand_sub_idx) == 0:
                    return np.zeros(len(cand_sub_idx), dtype=bool)
                sw_obs = cand_masks[cand_sub_idx, sw_idx] == 1.0
                sw_diff = np.abs(cand_vals[cand_sub_idx, sw_idx] - flat_vals[i, sw_idx])
                return sw_obs & (sw_diff <= sw_in_tol)

            pred_val = None
            assigned_tier = None

            # --- TIER 1: All available met variables match within ±7 days ---
            if len(avail_met) >= 2:
                idx_narrow = np.where(in_narrow)[0]
                met_ok = match_met_vars(idx_narrow)
                selected = idx_narrow[met_ok]
                if len(selected) >= min_candidates:
                    pred_val = float(np.mean(cand_vals[selected, j]))
                    assigned_tier = 1

            # --- TIER 2: SW_IN matches and same hour within ±7 days ---
            if pred_val is None:
                idx_narrow = np.where(in_narrow & match_hour)[0]
                sw_ok = match_sw_in(idx_narrow)
                selected = idx_narrow[sw_ok]
                if len(selected) >= min_candidates:
                    pred_val = float(np.mean(cand_vals[selected, j]))
                    assigned_tier = 2

            # --- TIER 3: Same hour within ±7 days (Mean Diurnal Variation) ---
            if pred_val is None:
                selected = np.where(in_narrow & match_hour)[0]
                if len(selected) >= min_candidates:
                    pred_val = float(np.mean(cand_vals[selected, j]))
                    assigned_tier = 3

            # --- TIER 4: All available met variables match within ±14 days ---
            if pred_val is None and len(avail_met) >= 2:
                idx_wide = np.where(in_wide)[0]
                met_ok = match_met_vars(idx_wide)
                selected = idx_wide[met_ok]
                if len(selected) >= min_candidates:
                    pred_val = float(np.mean(cand_vals[selected, j]))
                    assigned_tier = 4

            # --- TIER 5: SW_IN matches and same hour within ±14 days ---
            if pred_val is None:
                idx_wide = np.where(in_wide & match_hour)[0]
                sw_ok = match_sw_in(idx_wide)
                selected = idx_wide[sw_ok]
                if len(selected) >= min_candidates:
                    pred_val = float(np.mean(cand_vals[selected, j]))
                    assigned_tier = 5

            # --- TIER 6: Same hour within ±14 days (Extended MDV) ---
            if pred_val is None:
                selected = np.where(in_wide & match_hour)[0]
                if len(selected) >= min_candidates:
                    pred_val = float(np.mean(cand_vals[selected, j]))
                    assigned_tier = 6

            # --- TIER 7: Unresolved ---
            if pred_val is not None and not np.isnan(pred_val):
                imputed_flat[i, j] = pred_val
                resolved_count += 1
                tier_counts[assigned_tier] += 1
            else:
                unresolved_count += 1
                tier_counts[7] += 1
                if fallback_medians and v_name in fallback_medians:
                    imputed_flat[i, j] = fallback_medians[v_name]
                else:
                    imputed_flat[i, j] = np.nan

    coverage_pct = (resolved_count / total_missing * 100.0) if total_missing > 0 else 100.0

    stats = {
        "total_target_cells": int(total_missing),
        "successfully_imputed": int(resolved_count),
        "unresolved": int(unresolved_count),
        "coverage_pct": round(float(coverage_pct), 2),
        "tier_counts": {
            "tier_1_strict_met_7d": tier_counts[1],
            "tier_2_sw_hour_7d": tier_counts[2],
            "tier_3_mdv_7d": tier_counts[3],
            "tier_4_strict_met_14d": tier_counts[4],
            "tier_5_sw_hour_14d": tier_counts[5],
            "tier_6_mdv_14d": tier_counts[6],
            "tier_7_unresolved": tier_counts[7],
        },
    }

    return imputed_flat.reshape(orig_shape).astype(np.float32), stats
