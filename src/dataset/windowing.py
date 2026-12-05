"""
Window slicing over continuous common-valid runs per dataset_lock_specification.md Section 7.
- Every window lies entirely inside a continuous common-valid run (all 7 observed post-QC).
- Windows never cross train/val/test split boundaries.
- Train/Validation: sliding stride = 48 steps (1 day).
- Test: non-overlapping windows (stride = window_length) to eliminate double-counting.
"""
from typing import Dict, List, NamedTuple, Optional, Tuple
import numpy as np
import pandas as pd

TARGET_VARIABLES = ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]


class WindowBatch(NamedTuple):
    values: np.ndarray        # (N_windows, T, V) float32
    timestamps: np.ndarray    # (N_windows, T) datetime64[ns]
    window_indices: List[Tuple[int, int]] # list of (start_idx, end_idx) in the split df
    m: Optional[np.ndarray] = None        # (N_windows, T, V) float32 observation mask
    z: Optional[np.ndarray] = None        # (N_windows, T, V) float32 masked observations (values * m)
    r_hat: Optional[np.ndarray] = None    # (N_windows, T, V) float32 split-continuous run length
    c_hat: Optional[np.ndarray] = None    # (N_windows, T, 1) float32 co-missing depth
    tau: Optional[np.ndarray] = None      # (N_windows, T, 4) float32 temporal harmonics
    M: Optional[np.ndarray] = None        # (N_windows, T, V) float32 artificial missingness mask


def find_continuous_common_runs(df_split: pd.DataFrame) -> List[Tuple[int, int]]:
    """
    Identifies contiguous index ranges [start, end) where all 7 target variables are observed.
    """
    valid = np.ones(len(df_split), dtype=bool)
    for v in TARGET_VARIABLES:
        valid &= ~df_split[v].isna().values

    padded = np.concatenate([[False], valid, [False]])
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]  # exclusive

    runs = [(int(s), int(e)) for s, e in zip(starts, ends)]
    return runs


def extract_windows(
    df_split: pd.DataFrame,
    window_length: int = 336,
    stride: int = 48,
    is_test: bool = False,
) -> WindowBatch:
    """
    Extracts windows from continuous common-valid runs of a split dataframe.
    If is_test is True, stride is overridden to window_length (non-overlapping).
    """
    if is_test:
        stride = window_length  # Mandatory non-overlapping test windows

    runs = find_continuous_common_runs(df_split)
    
    val_cols = [df_split[v].values.astype(np.float32) for v in TARGET_VARIABLES]
    values_matrix = np.column_stack(val_cols)  # (N_rows, V)
    ts_array = df_split["TIMESTAMP_START"].values  # (N_rows,)

    window_values = []
    window_ts = []
    window_indices = []

    for s, e in runs:
        run_len = e - s
        if run_len < window_length:
            continue
        
        # Slicing with specified stride
        curr = s
        while curr + window_length <= e:
            w_val = values_matrix[curr : curr + window_length]
            w_ts = ts_array[curr : curr + window_length]
            
            # Assert zero missing values in common-valid window
            assert not np.isnan(w_val).any(), "Found NaN in common-valid window prior to artificial masking!"
            
            window_values.append(w_val)
            window_ts.append(w_ts)
            window_indices.append((curr, curr + window_length))
            curr += stride

    if len(window_values) == 0:
        empty_vals = np.empty((0, window_length, len(TARGET_VARIABLES)), dtype=np.float32)
        empty_ts = np.empty((0, window_length), dtype="datetime64[ns]")
        return WindowBatch(values=empty_vals, timestamps=empty_ts, window_indices=[])

    return WindowBatch(
        values=np.stack(window_values, axis=0),
        timestamps=np.stack(window_ts, axis=0),
        window_indices=window_indices,
    )


def populate_window_batch_features(
    wb: WindowBatch,
    df_split: pd.DataFrame,
    m_split: np.ndarray,
    M_split: Optional[np.ndarray] = None,
) -> WindowBatch:
    """
    Slices split-continuous features (r_t, c_t, tau, m, z, M) for each window in wb.
    r_t is computed across the ENTIRE split BEFORE slicing per Phase 2.
    """
    from src.features.run_length import compute_split_run_length
    from src.features.co_missing import compute_co_missing_depth
    from src.features.temporal import compute_temporal_context

    assert m_split.shape[0] == len(df_split), f"m_split length ({m_split.shape[0]}) mismatch with df_split ({len(df_split)})"
    assert m_split.shape[1] == len(TARGET_VARIABLES), "m_split variable count mismatch"

    r_split = compute_split_run_length(m_split, dt=0.5, window_hours=168.0)
    c_split = compute_co_missing_depth(m_split, n_vars=len(TARGET_VARIABLES))
    tau_split = compute_temporal_context(df_split["TIMESTAMP_START"].values)

    m_list = []
    z_list = []
    r_list = []
    c_list = []
    tau_list = []
    M_list = []

    for i, (s, e) in enumerate(wb.window_indices):
        w_val = wb.values[i]
        w_m = m_split[s:e]
        w_z = w_val * w_m
        w_r = r_split[s:e]
        w_c = c_split[s:e]
        w_tau = tau_split[s:e]
        w_M = M_split[s:e] if M_split is not None else (1.0 - w_m)

        m_list.append(w_m)
        z_list.append(w_z)
        r_list.append(w_r)
        c_list.append(w_c)
        tau_list.append(w_tau)
        M_list.append(w_M)

    if len(m_list) == 0:
        return wb

    return WindowBatch(
        values=wb.values,
        timestamps=wb.timestamps,
        window_indices=wb.window_indices,
        m=np.stack(m_list, axis=0).astype(np.float32),
        z=np.stack(z_list, axis=0).astype(np.float32),
        r_hat=np.stack(r_list, axis=0).astype(np.float32),
        c_hat=np.stack(c_list, axis=0).astype(np.float32),
        tau=np.stack(tau_list, axis=0).astype(np.float32),
        M=np.stack(M_list, axis=0).astype(np.float32),
    )
