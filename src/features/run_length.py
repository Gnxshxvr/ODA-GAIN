"""
Backward-looking elapsed outage run-length computation per oda_gain_spec_v1.1.md Section 7.
- Computed on the complete masked sequence BEFORE window slicing, or synchronously per window.
- Backward-looking only (never exposes total, future, or remaining outage duration).
- Convention:
  - Observed cell (m=1): r_t = 0.0 hours
  - First missing cell after an observed cell (m=0): r_t = 0.5 hours
  - Contiguous missing step k: r_t = k * 0.5 hours
  - Normalized: r_hat = min(r, W) / W in [0, 1]
"""
from typing import Optional
import numpy as np


def compute_elapsed_run_length(
    mask_seq: np.ndarray,
    dt: float = 0.5,
    window_hours: float = 168.0,
    prior_r: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    mask_seq: (N, V) array of binary masks (1=observed, 0=missing)
    dt: sampling interval in hours (0.5)
    window_hours: window cap in hours W (168.0 for 7-day default)
    prior_r: optional (V,) array of elapsed hours immediately prior to t=0.
             If None, any missing cell before the first observation gets W per spec §7.1.

    Returns:
    r_hat: (N, V) normalized run-length array in [0, 1]
    """
    assert mask_seq.ndim == 2, f"mask_seq must be 2D (N, V), got shape {mask_seq.shape}"
    N, V = mask_seq.shape

    r = np.zeros((N, V), dtype=np.float32)
    curr_r = np.full(V, -1.0, dtype=np.float32) if prior_r is None else np.copy(prior_r).astype(np.float32)

    for t in range(N):
        for j in range(V):
            if mask_seq[t, j] == 1.0:
                curr_r[j] = 0.0
                r[t, j] = 0.0
            else:
                if curr_r[j] < 0.0:
                    r[t, j] = window_hours
                else:
                    curr_r[j] += dt
                    r[t, j] = curr_r[j]

    r_hat = np.minimum(r, window_hours) / window_hours
    return r_hat.astype(np.float32)


def compute_split_run_length(
    split_mask: np.ndarray,
    dt: float = 0.5,
    window_hours: float = 168.0,
) -> np.ndarray:
    """
    Computes elapsed run-length across the entire chronological split sequence (N_split, V)
    prior to any window slicing per spec §7.1.
    """
    return compute_elapsed_run_length(split_mask, dt=dt, window_hours=window_hours, prior_r=None)


def compute_windowed_run_length(
    window_masks: np.ndarray,
    dt: float = 0.5,
    window_hours: float = 168.0,
    prior_r_batch: Optional[np.ndarray] = None,
    contiguous: bool = False,
) -> np.ndarray:
    """
    [LEGACY HELPER - PRESERVED FOR HISTORICAL EXPERIMENTS, TESTS & BASELINE REPRODUCTION PER PHASE 8]
    For window batches (B, T, V): computes run length along the time dimension T for each window.
    Strictly backward-looking with 0.5h step-1 convention.
    When contiguous=True (e.g. non-overlapping sequential test windows),
    the ending elapsed run length of window b propagates to window b+1,
    preventing window boundaries from artificially resetting r_t.
    """
    B, T, V = window_masks.shape
    r_hat_batch = np.zeros((B, T, V), dtype=np.float32)

    curr_prior = None if prior_r_batch is None else np.copy(prior_r_batch[0])

    for b in range(B):
        if prior_r_batch is not None and not contiguous:
            curr_prior = prior_r_batch[b]

        # Compute for window b
        r_unnorm = np.zeros((T, V), dtype=np.float32)
        curr_r = np.full(V, -1.0, dtype=np.float32) if curr_prior is None else np.copy(curr_prior).astype(np.float32)

        for t in range(T):
            for j in range(V):
                if window_masks[b, t, j] == 1.0:
                    curr_r[j] = 0.0
                    r_unnorm[t, j] = 0.0
                else:
                    if curr_r[j] < 0.0:
                        curr_r[j] = window_hours
                        r_unnorm[t, j] = window_hours
                    else:
                        curr_r[j] += dt
                        r_unnorm[t, j] = curr_r[j]

        r_hat_batch[b] = np.minimum(r_unnorm, window_hours) / window_hours

        if contiguous:
            curr_prior = np.copy(curr_r)

    return r_hat_batch
