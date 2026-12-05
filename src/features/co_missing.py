"""
Simultaneous co-missing depth computation per oda_gain_spec_v1.1.md Section 8.
c_t = sum_j (1 - m_t,j) in {0..7}
c_hat_t = c_t / 7.0 in [0, 1]
"""
import numpy as np


def compute_co_missing_depth(mask: np.ndarray, n_vars: int = 7) -> np.ndarray:
    """
    Computes normalized co-missing depth c_hat.
    mask: shape (N, V) or (B, T, V) with values in {0, 1}
    Returns:
    c_hat: shape (N, 1) or (B, T, 1) with values in [0, 1]
    """
    missing = (1.0 - mask).astype(np.float32)
    # Sum across variable axis (last axis)
    c = np.sum(missing, axis=-1, keepdims=True)
    c_hat = c / float(n_vars)
    return c_hat.astype(np.float32)
