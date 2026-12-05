"""
Outage scenario masking functions per dataset_lock_specification.md Section 6.
- S1: MCAR (5%, 10%, 20%)
- S2: Contiguous single-variable outages (6, 12, 24, 72, 168 hours)
- S3: Single-sensor outages (24–168 hours, rotating across variables)
- S4: Simultaneous outages (2 and 3 variables, 6–72 hours)
All masks produce binary indicators M where M[t, j] = 1 means artificially masked.
Observation mask seen by model is m = 1 - M.
"""
from typing import List, Optional, Tuple
import numpy as np

# Deterministic fallback seed (repair of audit issue E21): no production or
# reproducibility path may depend on unseeded randomness. Callers that need a
# distinct draw must pass an explicit generator; omitting one yields this fixed,
# documented stream rather than a fresh entropy source.
DEFAULT_RNG_SEED = 20260101


def generate_mcar_mask(
    T: int,
    V: int,
    rate: float = 0.10,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    S1: MCAR (random missingness).
    Each cell is masked with probability `rate`.
    """
    if rng is None:
        rng = np.random.default_rng(DEFAULT_RNG_SEED)
    M = rng.binomial(1, rate, size=(T, V)).astype(np.float32)
    return M


def generate_contiguous_single_var_mask(
    T: int,
    V: int,
    gap_hours: float = 24.0,
    var_idx: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    S2: Contiguous single-variable outage.
    Blocks of length gap_hours (step count = gap_hours / 0.5).
    """
    if rng is None:
        rng = np.random.default_rng(DEFAULT_RNG_SEED)
    M = np.zeros((T, V), dtype=np.float32)
    gap_steps = int(round(gap_hours / 0.5))
    gap_steps = min(gap_steps, T)

    if var_idx is None:
        var_idx = int(rng.integers(0, V))

    max_start = max(0, T - gap_steps)
    start_step = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
    M[start_step : start_step + gap_steps, var_idx] = 1.0
    return M


def generate_single_sensor_outage_mask(
    T: int,
    V: int,
    var_idx: int,
    gap_hours: float = 72.0,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    S3: Single-sensor outage for a specific variable across 24-168 hours.
    Rotates across all 7 variables.
    """
    if rng is None:
        rng = np.random.default_rng(DEFAULT_RNG_SEED)
    M = np.zeros((T, V), dtype=np.float32)
    gap_steps = int(round(gap_hours / 0.5))
    gap_steps = min(gap_steps, T)

    max_start = max(0, T - gap_steps)
    start_step = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
    M[start_step : start_step + gap_steps, var_idx] = 1.0
    return M


def generate_simultaneous_multi_sensor_mask(
    T: int,
    V: int,
    n_vars: int = 2,
    gap_hours: float = 24.0,
    var_indices: Optional[List[int]] = None,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    S4: Simultaneous multi-sensor outage (2 or 3 variables fail concurrently).
    """
    if rng is None:
        rng = np.random.default_rng(DEFAULT_RNG_SEED)
    M = np.zeros((T, V), dtype=np.float32)
    gap_steps = int(round(gap_hours / 0.5))
    gap_steps = min(gap_steps, T)

    if var_indices is None:
        n_vars = min(n_vars, V)
        chosen_vars = rng.choice(V, size=n_vars, replace=False).tolist()
    else:
        chosen_vars = var_indices

    max_start = max(0, T - gap_steps)
    start_step = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0

    for v in chosen_vars:
        M[start_step : start_step + gap_steps, v] = 1.0

    return M
