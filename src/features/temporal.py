"""
Diurnal and seasonal harmonic temporal context tau_t in R^4 per oda_gain_spec_v1.1.md Section 6.2.
tau_t = [ sin(2pi H/24), cos(2pi H/24), sin(2pi D/365.25), cos(2pi D/365.25) ]
"""
import numpy as np
import pandas as pd


def compute_temporal_context(timestamps: np.ndarray) -> np.ndarray:
    """
    Computes 4D temporal harmonic features from an array of timestamps.
    timestamps: shape (N,) or (B, T) of pd.Timestamp or np.datetime64
    Returns:
    tau: shape (..., 4) float32
    """
    orig_shape = timestamps.shape
    flat_ts = timestamps.ravel()

    # Convert to pandas DatetimeIndex for vector property access
    dti = pd.to_datetime(flat_ts)
    hours = dti.hour.values + dti.minute.values / 60.0
    day_of_year = dti.dayofyear.values

    sin_hour = np.sin(2.0 * np.pi * hours / 24.0)
    cos_hour = np.cos(2.0 * np.pi * hours / 24.0)
    sin_doy = np.sin(2.0 * np.pi * day_of_year / 365.25)
    cos_doy = np.cos(2.0 * np.pi * day_of_year / 365.25)

    tau_flat = np.column_stack([sin_hour, cos_hour, sin_doy, cos_doy]).astype(np.float32)
    new_shape = orig_shape + (4,)
    return tau_flat.reshape(new_shape)
