"""
Classical and statistical imputation baselines per dataset_lock_specification.md Section 10.
- Median
- LOCF (Last Observation Carried Forward)
- Linear Interpolation
- Cubic Spline
- Seasonal Climatology (diurnal hour x month mean)
- kNN (k in {5, 10, 20})
- MICE (Iterative Chained Equations via sklearn IterativeImputer)
All baselines receive identical test windows, masks, and splits.
Hard replacement is preserved: observed cells (m=1) remain unchanged.
"""
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, KNNImputer

TARGET_VARIABLES = ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]


def impute_median(
    values_batch: np.ndarray,
    mask_batch: np.ndarray,
    train_medians: Dict[str, float],
) -> np.ndarray:
    """
    Per-variable median imputation computed from training split.
    """
    B, T, V = values_batch.shape
    imputed = values_batch.copy()
    for j, v in enumerate(TARGET_VARIABLES):
        med = train_medians[v]
        missing = (mask_batch[:, :, j] == 0.0)
        imputed[missing, j] = med
    return imputed


def impute_locf(
    values_batch: np.ndarray,
    mask_batch: np.ndarray,
    train_medians: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    Last Observation Carried Forward within each window.
    If missing at window start, falls back to training median (or window mean).
    """
    B, T, V = values_batch.shape
    imputed = values_batch.copy()

    for b in range(B):
        for j in range(V):
            last_val = train_medians[TARGET_VARIABLES[j]] if train_medians else 0.0
            for t in range(T):
                if mask_batch[b, t, j] == 1.0:
                    last_val = values_batch[b, t, j]
                else:
                    imputed[b, t, j] = last_val
    return imputed


def impute_linear_interpolation(
    values_batch: np.ndarray,
    mask_batch: np.ndarray,
    train_medians: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    Linear interpolation along time for missing gaps.
    Boundary extrapolations fall back to nearest valid observation or train median.
    """
    B, T, V = values_batch.shape
    imputed = values_batch.copy()
    time_steps = np.arange(T)

    for b in range(B):
        for j in range(V):
            obs_mask = (mask_batch[b, :, j] == 1.0)
            if not obs_mask.any():
                imputed[b, :, j] = train_medians[TARGET_VARIABLES[j]] if train_medians else 0.0
                continue
            if obs_mask.all():
                continue

            x_obs = time_steps[obs_mask]
            y_obs = values_batch[b, obs_mask, j]

            # Linear interpolation with constant nearest boundary extrapolation
            f = interp1d(x_obs, y_obs, kind="linear", bounds_error=False, fill_value=(y_obs[0], y_obs[-1]))
            interp_vals = f(time_steps)
            imputed[b, ~obs_mask, j] = interp_vals[~obs_mask]

    return imputed


def impute_cubic_spline(
    values_batch: np.ndarray,
    mask_batch: np.ndarray,
    train_medians: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    Cubic spline interpolation along time.
    Falls back to linear if fewer than 4 observed points exist.
    """
    B, T, V = values_batch.shape
    imputed = values_batch.copy()
    time_steps = np.arange(T)

    for b in range(B):
        for j in range(V):
            obs_mask = (mask_batch[b, :, j] == 1.0)
            n_obs = int(obs_mask.sum())
            if n_obs < 4:
                # Fall back to linear interpolation if < 4 points for cubic
                sub_val = values_batch[b : b + 1, :, j : j + 1]
                sub_mask = mask_batch[b : b + 1, :, j : j + 1]
                imputed[b : b + 1, :, j : j + 1] = impute_linear_interpolation(
                    sub_val, sub_mask, train_medians
                )
                continue

            x_obs = time_steps[obs_mask]
            y_obs = values_batch[b, obs_mask, j]

            try:
                f = interp1d(x_obs, y_obs, kind="cubic", bounds_error=False, fill_value=(y_obs[0], y_obs[-1]))
                interp_vals = f(time_steps)
                imputed[b, ~obs_mask, j] = interp_vals[~obs_mask]
            except Exception:
                # Fallback to linear on singular/degenerate matrix
                f = interp1d(x_obs, y_obs, kind="linear", bounds_error=False, fill_value=(y_obs[0], y_obs[-1]))
                interp_vals = f(time_steps)
                imputed[b, ~obs_mask, j] = interp_vals[~obs_mask]

    return imputed


class SeasonalClimatologyImputer:
    """
    Seasonal Climatology: Lookup table of mean values indexed by (month, hour_of_day).
    Fitted strictly on training split.
    """
    def __init__(self):
        self.table: Dict[Tuple[int, float], Dict[str, float]] = {}
        self.train_medians: Dict[str, float] = {}

    def fit(self, df_train: pd.DataFrame):
        ts = pd.to_datetime(df_train["TIMESTAMP_START"])
        months = ts.dt.month.values
        hours = ts.dt.hour.values + ts.dt.minute.values / 60.0

        for v in TARGET_VARIABLES:
            self.train_medians[v] = float(df_train[v].dropna().median())

        df_temp = df_train[TARGET_VARIABLES].copy()
        df_temp["month"] = months
        df_temp["hour"] = hours

        grouped = df_temp.groupby(["month", "hour"]).mean()
        for (m, h), row in grouped.iterrows():
            self.table[(int(m), float(h))] = {v: float(row[v]) for v in TARGET_VARIABLES}

    def impute(self, values_batch: np.ndarray, mask_batch: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
        B, T, V = values_batch.shape
        imputed = values_batch.copy()
        dti = pd.to_datetime(timestamps.ravel())
        months = dti.month.values.reshape(B, T)
        hours = (dti.hour.values + dti.minute.values / 60.0).reshape(B, T)

        for b in range(B):
            for t in range(T):
                key = (int(months[b, t]), float(hours[b, t]))
                clim_means = self.table.get(key, self.train_medians)
                for j, v in enumerate(TARGET_VARIABLES):
                    if mask_batch[b, t, j] == 0.0:
                        val = clim_means.get(v, self.train_medians[v])
                        imputed[b, t, j] = val if not np.isnan(val) else self.train_medians[v]
        return imputed


def impute_knn(
    values_batch: np.ndarray,
    mask_batch: np.ndarray,
    n_neighbors: int = 5,
    train_medians: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    kNN imputation using Euclidean distance across multivariate observations.
    Applied per window.
    """
    B, T, V = values_batch.shape
    imputed = values_batch.copy()

    for b in range(B):
        w_val = values_batch[b].copy()
        missing = (mask_batch[b] == 0.0)
        w_val[missing] = np.nan

        # If all missing for some rows, KNNImputer needs fallback
        try:
            imputer = KNNImputer(n_neighbors=n_neighbors, weights="distance")
            res = imputer.fit_transform(w_val)
            # Fill any remaining NaNs with median
            if np.isnan(res).any() and train_medians:
                for j, v in enumerate(TARGET_VARIABLES):
                    res[np.isnan(res[:, j]), j] = train_medians[v]
            imputed[b, missing] = res[missing]
        except Exception:
            # Fallback to linear interpolation
            sub_val = values_batch[b : b + 1]
            sub_mask = mask_batch[b : b + 1]
            imputed[b : b + 1] = impute_linear_interpolation(sub_val, sub_mask, train_medians)

    return imputed


def impute_mice(
    values_batch: np.ndarray,
    mask_batch: np.ndarray,
    max_iter: int = 20,
    train_medians: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    Multivariate Imputation by Chained Equations (MICE) via IterativeImputer.
    """
    B, T, V = values_batch.shape
    imputed = values_batch.copy()

    for b in range(B):
        w_val = values_batch[b].copy()
        missing = (mask_batch[b] == 0.0)
        w_val[missing] = np.nan

        try:
            imputer = IterativeImputer(max_iter=max_iter, random_state=42)
            res = imputer.fit_transform(w_val)
            if np.isnan(res).any() and train_medians:
                for j, v in enumerate(TARGET_VARIABLES):
                    res[np.isnan(res[:, j]), j] = train_medians[v]
            imputed[b, missing] = res[missing]
        except Exception:
            # Fallback to linear
            sub_val = values_batch[b : b + 1]
            sub_mask = mask_batch[b : b + 1]
            imputed[b : b + 1] = impute_linear_interpolation(sub_val, sub_mask, train_medians)

    return imputed
