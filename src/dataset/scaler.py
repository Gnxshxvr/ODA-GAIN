"""
Z-score standardization fitted strictly on the TRAIN split per dataset_lock_specification.md Section 4.
Never fits on validation, test, or full records.
"""
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

TARGET_VARIABLES = ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]


class TrainZScoreScaler:
    def __init__(self):
        self.mean: Dict[str, float] = {}
        self.std: Dict[str, float] = {}
        self.is_fitted: bool = False

    def fit(self, df_train: pd.DataFrame, variables: Optional[List[str]] = None):
        """
        Fits per-variable mean and std strictly on observed cells of the training dataframe.
        """
        if variables is None:
            variables = TARGET_VARIABLES

        for v in variables:
            vals = df_train[v].dropna().values.astype(np.float64)
            if len(vals) == 0:
                raise ValueError(f"Cannot fit scaler: zero observed values for variable '{v}' in training split.")
            m = float(np.mean(vals))
            s = float(np.std(vals))
            if s == 0.0 or np.isnan(s):
                s = 1.0  # safety against constant series
            self.mean[v] = m
            self.std[v] = s

        self.is_fitted = True

    def fit_pooled(self, df_train_list: List[pd.DataFrame], variables: Optional[List[str]] = None):
        """
        Fits pooled per-variable mean and std across training splits of multiple sites (for LOSO / cross-site).
        Never includes held-out site.
        """
        if variables is None:
            variables = TARGET_VARIABLES

        for v in variables:
            all_vals = []
            for df in df_train_list:
                vals = df[v].dropna().values.astype(np.float64)
                if len(vals) > 0:
                    all_vals.append(vals)
            if not all_vals:
                raise ValueError(f"No observed values found for variable '{v}' across pooled training sites.")
            concatenated = np.concatenate(all_vals)
            m = float(np.mean(concatenated))
            s = float(np.std(concatenated))
            if s == 0.0 or np.isnan(s):
                s = 1.0
            self.mean[v] = m
            self.std[v] = s

        self.is_fitted = True

    def transform(self, df: pd.DataFrame, variables: Optional[List[str]] = None) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Scaler must be fitted before calling transform.")
        if variables is None:
            variables = TARGET_VARIABLES

        df_out = df.copy()
        for v in variables:
            vals = df_out[v].values.astype(np.float64)
            m = self.mean[v]
            s = self.std[v]
            df_out[v] = (vals - m) / s
        return df_out

    def inverse_transform(self, arr: np.ndarray, variables: Optional[List[str]] = None) -> np.ndarray:
        """
        Inverts standardization: x_raw = x_norm * std + mean.
        arr shape: (..., V)
        """
        if not self.is_fitted:
            raise RuntimeError("Scaler must be fitted before calling inverse_transform.")
        if variables is None:
            variables = TARGET_VARIABLES

        out = arr.copy()
        for j, v in enumerate(variables):
            out[..., j] = out[..., j] * self.std[v] + self.mean[v]
        return out

    def to_dict(self) -> Dict[str, Dict[str, float]]:
        return {"mean": self.mean, "std": self.std}

    @classmethod
    def from_dict(cls, d: Dict[str, Dict[str, float]]) -> "TrainZScoreScaler":
        scaler = cls()
        scaler.mean = {k: float(v) for k, v in d["mean"].items()}
        scaler.std = {k: float(v) for k, v in d["std"].items()}
        scaler.is_fitted = True
        return scaler
