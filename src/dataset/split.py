"""
Chronological 70% train / 10% val / 20% test split per dataset_lock_specification.md Section 3.
Computed over the common-valid set (all 7 locked columns observed after QC).
"""
from typing import Dict, NamedTuple
import numpy as np
import pandas as pd

TARGET_VARIABLES = ["TA", "RH", "P", "SW_IN", "SWC", "TS", "WS"]


class SplitBoundaries(NamedTuple):
    common_rows: int
    train_end_idx: int
    val_end_idx: int
    train_end_ts: pd.Timestamp
    val_end_ts: pd.Timestamp
    test_end_ts: pd.Timestamp


def compute_split_boundaries(df: pd.DataFrame) -> SplitBoundaries:
    """
    Computes chronological 70/10/20 boundaries based on the row count of common-valid observations.
    """
    valid = np.ones(len(df), dtype=bool)
    for v in TARGET_VARIABLES:
        valid &= ~df[v].isna().values

    common_indices = np.where(valid)[0]
    n_common = len(common_indices)
    if n_common == 0:
        raise ValueError("No common-valid rows found in dataframe.")

    n_train = int(n_common * 0.70)
    n_val = int(n_common * 0.10)

    train_cutoff_idx = common_indices[n_train - 1]
    val_cutoff_idx = common_indices[n_train + n_val - 1]
    test_cutoff_idx = common_indices[-1]

    train_end_ts = df["TIMESTAMP_START"].iloc[train_cutoff_idx]
    val_end_ts = df["TIMESTAMP_START"].iloc[val_cutoff_idx]
    test_end_ts = df["TIMESTAMP_START"].iloc[test_cutoff_idx]

    return SplitBoundaries(
        common_rows=n_common,
        train_end_idx=train_cutoff_idx,
        val_end_idx=val_cutoff_idx,
        train_end_ts=train_end_ts,
        val_end_ts=val_end_ts,
        test_end_ts=test_end_ts,
    )


def partition_dataframe_by_split(df: pd.DataFrame, boundaries: SplitBoundaries) -> Dict[str, pd.DataFrame]:
    """
    Partitions the dataframe chronologically:
    - train: rows up to train_end_idx (inclusive)
    - val: rows from train_end_idx + 1 up to val_end_idx (inclusive)
    - test: rows from val_end_idx + 1 onwards
    """
    df_train = df.iloc[: boundaries.train_end_idx + 1].copy()
    df_val = df.iloc[boundaries.train_end_idx + 1 : boundaries.val_end_idx + 1].copy()
    df_test = df.iloc[boundaries.val_end_idx + 1 :].copy()

    return {"train": df_train, "val": df_val, "test": df_test}
