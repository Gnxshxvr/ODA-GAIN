"""
Unified dataset pipeline linking loader, QC, splitting, and train-only scaling.
"""
from typing import Dict, NamedTuple, Optional
import pandas as pd
from src.dataset.loader import load_raw_site_dataframe
from src.dataset.qc import apply_qc
from src.dataset.scaler import TrainZScoreScaler
from src.dataset.split import SplitBoundaries, compute_split_boundaries, partition_dataframe_by_split


class ProcessedSiteDataset(NamedTuple):
    site: str
    raw_df: pd.DataFrame
    qc_df: pd.DataFrame
    qc_stats: Dict[str, int]
    boundaries: SplitBoundaries
    raw_splits: Dict[str, pd.DataFrame]
    norm_splits: Dict[str, pd.DataFrame]
    scaler: TrainZScoreScaler


def prepare_site_dataset(
    site: str,
    data_dir: str = ".",
    external_scaler: Optional[TrainZScoreScaler] = None,
) -> ProcessedSiteDataset:
    """
    Prepares a site dataset:
    1. Loads raw CSV data from the site's ZIP.
    2. Applies locked QC rules.
    3. Computes chronological 70/10/20 boundaries over common-valid universe.
    4. Partitions into train, val, test.
    5. Normalizes using train-only scaler (or provided external scaler for LOSO).
    """
    raw_df = load_raw_site_dataframe(site, data_dir=data_dir)
    qc_df, qc_stats = apply_qc(raw_df)
    boundaries = compute_split_boundaries(qc_df)
    raw_splits = partition_dataframe_by_split(qc_df, boundaries)

    if external_scaler is None:
        scaler = TrainZScoreScaler()
        scaler.fit(raw_splits["train"])
    else:
        scaler = external_scaler

    norm_splits = {
        split_name: scaler.transform(split_df)
        for split_name, split_df in raw_splits.items()
    }

    return ProcessedSiteDataset(
        site=site,
        raw_df=raw_df,
        qc_df=qc_df,
        qc_stats=qc_stats,
        boundaries=boundaries,
        raw_splits=raw_splits,
        norm_splits=norm_splits,
        scaler=scaler,
    )
