"""
Leave-One-Site-Out (LOSO) Generalization per Phase 10 & Phase 12.
Trains on N-1 sites, fits scaler strictly on training sites, and tests on held-out site.
"""
import os
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import torch

from src.dataset.loader import LOCKED_SITES
from src.dataset.pipeline import prepare_site_dataset
from src.dataset.scaler import TrainZScoreScaler
from src.dataset.windowing import WindowBatch, extract_windows
from src.evaluation.evaluator import evaluate_model_on_test_windows
from src.masking.engine import MaskingEngine
from src.masking.vault import MaskVault
from src.models.oda_gain import ODAGAIN
from src.training.checkpoint import save_checkpoint


def run_loso_fold(
    held_out_site: str,
    train_sites: Optional[List[str]] = None,
    scenario: str = "S4",
    seed_idx: int = 1,
    max_epochs: int = 50,
    patience: int = 10,
    device: Optional[torch.device] = None,
    checkpoint_dir: Optional[str] = "checkpoints/loso",
    vault: Optional[MaskVault] = None,
    verbose: bool = False,
) -> Dict:
    """
    Executes one LOSO fold:
    - Held-out site is strictly tested.
    - Scaler is fitted on pooled training splits of other sites only.
    """
    if device is None:
        device = torch.device("cpu")
    if vault is None:
        vault = MaskVault()

    if train_sites is None:
        train_sites = [s for s in LOCKED_SITES if s != held_out_site]

    if held_out_site in train_sites:
        raise ValueError(f"Held out site '{held_out_site}' must not be in training sites list!")

    # 1. Load datasets for training sites
    train_dfs = []
    for site in train_sites:
        ds = prepare_site_dataset(site)
        train_dfs.append(ds.raw_splits["train"])

    # 2. Fit pooled scaler strictly on training sites
    pooled_scaler = TrainZScoreScaler()
    pooled_scaler.fit_pooled(train_dfs)

    # 3. Extract, populate split-continuous features, and pool across training sites
    from src.dataset.windowing import populate_window_batch_features

    mask_engine = MaskingEngine(site="POOLED", scenario=scenario, seed_idx=seed_idx)

    pooled_train_vals, pooled_train_ts = [], []
    pooled_train_m, pooled_train_z = [], []
    pooled_train_r, pooled_train_c = [], []
    pooled_train_tau, pooled_train_M = [], []

    pooled_val_vals, pooled_val_ts = [], []
    pooled_val_m, pooled_val_z = [], []
    pooled_val_r, pooled_val_c = [], []
    pooled_val_tau, pooled_val_M = [], []

    for site in train_sites:
        ds = prepare_site_dataset(site, external_scaler=pooled_scaler)
        wb_tr = extract_windows(ds.norm_splits["train"], window_length=336, stride=48)
        wb_va = extract_windows(ds.norm_splits["val"], window_length=336, stride=48)

        # Split-continuous features for training split of this site
        m_tr, M_tr = mask_engine.generate_split_scenario_mask(ds.raw_splits["train"])
        wb_tr_feat = populate_window_batch_features(wb_tr, ds.raw_splits["train"], m_tr, M_tr)

        # Split-continuous features for validation split of this site
        m_va, M_va = mask_engine.generate_split_scenario_mask(ds.raw_splits["val"])
        wb_va_feat = populate_window_batch_features(wb_va, ds.raw_splits["val"], m_va, M_va)

        if len(wb_tr_feat.values) > 0:
            pooled_train_vals.append(wb_tr_feat.values)
            pooled_train_ts.append(wb_tr_feat.timestamps)
            pooled_train_m.append(wb_tr_feat.m)
            pooled_train_z.append(wb_tr_feat.z)
            pooled_train_r.append(wb_tr_feat.r_hat)
            pooled_train_c.append(wb_tr_feat.c_hat)
            pooled_train_tau.append(wb_tr_feat.tau)
            pooled_train_M.append(wb_tr_feat.M)

        if len(wb_va_feat.values) > 0:
            pooled_val_vals.append(wb_va_feat.values)
            pooled_val_ts.append(wb_va_feat.timestamps)
            pooled_val_m.append(wb_va_feat.m)
            pooled_val_z.append(wb_va_feat.z)
            pooled_val_r.append(wb_va_feat.r_hat)
            pooled_val_c.append(wb_va_feat.c_hat)
            pooled_val_tau.append(wb_va_feat.tau)
            pooled_val_M.append(wb_va_feat.M)

    train_batch = WindowBatch(
        values=np.concatenate(pooled_train_vals, axis=0),
        timestamps=np.concatenate(pooled_train_ts, axis=0),
        window_indices=[],
        m=np.concatenate(pooled_train_m, axis=0),
        z=np.concatenate(pooled_train_z, axis=0),
        r_hat=np.concatenate(pooled_train_r, axis=0),
        c_hat=np.concatenate(pooled_train_c, axis=0),
        tau=np.concatenate(pooled_train_tau, axis=0),
        M=np.concatenate(pooled_train_M, axis=0),
    )
    val_batch = WindowBatch(
        values=np.concatenate(pooled_val_vals, axis=0),
        timestamps=np.concatenate(pooled_val_ts, axis=0),
        window_indices=[],
        m=np.concatenate(pooled_val_m, axis=0),
        z=np.concatenate(pooled_val_z, axis=0),
        r_hat=np.concatenate(pooled_val_r, axis=0),
        c_hat=np.concatenate(pooled_val_c, axis=0),
        tau=np.concatenate(pooled_val_tau, axis=0),
        M=np.concatenate(pooled_val_M, axis=0),
    )

    # 4. Train ODA-GAIN
    from src.training.trainer import train_oda_gain
    model = ODAGAIN(ablation_id="A4")

    train_stats = train_oda_gain(
        model=model,
        train_batch=train_batch,
        val_batch=val_batch,
        scaler=pooled_scaler,
        masking_engine=mask_engine,
        max_epochs=max_epochs,
        patience=patience,
        device=device,
        verbose=verbose,
    )

    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
        ckpt_path = os.path.join(checkpoint_dir, f"loso_{held_out_site}_seed{seed_idx}.pt")
        save_checkpoint({
            "model_state_dict": model.state_dict(),
            "held_out_site": held_out_site,
            "train_sites": train_sites,
            "scenario": scenario,
            "seed_idx": seed_idx,
            "code_version": "v3.0-clean-repair",
        }, ckpt_path)

    # 5. Prepare held-out test site using pooled training scaler
    ds_heldout = prepare_site_dataset(held_out_site, external_scaler=pooled_scaler)
    wb_test = extract_windows(ds_heldout.norm_splits["test"], window_length=336, is_test=True)

    eval_res = evaluate_model_on_test_windows(
        model=model,
        test_batch=wb_test,
        scaler=pooled_scaler,
        site=held_out_site,
        scenario=scenario,
        seed=seed_idx,
        vault=vault,
        device=device,
    )

    return {
        "code_version": "v3.0-clean-repair",
        "held_out_site": held_out_site,
        "train_sites": train_sites,
        "scenario": scenario,
        "seed_idx": seed_idx,
        "train_stats": train_stats,
        "test_results": eval_res,
    }
