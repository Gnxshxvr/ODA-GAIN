"""
Training loop per oda_gain_spec_v1.1.md Section 10.
- Optimizer: Adam lr=1e-4, beta=(0.5, 0.9), gradient clip 1.0
- n_critic = 5 critic updates per generator update
- Validation NRMSE early stopping (patience 10)
- Preserves best validation checkpoint
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.dataset.scaler import TrainZScoreScaler
from src.dataset.windowing import WindowBatch
from src.evaluation.metrics import compute_evaluation_metrics
from src.features.co_missing import compute_co_missing_depth
from src.features.run_length import compute_windowed_run_length
from src.features.temporal import compute_temporal_context
from src.masking.engine import MaskingEngine
from src.models.oda_gain import ODAGAIN
from src.training.checkpoint import save_checkpoint
from src.training.early_stopping import EarlyStopping


def train_oda_gain(
    model: ODAGAIN,
    train_batch: WindowBatch,
    val_batch: WindowBatch,
    scaler: TrainZScoreScaler,
    masking_engine: MaskingEngine,
    batch_size: int = 64,
    lr: float = 1e-4,
    betas: Tuple[float, float] = (0.5, 0.9),
    grad_clip: float = 1.0,
    max_epochs: int = 100,
    patience: int = 10,
    n_critic: int = 5,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str] = None,
    verbose: bool = False,
) -> Dict:
    if device is None:
        device = torch.device("cpu")

    model.to(device)

    # Separate optimizers for Generator and Critic
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=lr, betas=betas)
    opt_d = torch.optim.Adam(model.critic.parameters(), lr=lr, betas=betas)

    early_stopping = EarlyStopping(patience=patience)

    # Validation tensors (pre-computed split features or fallback)
    if val_batch.r_hat is not None:
        val_x = val_batch.values
        val_z = val_batch.z
        val_m = val_batch.m
        val_M = val_batch.M if val_batch.M is not None else (1.0 - val_m)
        val_r = val_batch.r_hat
        val_c = val_batch.c_hat
        val_tau = val_batch.tau
    else:
        val_x = val_batch.values
        val_z, val_m, val_M = masking_engine.apply_mask_to_batch(val_x)
        val_r = compute_windowed_run_length(val_m, dt=0.5, window_hours=168.0, contiguous=True)
        val_c = compute_co_missing_depth(val_m, n_vars=7)
        val_tau = compute_temporal_context(val_batch.timestamps)

    val_tensors = {
        "x": torch.tensor(val_x, dtype=torch.float32, device=device),
        "z": torch.tensor(val_z, dtype=torch.float32, device=device),
        "m": torch.tensor(val_m, dtype=torch.float32, device=device),
        "M": val_M,
        "r_hat": torch.tensor(val_r, dtype=torch.float32, device=device),
        "c_hat": torch.tensor(val_c, dtype=torch.float32, device=device),
        "tau": torch.tensor(val_tau, dtype=torch.float32, device=device),
    }

    # Training data (pre-computed split features or fallback)
    if train_batch.r_hat is not None:
        train_x = train_batch.values
        train_z = train_batch.z
        train_m = train_batch.m
        train_r = train_batch.r_hat
        train_c = train_batch.c_hat
        train_tau = train_batch.tau
    else:
        if model.ablation_id in ["A2", "A4"]:
            raise ValueError(
                f"CRITICAL [Phase 8]: Missing pre-computed split-continuous r_hat for ablation {model.ablation_id}. "
                "Silent fallback to window-local r_t is strictly prohibited in V3 production."
            )
        train_x = train_batch.values
        train_ts = train_batch.timestamps
        train_tau = compute_temporal_context(train_ts)
        train_z, train_m, _ = masking_engine.apply_mask_to_batch(train_x)
        # Legacy window-local helper preserved for non-outage ablations per Phase 8
        train_r = compute_windowed_run_length(train_m, dt=0.5, window_hours=168.0)
        train_c = compute_co_missing_depth(train_m, n_vars=7)

    N_train, T, V = train_x.shape

    # Pre-load training tensors to device for maximum GPU training efficiency
    t_train_x = torch.tensor(train_x, dtype=torch.float32, device=device)
    t_train_z = torch.tensor(train_z, dtype=torch.float32, device=device)
    t_train_m = torch.tensor(train_m, dtype=torch.float32, device=device)
    t_train_r = torch.tensor(train_r, dtype=torch.float32, device=device)
    t_train_c = torch.tensor(train_c, dtype=torch.float32, device=device)
    t_train_tau = torch.tensor(train_tau, dtype=torch.float32, device=device)

    history: List[Dict] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        # Shuffle window indices per epoch
        perm = np.random.permutation(N_train)
        n_batches = int(np.ceil(N_train / batch_size))

        epoch_d_loss = []
        epoch_g_loss = []

        for b_idx in range(n_batches):
            batch_indices = perm[b_idx * batch_size : (b_idx + 1) * batch_size]
            t_x = t_train_x[batch_indices]
            t_z = t_train_z[batch_indices]
            t_m = t_train_m[batch_indices]
            t_r = t_train_r[batch_indices]
            t_c = t_train_c[batch_indices]
            t_tau = t_train_tau[batch_indices]

            # Step 1: Critic updates (n_critic times)
            for _ in range(n_critic):
                opt_d.zero_grad()
                loss_d = model.compute_critic_step(t_x, t_z, t_m, r_hat=t_r, c_hat=t_c, tau=t_tau, device=device)
                assert torch.isfinite(loss_d), f"Non-finite critic loss {loss_d.item()} at epoch {epoch}"
                loss_d.backward()
                nn.utils.clip_grad_norm_(model.critic.parameters(), grad_clip)
                opt_d.step()
                epoch_d_loss.append(loss_d.item())

            # Step 2: Generator update (1 time)
            opt_g.zero_grad()
            loss_g, _, _ = model.compute_generator_step(t_x, t_z, t_m, r_hat=t_r, c_hat=t_c, tau=t_tau, device=device)
            assert torch.isfinite(loss_g), f"Non-finite generator loss {loss_g.item()} at epoch {epoch}"
            loss_g.backward()
            nn.utils.clip_grad_norm_(model.generator.parameters(), grad_clip)
            opt_g.step()
            epoch_g_loss.append(loss_g.item())

        # Validation Step
        model.eval()
        with torch.no_grad():
            _, val_x_imp = model(
                val_tensors["z"],
                val_tensors["m"],
                r_hat=val_tensors["r_hat"],
                c_hat=val_tensors["c_hat"],
                tau=val_tensors["tau"],
            )
            val_pred_norm = val_x_imp.cpu().numpy()
            val_true_norm = val_tensors["x"].cpu().numpy()

            # Inverse-transform to raw scale
            val_pred_raw = scaler.inverse_transform(val_pred_norm)
            val_true_raw = scaler.inverse_transform(val_true_norm)

            metrics = compute_evaluation_metrics(
                val_true_raw,
                val_pred_raw,
                val_tensors["M"],
                train_stds=scaler.std,
            )
            val_nrmse = metrics["macro_average"]["nrmse"]

        is_best = early_stopping.update(val_nrmse, epoch, model)

        record = {
            "epoch": epoch,
            "d_loss": float(np.mean(epoch_d_loss)) if epoch_d_loss else 0.0,
            "g_loss": float(np.mean(epoch_g_loss)) if epoch_g_loss else 0.0,
            "val_nrmse": val_nrmse,
            "val_mae": metrics["macro_average"]["mae"],
            "val_rmse": metrics["macro_average"]["rmse"],
            "is_best": is_best,
        }
        history.append(record)

        if verbose and (epoch % 5 == 0 or is_best or epoch == 1):
            print(
                f"Epoch {epoch:3d} | D_loss: {record['d_loss']:7.4f} | G_loss: {record['g_loss']:7.4f} | "
                f"Val NRMSE: {val_nrmse:6.4f} {'*' if is_best else ' '}"
            )

        if early_stopping.should_stop:
            if verbose:
                print(f"Early stopping triggered at epoch {epoch}. Best epoch was {early_stopping.best_epoch}.")
            break

    # Restore best checkpoint
    early_stopping.restore_best_weights(model)

    if checkpoint_path:
        save_checkpoint({
            "model_state_dict": model.state_dict(),
            "best_epoch": early_stopping.best_epoch,
            "best_val_nrmse": early_stopping.best_score,
            "code_version": "v2.0-clean-repair",
            "history": history,
        }, checkpoint_path)

    return {
        "best_epoch": early_stopping.best_epoch,
        "best_val_nrmse": early_stopping.best_score,
        "history": history,
    }
