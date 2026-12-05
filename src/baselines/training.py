"""
Genuine training pipelines for all six learned baselines per Decision 2 of ODA-GAIN Repair Blueprint.
- GRU-D
- BRITS
- CWGAIN-GP
- GRUI-GAN
- SAITS
- CSDI
Each baseline implements genuine forward passes, loss computation, backpropagation,
optimizer updates, validation early stopping, and checkpoint saving.
"""
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.baselines.brits import BRITS
from src.baselines.cwgain import CWGAINGP
from src.baselines.gru_d import GRUD
from src.baselines.grui_gan import GRUIGAN
from src.baselines.saits_csdi import CSDIDiffusion, SAITS
from src.dataset.scaler import TrainZScoreScaler
from src.dataset.windowing import WindowBatch
from src.evaluation.metrics import compute_evaluation_metrics
from src.features.run_length import compute_windowed_run_length
from src.masking.engine import MaskingEngine
from src.models.losses import reconstruction_loss
from src.training.checkpoint import save_checkpoint
from src.training.early_stopping import EarlyStopping


def train_grud(
    model: GRUD,
    train_batch: WindowBatch,
    val_batch: WindowBatch,
    scaler: TrainZScoreScaler,
    masking_engine: MaskingEngine,
    batch_size: int = 64,
    lr: float = 1e-3,
    max_epochs: int = 50,
    patience: int = 10,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict:
    if device is None:
        device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    early_stopping = EarlyStopping(patience=patience)

    val_x = val_batch.values
    val_z, val_m, val_M = masking_engine.apply_mask_to_batch(val_x)
    val_delta = compute_windowed_run_length(val_m, dt=0.5, window_hours=168.0, contiguous=True)

    t_val_x = torch.tensor(val_x, dtype=torch.float32, device=device)
    t_val_z = torch.tensor(val_z, dtype=torch.float32, device=device)
    t_val_m = torch.tensor(val_m, dtype=torch.float32, device=device)
    t_val_delta = torch.tensor(val_delta, dtype=torch.float32, device=device)

    train_x = train_batch.values
    N_train, T, V = train_x.shape

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = np.random.permutation(N_train)
        n_batches = int(np.ceil(N_train / batch_size))

        for b_idx in range(n_batches):
            idx = perm[b_idx * batch_size : (b_idx + 1) * batch_size]
            b_x = train_x[idx]
            b_z, b_m, _ = masking_engine.apply_mask_to_batch(b_x)
            b_delta = compute_windowed_run_length(b_m, dt=0.5, window_hours=168.0)

            t_x = torch.tensor(b_x, dtype=torch.float32, device=device)
            t_z = torch.tensor(b_z, dtype=torch.float32, device=device)
            t_m = torch.tensor(b_m, dtype=torch.float32, device=device)
            t_delta = torch.tensor(b_delta, dtype=torch.float32, device=device)

            optimizer.zero_grad()
            x_hat, x_imp = model(t_z, t_m, t_delta)
            loss = reconstruction_loss(t_x, x_hat, t_m)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            _, v_imp_tensor = model(t_val_z, t_val_m, t_val_delta)
            v_imp = v_imp_tensor.cpu().numpy()
            v_raw_pred = scaler.inverse_transform(v_imp)
            v_raw_true = scaler.inverse_transform(val_x)
            metrics = compute_evaluation_metrics(v_raw_true, v_raw_pred, val_M, train_stds=scaler.std)
            val_nrmse = metrics["macro_average"]["nrmse"]

        is_best = early_stopping.update(val_nrmse, epoch, model)
        if early_stopping.should_stop:
            break

    early_stopping.restore_best_weights(model)
    if checkpoint_path:
        save_checkpoint({"state_dict": model.state_dict(), "best_val_nrmse": early_stopping.best_score}, checkpoint_path)

    return {"best_epoch": early_stopping.best_epoch, "best_val_nrmse": early_stopping.best_score}


def train_brits(
    model: BRITS,
    train_batch: WindowBatch,
    val_batch: WindowBatch,
    scaler: TrainZScoreScaler,
    masking_engine: MaskingEngine,
    batch_size: int = 64,
    lr: float = 1e-3,
    max_epochs: int = 50,
    patience: int = 10,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict:
    if device is None:
        device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    early_stopping = EarlyStopping(patience=patience)

    val_x = val_batch.values
    val_z, val_m, val_M = masking_engine.apply_mask_to_batch(val_x)
    val_delta = compute_windowed_run_length(val_m, dt=0.5, window_hours=168.0, contiguous=True)

    t_val_x = torch.tensor(val_x, dtype=torch.float32, device=device)
    t_val_z = torch.tensor(val_z, dtype=torch.float32, device=device)
    t_val_m = torch.tensor(val_m, dtype=torch.float32, device=device)
    t_val_delta = torch.tensor(val_delta, dtype=torch.float32, device=device)

    train_x = train_batch.values
    N_train, T, V = train_x.shape

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = np.random.permutation(N_train)
        n_batches = int(np.ceil(N_train / batch_size))

        for b_idx in range(n_batches):
            idx = perm[b_idx * batch_size : (b_idx + 1) * batch_size]
            b_x = train_x[idx]
            b_z, b_m, _ = masking_engine.apply_mask_to_batch(b_x)
            b_delta = compute_windowed_run_length(b_m, dt=0.5, window_hours=168.0)

            t_x = torch.tensor(b_x, dtype=torch.float32, device=device)
            t_z = torch.tensor(b_z, dtype=torch.float32, device=device)
            t_m = torch.tensor(b_m, dtype=torch.float32, device=device)
            t_delta = torch.tensor(b_delta, dtype=torch.float32, device=device)

            optimizer.zero_grad()
            # Forward and backward passes
            x_hat_f, _ = model.rits_f(t_z, t_m, t_delta)
            
            # Backward direction: flip time axis
            z_rev = torch.flip(t_z, dims=[1])
            m_rev = torch.flip(t_m, dims=[1])
            delta_rev = torch.flip(t_delta, dims=[1])
            x_hat_b, _ = model.rits_b(z_rev, m_rev, delta_rev)
            x_hat_b = torch.flip(x_hat_b, dims=[1])

            loss_f = reconstruction_loss(t_x, x_hat_f, t_m)
            loss_b = reconstruction_loss(t_x, x_hat_b, t_m)
            loss_cons = torch.mean((x_hat_f - x_hat_b) ** 2)
            total_loss = loss_f + loss_b + 0.1 * loss_cons

            total_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            v_imp = model(t_val_z, t_val_m, t_val_delta).cpu().numpy()
            v_raw_pred = scaler.inverse_transform(v_imp)
            v_raw_true = scaler.inverse_transform(val_x)
            metrics = compute_evaluation_metrics(v_raw_true, v_raw_pred, val_M, train_stds=scaler.std)
            val_nrmse = metrics["macro_average"]["nrmse"]

        is_best = early_stopping.update(val_nrmse, epoch, model)
        if early_stopping.should_stop:
            break

    early_stopping.restore_best_weights(model)
    if checkpoint_path:
        save_checkpoint({"state_dict": model.state_dict(), "best_val_nrmse": early_stopping.best_score}, checkpoint_path)

    return {"best_epoch": early_stopping.best_epoch, "best_val_nrmse": early_stopping.best_score}


def train_cwgain(
    model: CWGAINGP,
    train_batch: WindowBatch,
    val_batch: WindowBatch,
    scaler: TrainZScoreScaler,
    masking_engine: MaskingEngine,
    batch_size: int = 64,
    lr: float = 1e-4,
    max_epochs: int = 50,
    patience: int = 10,
    n_critic: int = 5,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict:
    if device is None:
        device = torch.device("cpu")
    model.to(device)
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(model.critic.parameters(), lr=lr, betas=(0.5, 0.9))
    early_stopping = EarlyStopping(patience=patience)

    val_x = val_batch.values
    val_z, val_m, val_M = masking_engine.apply_mask_to_batch(val_x)
    t_val_z = torch.tensor(val_z, dtype=torch.float32, device=device)
    t_val_m = torch.tensor(val_m, dtype=torch.float32, device=device)

    train_x = train_batch.values
    N_train, T, V = train_x.shape

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = np.random.permutation(N_train)
        n_batches = int(np.ceil(N_train / batch_size))

        for b_idx in range(n_batches):
            idx = perm[b_idx * batch_size : (b_idx + 1) * batch_size]
            b_x = train_x[idx]
            b_z, b_m, _ = masking_engine.apply_mask_to_batch(b_x)

            t_x = torch.tensor(b_x, dtype=torch.float32, device=device)
            t_z = torch.tensor(b_z, dtype=torch.float32, device=device)
            t_m = torch.tensor(b_m, dtype=torch.float32, device=device)

            for _ in range(n_critic):
                opt_d.zero_grad()
                loss_d = model.compute_critic_step(t_x, t_z, t_m, device=device)
                loss_d.backward()
                nn.utils.clip_grad_norm_(model.critic.parameters(), 1.0)
                opt_d.step()

            opt_g.zero_grad()
            loss_g, _, _ = model.compute_generator_step(t_x, t_z, t_m, device=device)
            loss_g.backward()
            nn.utils.clip_grad_norm_(model.generator.parameters(), 1.0)
            opt_g.step()

        # Validation
        model.eval()
        with torch.no_grad():
            _, v_imp = model(t_val_z, t_val_m)
            v_raw_pred = scaler.inverse_transform(v_imp.cpu().numpy())
            v_raw_true = scaler.inverse_transform(val_x)
            metrics = compute_evaluation_metrics(v_raw_true, v_raw_pred, val_M, train_stds=scaler.std)
            val_nrmse = metrics["macro_average"]["nrmse"]

        is_best = early_stopping.update(val_nrmse, epoch, model)
        if early_stopping.should_stop:
            break

    early_stopping.restore_best_weights(model)
    if checkpoint_path:
        save_checkpoint({"state_dict": model.state_dict(), "best_val_nrmse": early_stopping.best_score}, checkpoint_path)

    return {"best_epoch": early_stopping.best_epoch, "best_val_nrmse": early_stopping.best_score}


def train_gruigan(
    model: GRUIGAN,
    train_batch: WindowBatch,
    val_batch: WindowBatch,
    scaler: TrainZScoreScaler,
    masking_engine: MaskingEngine,
    batch_size: int = 64,
    lr: float = 1e-4,
    max_epochs: int = 50,
    patience: int = 10,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict:
    if device is None:
        device = torch.device("cpu")
    model.to(device)
    opt_g = torch.optim.Adam(model.generator.parameters(), lr=lr, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(model.critic.parameters(), lr=lr, betas=(0.5, 0.9))
    early_stopping = EarlyStopping(patience=patience)

    val_x = val_batch.values
    val_z, val_m, val_M = masking_engine.apply_mask_to_batch(val_x)
    val_delta = compute_windowed_run_length(val_m, dt=0.5, window_hours=168.0, contiguous=True)
    t_val_z = torch.tensor(val_z, dtype=torch.float32, device=device)
    t_val_m = torch.tensor(val_m, dtype=torch.float32, device=device)
    t_val_delta = torch.tensor(val_delta, dtype=torch.float32, device=device)

    train_x = train_batch.values
    N_train, T, V = train_x.shape

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = np.random.permutation(N_train)
        n_batches = int(np.ceil(N_train / batch_size))

        for b_idx in range(n_batches):
            idx = perm[b_idx * batch_size : (b_idx + 1) * batch_size]
            b_x = train_x[idx]
            b_z, b_m, _ = masking_engine.apply_mask_to_batch(b_x)
            b_delta = compute_windowed_run_length(b_m, dt=0.5, window_hours=168.0)

            t_x = torch.tensor(b_x, dtype=torch.float32, device=device)
            t_z = torch.tensor(b_z, dtype=torch.float32, device=device)
            t_m = torch.tensor(b_m, dtype=torch.float32, device=device)
            t_delta = torch.tensor(b_delta, dtype=torch.float32, device=device)

            opt_d.zero_grad()
            loss_d = model.compute_critic_step(t_x, t_z, t_m, t_delta, device=device)
            loss_d.backward()
            nn.utils.clip_grad_norm_(model.critic.parameters(), 1.0)
            opt_d.step()

            opt_g.zero_grad()
            loss_g, _, _ = model.compute_generator_step(t_x, t_z, t_m, t_delta, device=device)
            loss_g.backward()
            nn.utils.clip_grad_norm_(model.generator.parameters(), 1.0)
            opt_g.step()

        # Validation
        model.eval()
        with torch.no_grad():
            _, v_imp = model(t_val_z, t_val_m, t_val_delta)
            v_raw_pred = scaler.inverse_transform(v_imp.cpu().numpy())
            v_raw_true = scaler.inverse_transform(val_x)
            metrics = compute_evaluation_metrics(v_raw_true, v_raw_pred, val_M, train_stds=scaler.std)
            val_nrmse = metrics["macro_average"]["nrmse"]

        is_best = early_stopping.update(val_nrmse, epoch, model)
        if early_stopping.should_stop:
            break

    early_stopping.restore_best_weights(model)
    if checkpoint_path:
        save_checkpoint({"state_dict": model.state_dict(), "best_val_nrmse": early_stopping.best_score}, checkpoint_path)

    return {"best_epoch": early_stopping.best_epoch, "best_val_nrmse": early_stopping.best_score}


def train_saits(
    model: SAITS,
    train_batch: WindowBatch,
    val_batch: WindowBatch,
    scaler: TrainZScoreScaler,
    masking_engine: MaskingEngine,
    batch_size: int = 64,
    lr: float = 1e-3,
    max_epochs: int = 50,
    patience: int = 10,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict:
    if device is None:
        device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    early_stopping = EarlyStopping(patience=patience)

    val_x = val_batch.values
    val_z, val_m, val_M = masking_engine.apply_mask_to_batch(val_x)
    t_val_z = torch.tensor(val_z, dtype=torch.float32, device=device)
    t_val_m = torch.tensor(val_m, dtype=torch.float32, device=device)

    train_x = train_batch.values
    N_train, T, V = train_x.shape

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = np.random.permutation(N_train)
        n_batches = int(np.ceil(N_train / batch_size))

        for b_idx in range(n_batches):
            idx = perm[b_idx * batch_size : (b_idx + 1) * batch_size]
            b_x = train_x[idx]
            b_z, b_m, _ = masking_engine.apply_mask_to_batch(b_x)

            t_x = torch.tensor(b_x, dtype=torch.float32, device=device)
            t_z = torch.tensor(b_z, dtype=torch.float32, device=device)
            t_m = torch.tensor(b_m, dtype=torch.float32, device=device)

            optimizer.zero_grad()
            x_hat, _ = model(t_z, t_m)
            loss = reconstruction_loss(t_x, x_hat, t_m)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            _, v_imp = model(t_val_z, t_val_m)
            v_raw_pred = scaler.inverse_transform(v_imp.cpu().numpy())
            v_raw_true = scaler.inverse_transform(val_x)
            metrics = compute_evaluation_metrics(v_raw_true, v_raw_pred, val_M, train_stds=scaler.std)
            val_nrmse = metrics["macro_average"]["nrmse"]

        is_best = early_stopping.update(val_nrmse, epoch, model)
        if early_stopping.should_stop:
            break

    early_stopping.restore_best_weights(model)
    if checkpoint_path:
        save_checkpoint({"state_dict": model.state_dict(), "best_val_nrmse": early_stopping.best_score}, checkpoint_path)

    return {"best_epoch": early_stopping.best_epoch, "best_val_nrmse": early_stopping.best_score}


def train_csdi(
    model: CSDIDiffusion,
    train_batch: WindowBatch,
    val_batch: WindowBatch,
    scaler: TrainZScoreScaler,
    masking_engine: MaskingEngine,
    batch_size: int = 64,
    lr: float = 1e-3,
    max_epochs: int = 50,
    patience: int = 10,
    device: Optional[torch.device] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict:
    if device is None:
        device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    early_stopping = EarlyStopping(patience=patience)

    val_x = val_batch.values
    val_z, val_m, val_M = masking_engine.apply_mask_to_batch(val_x)
    t_val_z = torch.tensor(val_z, dtype=torch.float32, device=device)
    t_val_m = torch.tensor(val_m, dtype=torch.float32, device=device)

    train_x = train_batch.values
    N_train, T, V = train_x.shape

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = np.random.permutation(N_train)
        n_batches = int(np.ceil(N_train / batch_size))

        for b_idx in range(n_batches):
            idx = perm[b_idx * batch_size : (b_idx + 1) * batch_size]
            b_x = train_x[idx]
            b_z, b_m, _ = masking_engine.apply_mask_to_batch(b_x)

            t_x = torch.tensor(b_x, dtype=torch.float32, device=device)
            t_z = torch.tensor(b_z, dtype=torch.float32, device=device)
            t_m = torch.tensor(b_m, dtype=torch.float32, device=device)
            B = t_x.shape[0]

            # Sample diffusion timestep s
            s = torch.randint(0, model.n_steps, (B,), device=device)
            alpha_bar_s = model.alphas_cumprod[s].to(device).view(B, 1, 1)

            # Sample noise
            noise = torch.randn_like(t_x)
            x_noisy = torch.sqrt(alpha_bar_s) * t_x + torch.sqrt(1.0 - alpha_bar_s) * noise

            optimizer.zero_grad()
            pred_noise = model.forward_score(x_noisy, t_z, t_m, s)
            loss = torch.mean((pred_noise - noise) ** 2)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # Fast validation using 5 samples for early stopping efficiency
        model.eval()
        with torch.no_grad():
            v_imp = model.sample_point_prediction(t_val_z, t_val_m, n_samples=5)
            v_raw_pred = scaler.inverse_transform(v_imp.cpu().numpy())
            v_raw_true = scaler.inverse_transform(val_x)
            metrics = compute_evaluation_metrics(v_raw_true, v_raw_pred, val_M, train_stds=scaler.std)
            val_nrmse = metrics["macro_average"]["nrmse"]

        is_best = early_stopping.update(val_nrmse, epoch, model)
        if early_stopping.should_stop:
            break

    early_stopping.restore_best_weights(model)
    if checkpoint_path:
        save_checkpoint({"state_dict": model.state_dict(), "best_val_nrmse": early_stopping.best_score}, checkpoint_path)

    return {"best_epoch": early_stopping.best_epoch, "best_val_nrmse": early_stopping.best_score}
