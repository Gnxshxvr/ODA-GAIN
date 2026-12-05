"""
SAITS and CSDI baseline implementations per Phase 13 & Literature Novelty Audit.
- SAITS: Dual self-attention imputation network (Du et al. 2023 ESWA).
- CSDI: Conditional Score-based Diffusion Imputation (Tashiro et al. 2021 NeurIPS).
  CSDI point prediction is the mean of 50 generated diffusion samples.
"""
from typing import Tuple
import numpy as np
import torch
import torch.nn as nn
from src.models.generator import hard_imputation


class SAITSBlock(nn.Module):
    """Dual Multi-Head Attention block for SAITS."""
    def __init__(self, d_model: int = 64, n_heads: int = 4, d_ff: int = 128, dropout: float = 0.1):
        super().__init__()
        self.attn1 = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.attn2 = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # First attention layer
        attn_out1, _ = self.attn1(x, x, x)
        x = self.norm1(x + attn_out1)

        # Second attention layer
        attn_out2, _ = self.attn2(x, x, x)
        x = self.norm2(x + attn_out2)

        # Feed-forward
        ffn_out = self.ffn(x)
        x = self.norm3(x + ffn_out)
        return x


class SAITS(nn.Module):
    def __init__(self, input_dim: int = 7, d_model: int = 64, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.input_dim = input_dim
        # Input is [z; m] -> 14
        self.embedding = nn.Linear(input_dim * 2, d_model)
        self.layers = nn.ModuleList([SAITSBlock(d_model=d_model, n_heads=n_heads) for _ in range(n_layers)])
        self.readout = nn.Linear(d_model, input_dim)

    def forward(self, z: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_in = torch.cat([z, m], dim=-1)
        h = self.embedding(x_in)
        for layer in self.layers:
            h = layer(h)
        x_hat = self.readout(h)
        x_imp = hard_imputation(z, m, x_hat)
        return x_hat, x_imp


class CSDIDiffusion(nn.Module):
    """
    Conditional Score-based Diffusion Imputation (CSDI).
    Point prediction: mean of 50 generated samples per Phase 13.
    """
    def __init__(self, input_dim: int = 7, hidden_dim: int = 64, n_steps: int = 20):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.n_steps = n_steps

        # Diffusion schedule
        self.register_buffer("betas", torch.linspace(1e-4, 0.05, n_steps))
        self.register_buffer("alphas", 1.0 - torch.linspace(1e-4, 0.05, n_steps))
        self.register_buffer("alphas_cumprod", torch.cumprod(1.0 - torch.linspace(1e-4, 0.05, n_steps), dim=0))

        # Score / Denoising network
        # Inputs: noisy x_t (7) + condition [z; m] (14) + step embedding (hidden_dim)
        self.step_embed = nn.Embedding(n_steps, hidden_dim)
        in_dim = input_dim * 3 + hidden_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, input_dim),
        )

    def forward_score(self, x_noisy: torch.Tensor, z: torch.Tensor, m: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        B, T, V = x_noisy.shape
        t_emb = self.step_embed(step).unsqueeze(1).expand(-1, T, -1)  # (B, T, hidden_dim)
        inp = torch.cat([x_noisy, z, m, t_emb], dim=-1)
        return self.net(inp)

    def sample_point_prediction(
        self,
        z: torch.Tensor,
        m: torch.Tensor,
        n_samples: int = 50,
    ) -> torch.Tensor:
        """
        Generates n_samples (default 50) diffusion trajectories and returns their mean.
        Observed values are clamped (hard imputation).
        """
        B, T, V = z.shape
        device = z.device
        all_samples = []

        with torch.no_grad():
            for _ in range(n_samples):
                # Start from pure Gaussian noise
                x_curr = torch.randn_like(z)
                for s in reversed(range(self.n_steps)):
                    step_tensor = torch.full((B,), s, dtype=torch.long, device=device)
                    pred_noise = self.forward_score(x_curr, z, m, step_tensor)

                    beta_t = self.betas[s].to(device)
                    alpha_t = self.alphas[s].to(device)
                    alpha_bar_t = self.alphas_cumprod[s].to(device)

                    if s > 0:
                        noise = torch.randn_like(x_curr)
                    else:
                        noise = torch.zeros_like(x_curr)

                    x_curr = (1.0 / torch.sqrt(alpha_t)) * (
                        x_curr - (beta_t / torch.sqrt(1.0 - alpha_bar_t)) * pred_noise
                    ) + torch.sqrt(beta_t) * noise

                    # Conditioning: clamp observed cells
                    x_curr = m * z + (1.0 - m) * x_curr

                all_samples.append(x_curr)

        # Average 50 samples for point prediction
        sample_stack = torch.stack(all_samples, dim=0)  # (50, B, T, V)
        point_pred = torch.mean(sample_stack, dim=0)    # (B, T, V)
        return point_pred
