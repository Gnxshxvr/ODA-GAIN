"""
CWGAIN-GP baseline per Wang et al. (2024 KBS).
Contextual-cue conditioned GAIN with WGAN-GP regularization.
Computes window-level contextual cues (local observed mean and variance) and concatenates them with z and m.
"""
from typing import Tuple
import torch
import torch.nn as nn
from src.features.hint import sample_hint_torch
from src.models.critic import GainCritic
from src.models.generator import GRUGenerator, hard_imputation
from src.models.losses import wgan_critic_loss, wgan_generator_loss


def extract_contextual_cues(z: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """
    Computes contextual cues: time-averaged observed mean and variance across the window.
    z: (B, T, V), m: (B, T, V)
    Returns cues expanded to (B, T, 2*V): [mean_cues; std_cues]
    """
    B, T, V = z.shape
    count = torch.sum(m, dim=1, keepdim=True) + 1e-8  # (B, 1, V)
    mean_cue = torch.sum(z, dim=1, keepdim=True) / count  # (B, 1, V)
    var_cue = torch.sum(m * ((z - mean_cue) ** 2), dim=1, keepdim=True) / count
    std_cue = torch.sqrt(var_cue + 1e-8)

    cues = torch.cat([mean_cue, std_cue], dim=-1)  # (B, 1, 2*V)
    return cues.expand(-1, T, -1)  # (B, T, 2*V)


class CWGAINGP(nn.Module):
    def __init__(self, input_dim: int = 7, hidden_dim: int = 128, lambda_gp: float = 10.0, alpha: float = 1.0):
        super().__init__()
        # Input to generator: z (7) + m (7) + cues (14) = 28
        gen_in_dim = input_dim * 4
        self.generator = GRUGenerator(input_dim=gen_in_dim, hidden_dim=hidden_dim, output_dim=input_dim)
        self.critic = GainCritic(input_dim=14, hidden_dim=hidden_dim, output_dim=input_dim, mode="wgan")
        self.lambda_gp = lambda_gp
        self.alpha = alpha

    def forward(self, z: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cues = extract_contextual_cues(z, m)
        g = torch.cat([z, m, cues], dim=-1)
        x_hat = self.generator(g)
        x_imp = hard_imputation(z, m, x_hat)
        return x_hat, x_imp

    def compute_critic_step(self, x: torch.Tensor, z: torch.Tensor, m: torch.Tensor, device: torch.device) -> torch.Tensor:
        with torch.no_grad():
            cues = extract_contextual_cues(z, m)
            g = torch.cat([z, m, cues], dim=-1)
            x_hat = self.generator(g)
            x_imp = hard_imputation(x, m, x_hat)

        h = sample_hint_torch(m, p_hint=0.9, device=device)
        v_fake = torch.cat([x_imp, h], dim=-1)
        v_real = torch.cat([x, h], dim=-1)

        loss_d, _, _ = wgan_critic_loss(self.critic, v_fake, v_real, m, lambda_gp=self.lambda_gp, device=device)
        return loss_d

    def compute_generator_step(self, x: torch.Tensor, z: torch.Tensor, m: torch.Tensor, device: torch.device):
        cues = extract_contextual_cues(z, m)
        g = torch.cat([z, m, cues], dim=-1)
        x_hat = self.generator(g)
        x_imp = hard_imputation(x, m, x_hat)

        h = sample_hint_torch(m, p_hint=0.9, device=device)
        v_fake = torch.cat([x_imp, h], dim=-1)

        loss_g, adv, rec = wgan_generator_loss(self.critic, v_fake, m, x, x_hat, alpha=self.alpha)
        return loss_g, adv, rec
