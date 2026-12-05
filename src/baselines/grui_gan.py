"""
GRUI-GAN baseline per Luo et al. (2018 NeurIPS).
Temporal GAIN architecture incorporating GRU-I cell with time interval decay.
"""
import torch
import torch.nn as nn
from src.baselines.gru_d import TemporalDecay
from src.features.hint import sample_hint_torch
from src.models.critic import GainCritic
from src.models.generator import hard_imputation
from src.models.losses import bce_discriminator_loss, bce_generator_loss


class GRUIGenerator(nn.Module):
    def __init__(self, input_dim: int = 7, hidden_dim: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.decay_x = TemporalDecay(input_dim, input_dim)
        self.gru_cell = nn.GRUCell(input_dim * 2, hidden_dim)
        self.readout = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor, m: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        B, T, V = x.shape
        h = torch.zeros(B, self.hidden_dim, device=x.device)
        last_obs = torch.zeros(B, V, device=x.device)
        estimates = []

        for t in range(T):
            x_t = x[:, t, :]
            m_t = m[:, t, :]
            d_t = delta[:, t, :]

            # Input decay
            gamma_x = self.decay_x(d_t)
            x_decayed = m_t * x_t + (1.0 - m_t) * (gamma_x * last_obs)

            cell_in = torch.cat([x_decayed, m_t], dim=-1)
            h = self.gru_cell(cell_in, h)

            x_hat_t = self.readout(h)
            estimates.append(x_hat_t)

            last_obs = m_t * x_t + (1.0 - m_t) * last_obs

        return torch.stack(estimates, dim=1)


class GRUIGAN(nn.Module):
    def __init__(self, input_dim: int = 7, hidden_dim: int = 128, alpha: float = 1.0):
        super().__init__()
        self.generator = GRUIGenerator(input_dim, hidden_dim)
        self.critic = GainCritic(input_dim=14, hidden_dim=hidden_dim, output_dim=input_dim, mode="bce")
        self.alpha = alpha

    def forward(self, z: torch.Tensor, m: torch.Tensor, delta: torch.Tensor):
        x_hat = self.generator(z, m, delta)
        x_imp = hard_imputation(z, m, x_hat)
        return x_hat, x_imp

    def compute_critic_step(self, x: torch.Tensor, z: torch.Tensor, m: torch.Tensor, delta: torch.Tensor, device: torch.device):
        with torch.no_grad():
            x_hat = self.generator(z, m, delta)
            x_imp = hard_imputation(x, m, x_hat)

        h = sample_hint_torch(m, p_hint=0.9, device=device)
        v_fake = torch.cat([x_imp, h], dim=-1)
        loss_d = bce_discriminator_loss(self.critic, v_fake, m)
        return loss_d

    def compute_generator_step(self, x: torch.Tensor, z: torch.Tensor, m: torch.Tensor, delta: torch.Tensor, device: torch.device):
        x_hat = self.generator(z, m, delta)
        x_imp = hard_imputation(x, m, x_hat)

        h = sample_hint_torch(m, p_hint=0.9, device=device)
        v_fake = torch.cat([x_imp, h], dim=-1)
        loss_g, adv, rec = bce_generator_loss(self.critic, v_fake, m, x, x_hat, alpha=self.alpha)
        return loss_g, adv, rec
