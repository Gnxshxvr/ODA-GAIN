"""
BRITS baseline per Cao et al. (2018 NeurIPS).
Bidirectional Recurrent Imputation for Time Series.
Forward and backward directional recurrent cells with temporal decay and consistency loss.
"""
from typing import Tuple
import torch
import torch.nn as nn
from src.baselines.gru_d import TemporalDecay


class RITS(nn.Module):
    """Unidirectional Recurrent Imputation for Time Series."""
    def __init__(self, input_dim: int = 7, hidden_dim: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.decay_x = TemporalDecay(input_dim, input_dim)
        self.decay_h = TemporalDecay(input_dim, hidden_dim)

        self.gru_cell = nn.GRUCell(input_dim * 2, hidden_dim)
        self.readout = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor, m: torch.Tensor, delta: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, V = x.shape
        h = torch.zeros(B, self.hidden_dim, device=x.device)
        last_obs = torch.zeros(B, V, device=x.device)

        imputed_steps = []
        estimates = []

        for t in range(T):
            x_t = x[:, t, :]
            m_t = m[:, t, :]
            d_t = delta[:, t, :]

            gamma_h = self.decay_h(d_t)
            h_decayed = gamma_h * h

            # Feature estimation from decayed hidden state
            x_hat_t = self.readout(h_decayed)
            estimates.append(x_hat_t)

            # Replacement
            x_imp_t = m_t * x_t + (1.0 - m_t) * x_hat_t
            imputed_steps.append(x_imp_t)

            # Feed to GRU
            cell_in = torch.cat([x_imp_t, m_t], dim=-1)
            h = self.gru_cell(cell_in, h_decayed)

        x_hat = torch.stack(estimates, dim=1)
        x_imp = torch.stack(imputed_steps, dim=1)
        return x_hat, x_imp


class BRITS(nn.Module):
    """Bidirectional RITS."""
    def __init__(self, input_dim: int = 7, hidden_dim: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.rits_f = RITS(input_dim, hidden_dim)
        self.rits_b = RITS(input_dim, hidden_dim)

    def forward(self, x: torch.Tensor, m: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        # Forward pass
        _, imp_f = self.rits_f(x, m, delta)

        # Backward pass (flip along time axis)
        x_rev = torch.flip(x, dims=[1])
        m_rev = torch.flip(m, dims=[1])
        delta_rev = torch.flip(delta, dims=[1])
        _, imp_b_rev = self.rits_b(x_rev, m_rev, delta_rev)
        imp_b = torch.flip(imp_b_rev, dims=[1])

        # Combine bidirectional estimates: average on missing cells
        x_imp = (imp_f + imp_b) / 2.0
        # Preserve observed cells
        final_imp = m * x + (1.0 - m) * x_imp
        return final_imp
